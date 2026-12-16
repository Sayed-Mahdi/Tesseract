"""Opt-in synthetic hardware checks. There is no GPU initialization on import."""

import argparse
import ctypes as ct
import json
from pathlib import Path


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def differences(a, b):
    import torch

    check(a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape, "expected BF16 peers")
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum())


def library(path):
    """Typed interface to the compiled research kernels. Only load a trusted local build."""
    lib = ct.CDLL(str(path.resolve(strict=True)))
    integer, ptr = ct.c_int, ct.c_void_p
    signatures = {
        "transform": [integer] * 4 + [ptr] * 3,
        "project": [integer] * 4 + [ptr] * 5,
        "plan": [integer] * 3 + [ptr, ptr, ct.POINTER(ptr), ct.POINTER(integer)],
        "multiply": [ptr, integer, ptr, ptr, ptr],
        "destroy": [ptr],
    }
    for name, signature in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes = signature
        fn.restype = None if name == "destroy" else integer
    return lib


def matrix_checks(path):
    import torch as t

    lib = library(path)
    stream = t.cuda.current_stream().cuda_stream
    gen = t.Generator().manual_seed(5119)

    def layout(a, rows, reverse=False):
        out = t.empty_like(a)
        check(a.ndim == 2 and a.is_contiguous() and a.dtype == t.bfloat16, "bad layout")
        check(a.is_cuda and a.data_ptr() % 16 == 0 and rows in (8, 16), "unaligned operand")
        status = lib.transform(int(reverse), rows, *a.shape, a.data_ptr(), out.data_ptr(), stream)
        check(status == 0, f"layout status {status}")
        return out

    words = t.arange(65536).to(t.int16).view(t.bfloat16).view(256, 256).cuda()
    for tile in (8, 16):
        decoded = layout(layout(words, tile), tile, reverse=True)
        check(differences(words, decoded) == 0, "failed exhaustive storage check")
    m_values = (4, 8, 16)
    reports = []
    n, k = 1024, 3584
    work = t.empty(32 << 20, dtype=t.uint8, device="cuda")
    scratch = t.empty((16, k), dtype=t.bfloat16, device="cuda")
    for m in m_values:
        handle = ct.c_void_p()
        stats = (ct.c_int * (2 + 6 * 24))()
        rc = lib.plan(m, n, k, work.data_ptr(), stream, ct.byref(handle), stats)
        try:
            check(rc == 0 and 0 < stats[1] <= 24, f"cuBLASLt status {rc}")
            for case in ("dyadic", "cancellation"):
                if case == "dyadic":
                    # All partial sums of these small integers fit in binary32.
                    a = t.randint(-3, 4, (m, k), generator=gen, dtype=t.int32)
                    b = t.randint(-3, 4, (n, k), generator=gen, dtype=t.int32)
                    reference = (a @ b.T).float().div(128)
                    x, w = a.float() / 8, b.float() / 16
                else:
                    x, w = t.ones(m, k), t.zeros(n, k)
                    w[:, 0], w[:, 16], w[:, 256] = 128.0, 0.25, -128.0
                    reference = t.full((m, n), 0.25)
                x, w, ref = [v.to(device="cuda", dtype=t.bfloat16) for v in (x, w, reference)]
                out = t.empty_like(ref)
                packed = {width: layout(w, width) for width in (8, 16)}
                stock = t.nn.functional.linear(x, w)
                entry = dict(
                    case=case,
                    m=m,
                    n=n,
                    k=k,
                    words=m * n,
                    cuBLAS=stats[0],
                    stock_vs_unsplit=differences(stock, ref),
                    implementations={},
                )
                for op, name in enumerate(("w8", "w8pack", "w16", "w16pack")):
                    out.fill_(float("nan"))
                    rc = lib.project(
                        op,
                        m,
                        n,
                        k,
                        packed[8 if op < 2 else 16].data_ptr(),
                        x.data_ptr(),
                        scratch.data_ptr(),
                        out.data_ptr(),
                        stream,
                    )
                    check(
                        rc == 0 and differences(ref, out) == 0, f"{name} missed its exact control"
                    )
                    entry["implementations"][name] = differences(stock, out)
                for i in range(-1, stats[1]):
                    out.fill_(float("nan"))
                    rc = lib.multiply(handle, i, w.data_ptr(), x.data_ptr(), out.data_ptr())
                    check(rc == 0 and bool(t.isfinite(out).all()), f"vendor control failed: {i}")
                    name = "gemm_ex" if i == -1 else f"lt{i}"
                    entry["implementations"][name] = differences(stock, out)
                reports.append(entry)
        finally:
            lib.destroy(handle)
    return reports


def attention_checks():
    import torch as t
    import vllm
    from src.attention.prefill import PAGE, Prefill

    check(vllm.__version__ == "0.35.0", "vLLM 0.35.0 required")
    op = Prefill("cuda")
    gen = t.Generator().manual_seed(4211)
    reports = []
    for seq, past in ((4096, 0), (1189, 1152)):
        n = seq - past
        for label, table in (
            ("sequential", list(range(8))),
            ("scrambled", [7, 0, 13, 1, 5, 3, 15, 2]),
        ):
            q, k, full = [
                t.randn(sz, generator=gen).to(dtype=t.bfloat16, device="cuda")
                for sz in [(n, 8, 256), (seq, 2, 256), (seq, 5120)]
            ]
            v = full[:, -512:].view(seq, 2, 256)
            check(v.stride() == (5120, 256, 1), "V stride")
            slots = t.tensor(
                [table[i // PAGE] * PAGE + i % PAGE for i in range(seq)], device="cuda"
            )
            expected = t.full((16 * PAGE, 2, 512), float("nan"), dtype=t.bfloat16, device="cuda")
            expected.index_copy_(0, slots, t.cat([k, v], dim=-1))
            answers, next_answers = [], []
            next_slot = table[seq // PAGE] * PAGE + seq % PAGE
            appended = expected.clone()
            appended[next_slot].copy_(expected[slots[-1]])
            for direct in (False, True):
                physical = t.full_like(expected, float("nan"))
                physical[slots[:past]] = expected[slots[:past]]
                cache = physical.view(16, PAGE, 2, 512).transpose(1, 2)
                route, result = op.run(
                    q, k[past:], v[past:], cache, table, seq, allow_direct=direct
                )
                check(route == (direct and past == 0), "invalid history route")
                check(differences(physical, expected) == 0, "cache image mismatch")
                check(bool(t.isfinite(result).all()), "nonfinite attention")
                answers.append(result)
                branch, token = op.run(
                    q[:1], k[-1:], v[-1:], cache, table, seq + 1, allow_direct=True
                )
                check(not branch and bool(t.isfinite(token).all()), "invalid next decode")
                check(differences(physical, appended) == 0, "append mismatch")
                next_answers.append(token)
            errors, after = differences(*answers), differences(*next_answers)
            reports.append(
                dict(
                    layout=label,
                    sequence=seq,
                    history=past,
                    direct=route,
                    output_words=answers[0].numel(),
                    changed=errors,
                    decode_changed=after,
                )
            )
    return reports


def run(path, include_attention=True):
    import torch as t

    prop = t.cuda.get_device_properties(0)
    check((prop.major, prop.minor) == (12, 0), "this binary targets SM120")
    with t.inference_mode(), t.cuda.stream(t.cuda.Stream()):
        report = dict(device=prop.name, torch=t.__version__, matrix=matrix_checks(path))
        if include_attention:
            report["attention"] = attention_checks()
    t.cuda.synchronize()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path, default=Path("build/warp_projection.so"))
    parser.add_argument("--matrix-only", action="store_true")
    parser.add_argument(
        "--exclusive",
        action="store_true",
        required=True,
        help="operator confirms independent checks and exclusive ownership",
    )
    args = parser.parse_args()
    data = run(args.module, not args.matrix_only)
    print(json.dumps(data, indent=2))
    check(
        not any(row["changed"] or row["decode_changed"] for row in data.get("attention", [])),
        "attention parity failed",
    )
