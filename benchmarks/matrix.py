"""SM120 dense control panel, including failures against stock arithmetic."""

from itertools import product
import random

import numpy as np

from . import index, require
from .paired import Paired, Timeline, acceptable, compare_mask

# Per operator, N, K, number of distinct trained layers, tiles in the weight tape.
SHAPES = {
    "out": (1024, 2048, 24, 48),
    "down": (1024, 3584, 24, 48),
    "gate": (7168, 1024, 24, 24),
    "qkv": (5120, 1024, 6, 24),
    "qkvz": (8192, 1024, 18, 18),
}
WIDTHS = (4, 8, 16)
LABELS = [f"{k}-{m}" for k, m in product(SHAPES, WIDTHS)]
VARIANTS = ["w8", "w8pack", "w16", "w16pack"]
PLANS = [f"lt{i}" for i in range(6)]
LIBRARIES = ["linear", "mm", "blas", "tiny", "cudnn"] + PLANS
METHODS = LIBRARIES + VARIANTS + ["scan"]


def compiled():
    instructions = index("instructions", "op", "m", "k")
    registers = []
    for op, m, k in product(VARIANTS, WIDTHS, (1024, 2048, 3584)):
        row = instructions.pop((op, str(m), str(k)))
        registers.append(int(row["registers"]))
        require(
            sum(int(row[f"loop_ldg{b}"]) for b in (32, 64, 128)) == int(row["loop_ldg"]),
            "load count mismatch",
        )
        require(int(row["iterations"]) * 16 * 16 == k, "unroll coverage")
        require(0 < int(row["loop_mma"]) < int(row["loop_instructions"]), "loop size")
    require(not instructions, "unrecognized variant")
    packing = index("packing", "name", "width")
    size = 0
    for name, (n, k, layers, count) in SHAPES.items():
        size += n * k * layers * 2
        for width in ("8", "16"):
            r = packing.pop((name, width))
            require(
                tuple(int(r[f]) for f in ["n", "k", "count", "layers", "bytes_per_layer"])
                == (n, k, count, layers, 2 * n * k)
                and int(r["tape_ns"]) > 0,
                "packing",
            )
    require(not packing, "unexpected layout")
    return dict(registers=[min(registers), max(registers)], logical_extra_bytes=size)


def matrix():
    timing = Timeline("matrix", METHODS)
    masks = index("matrix_selection", "shape")
    checks = index("matrix_checks", "shape", "kernel")
    plans = index("reductions", "shape", "plan")
    groups = {k: [] for k in LABELS}
    rng, other = random.Random(160301), random.Random(260301)
    for cycle in range(6):
        for key in rng.sample(LABELS, len(LABELS)):
            fields = dict(cycle=cycle, shape=key)
            calls = 6 * SHAPES[key.split("-")[0]][3]
            groups[key].append(timing.observe(fields, rng, other, calls))
    intervals = timing.finish()
    estimates, shapes = {}, {}
    exact_count = passes = matched = accepted = 0
    for key, cells in groups.items():
        eligible = [i for i, c in enumerate(cells) if c.eligible]
        accepted += len(eligible)
        take = eligible[:5]
        ok = len(take) == 5 and acceptable([cells[i] for i in take])
        compare_mask(masks.pop((key,)), eligible, take, ok)
        panels = {"all6": cells}
        if ok:
            panels["matched5"] = [cells[i] for i in take]
            matched += 1

        name, width = key.split("-")
        n, _, _, count = SHAPES[name]
        edge = int(width) * n
        exact = []
        flags = {}
        for op in VARIANTS:
            r = checks.pop((key, op))
            require(
                int(r["words"]) == edge * count and int(r["edge_words"]) == edge,
                "wrong test extent",
            )
            changed, extra = int(r["changed"]), int(r["edge_changed"])
            require(0 <= changed <= edge * count and 0 <= extra <= edge, "invalid error count")
            same = changed == extra == 0
            require(int(r["exact"]) == same and int(r["matched"]) == ok, "incorrect gate")
            if same:
                exact.append(op)
            flags[op] = (r, same and ok)
        exact_count += len(exact)
        require(
            len({(r["changed"], r["edge_changed"]) for r, _ in flags.values()}) == 1,
            "variants disagree on mismatch counts",
        )
        stock = []
        for plan in PLANS:
            r = plans.pop((key, plan))
            splits, scheme = int(r["requested_splits"]), int(r["scheme"])
            require((splits, scheme) in {(1, 0), (9, 4), (16, 4)}, "plan metadata")
            require(
                int(r["equals_unsplit"]) == int(r["edge_equals_unsplit"]) == (splits == 1),
                "unsplit fingerprint changed",
            )
            if int(r["equals_stock"]):
                stock.append(splits)
        require(stock == ([1] * 4 if exact else [16]), "stock fingerprint")
        shapes[key] = dict(
            changed=changed,
            words=edge * count,
            edge_changed=extra,
            edge_words=edge,
            stock_plan_splits=stock,
            matched=ok,
        )
        for design, entries in panels.items():
            data = np.array([item.microseconds for item in entries])
            for j, clock in enumerate(("wall", "event")):
                panel = Paired(data[:, :, j], METHODS)
                result = panel.compare(LIBRARIES, exact or ["linear"])
                result["fallback"] = not exact
                result["means_us"] = dict(zip(METHODS, panel.means.tolist(), strict=True))
                estimates[f"{key}/{design}/{clock}"] = result
                for op, (rec, success) in flags.items():
                    ratio = result["control_us"] / result["means_us"][op]
                    gate = ratio >= 1.05 if clock == "wall" else ratio > 1.0
                    flags[op] = rec, success and gate
        for rec, passed in flags.values():
            require(int(rec["passed"]) == passed, "diagnostic decision differs")
            require(rec["required_roster"] == "0", "missing competitor status changed")
            passes += int(passed)
    require(not (masks or checks or plans), "extra matrix rows")
    return dict(
        intervals=intervals,
        exact_cases=exact_count,
        diagnostic_passes=passes,
        eligible_cycles=accepted,
        matched_shapes=matched,
        timings=estimates,
        shapes=shapes,
        **compiled(),
    )
