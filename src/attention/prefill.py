"""Reference fixture for the fresh-KV vs paged-FA2 comparison.

One contiguous causal sequence, BF16, no quantization, no attention bias, no
window and no shared writes. This is the measured shape, isolated from a server.
It assumes exclusive ownership of every physical page passed to the fixture.
"""

from dataclasses import dataclass

PAGE = 576
LAYERS = (3, 7, 11, 15, 19, 23)


@dataclass(frozen=True)
class AddressPlan:
    lengths: tuple[int, ...]
    history: tuple[int, ...]
    slots: tuple[int, ...]

    @property
    def direct(self):
        return not any(self.history) and min(self.lengths) > 1


def plan(starts, sequence_lengths, block_table, pool_pages, page_size=PAGE):
    """Validate host metadata before any write. Page IDs need not be consecutive."""
    if not sequence_lengths or len(starts) != len(sequence_lengths) + 1:
        raise ValueError("missing query span")
    if len(block_table) != len(sequence_lengths) or starts[0] != 0:
        raise ValueError("inconsistent batch")
    if any(type(v) is not int for v in (*starts, *sequence_lengths, page_size, pool_pages)):
        raise ValueError("expected integer metadata")
    if min(page_size, pool_pages) <= 0:
        raise ValueError("invalid page geometry")
    lengths, history, slots = [], [], []
    owned = set()
    for i, seq in enumerate(sequence_lengths):
        q = starts[i + 1] - starts[i]
        count = (seq + page_size - 1) // page_size
        pages = block_table[i][:count]
        if not 0 < q <= seq or len(pages) != count:
            raise ValueError("invalid query or missing page")
        for page in pages:
            if type(page) is not int or page not in range(pool_pages) or page in owned:
                raise ValueError("out of range or non-private page")
            owned.add(page)
        lengths.append(q)
        history.append(seq - q)
        for position in range(seq - q, seq):
            page_index, offset = divmod(position, page_size)
            slots.append(page_size * pages[page_index] + offset)
    return AddressPlan(tuple(lengths), tuple(history), tuple(slots))


def metadata(q, seq, pages, pool_pages, device):
    """Prepare a single-request fixture. Pinned to the vLLM 0.35.0 API."""
    import torch
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    checked = plan([0, q], [seq], [pages], pool_pages)

    def vector(x, dtype=torch.int32):
        return torch.tensor(x, dtype=dtype, device=device)

    is_decode = q == 1
    md = FlashAttentionMetadata(
        num_actual_tokens=q,
        max_query_len=q,
        query_start_loc=vector([0, q]),
        max_seq_len=seq,
        seq_lens=vector([seq]),
        block_table=vector([pages]),
        slot_mapping=vector(checked.slots, torch.int64),
        num_prefill_reqs=int(not is_decode),
        num_prefill_tokens=q if not is_decode else 0,
        num_decode_reqs=int(is_decode),
        num_decode_tokens=int(is_decode),
    )
    return checked, md


class Prefill:
    """Both paths persist K and V. Only a verified fresh span can bypass the read."""

    def __init__(self, device):
        from types import SimpleNamespace

        import torch
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        self.backend = FlashAttentionImpl(8, 256, 1 / 16, 2, None, None, "auto")
        if self.backend.vllm_flash_attn_version != 2 or self.backend.dcp_world_size != 1:
            raise ValueError("requires the single-device FA2 backend")
        self.dense = flash_attn_varlen_func
        s = torch.ones(1, dtype=torch.float32, device=device)
        self.layer = SimpleNamespace(
            _q_scale=s,
            _k_scale=s,
            _v_scale=s,
            _q_scale_float=1.0,
            _k_scale_float=1.0,
            _v_scale_float=1.0,
        )

    def run(self, q, k, v, cache, pages, seq, *, allow_direct):
        """Return the actual branch and result. Metadata checks are outside historical timings."""
        import torch

        n = q.shape[0]
        if q.shape != (n, 8, 256) or k.shape != (n, 2, 256) or v.shape != k.shape:
            raise ValueError("unexpected head geometry")
        if cache.shape[1:] != (2, PAGE, 512) or cache.stride() != (589824, 512, 1024, 1):
            raise ValueError("expected an interleaved cache")
        if any(
            t.dtype != torch.bfloat16 or t.device != q.device or not t.is_cuda
            for t in (q, k, v, cache)
        ):
            raise ValueError("expected CUDA BF16 on a single device")
        checked, md = metadata(n, seq, pages, len(cache), q.device)
        out = torch.empty_like(q)
        direct = allow_direct and checked.direct
        self.backend.do_kv_cache_update(self.layer, k, v, cache, md.slot_mapping)
        if direct:
            result = self.dense(
                q,
                k,
                v,
                n,
                md.query_start_loc,
                n,
                cu_seqlens_k=md.query_start_loc,
                softmax_scale=1 / 16,
                causal=True,
                out=out,
                fa_version=2,
            )
        else:
            result = self.backend.forward(self.layer, q, k, v, cache, md, out)
        return direct, result
