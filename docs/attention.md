# Attention with a persistent KV cache

[Overview](../README.md) · [Reference fixture](../src/attention/prefill.py) · [Timing replay](../benchmarks/attention.py) · [Evidence tables](../results/README.md)

The experiment asks whether the current prefill must read keys and values back through the paged cache immediately after writing them. Future decoding still needs the cache. Both complete paths perform the installed vLLM cache update.

## Execution paths

```mermaid
flowchart LR
    A["Per-request lengths<br/>and page table"] --> B{"Fresh causal span<br/>and supported layout?"}
    K["Current K and V"] --> W["Persistent cache update"]
    W --> P["Paged KV cache"]
    P --> D["Subsequent decode"]
    B -->|history or unsupported| F["Stock paged FA2"]
    P --> F
    B -->|eligible| R["Dense ragged FA2"]
    K --> R
    Q["Current queries"] --> F
    Q --> R
    F --> O["BF16 attention output"]
    R --> O
```

The diagram shows data dependencies. The measured direct path issued the cache write before the attention call. No overlap credit was assumed. Direct access to fresh K and V with a persistent write has [SGLang precedent](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/flashinfer_backend.py). The contribution here is the comparison on a specific vLLM backend, the cache-state checks and the limits on extrapolation.

### When is the direct path valid?

Let $s_i$ count all keys visible to sequence $i$ and $q_i$ count real current queries, with $h_i=s_i-q_i\ge 0$. Assume ordinary causal self-attention, a complete prefix, the same current K and V in request order, identical masks and scales, and no extra score transformations. Old and new tokens are disjoint.

* If every $h_i=0$, the current tensors contain every key and value each query can address. Both formulations describe the same real-arithmetic attention rows.
* If a query can attend an old row, set all its scores to zero. Put a one in one value coordinate of that row and zeros everywhere else. The cached path returns a positive average in that coordinate. Using only the current tensors returns zero.
* Nonnegative history lengths make $\sum_i s_i=\sum_i q_i$ sufficient for zero history. This requires audited, unpadded counts. Equal maxima alone fail for $s=(3,3)$ and $q=(3,2)$.

This argument identifies when both operations represent the same data. It leaves floating-point reduction order open. A different backend, a window, quantized history or padding needs its own verification. The [standalone fixture](../src/attention/prefill.py) additionally requires private, non-aliased pages and directs single-token steps to the paged backend.

## Component measurement

The test used Qwen3.5-0.8B attention inputs captured from a CPU backbone for three development streams. The installed GPU backend was vLLM 0.35.0 with FlashAttention-2 (FA2). A single interval covered all six full-attention layers. The measured work excludes model execution and metadata planning.

| Property | Value |
|---|---|
| Input | BF16, 4,096 tokens, 8 query heads, 2 KV heads, dimension 256, causal scale 1/16 |
| Q, K, V strides between rows | 2,048 / 512 / 5,120 BF16 words |
| Physical layout | 16 pages × 576 slots, interleaved K and V within each KV head |
| Active pages | Eight, with 64 live slots on the last and 5,120 inactive slots across the pool |
| Physical order | Sequential or eight distinct page IDs sampled from 16 with seed 153700 |
| Work charged | Dispatch, persistent write, attention and final synchronization. Graph replay uses a captured six-layer graph. |
| Work outside the interval | Input generation, plan construction, buffers, graph capture, first replay, warmup and numerical inspection |

**Wall time in microseconds per layer.** FI is FlashInfer. SDPA is PyTorch scaled dot product attention. Every column in this table pays for the write. FI and SDPA returned some different BF16 words, so they remain speed controls only.

| Layout and lane | Stock paged FA2 | Direct FA2 | FI paged | FI ragged | SDPA | Direct rate gain vs stock, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Sequential call | 1,229.36 | 1,137.11 | 1,203.38 | 1,156.34 | 1,145.50 | +8.11% [7.81, 8.47] |
| Sequential graph | 1,216.37 | 1,132.39 | 1,192.19 | 1,150.58 | 1,139.42 | +7.42% [7.02, 7.83] |
| Scrambled call | 1,221.74 | 1,132.42 | 1,202.39 | 1,149.94 | 1,141.39 | +7.89% [7.55, 8.20] |
| Scrambled graph | 1,217.28 | 1,135.79 | 1,196.60 | 1,150.96 | 1,139.59 | +7.17% [6.92, 7.42] |

For example, $1229.36/1137.11-1$ gives 8.11% more work per unit time, while $1-1137.11/1229.36$ gives about 7.50% less time. Both figures refer to the attention component. No counters in this test isolate how much DRAM traffic changed.

### Pairing and qualification

Each order, stream and execution lane had seven methods. Write alone and a paged read of an already filled cache are incomplete controls. The study captured and checked graphs, ran two warmup sweeps, then collected **4,704 intervals**. A cache write primed each cell. Within a cycle the twelve cells ran in random order. Two separately seeded random generators each produced a permutation of the seven methods. Running both permutations and their reverses gave four observations per method per cell. The host synchronized before timing, recorded start and end events, and waited for the end event before stopping the wall timer.

The table uses all 14 common cycles. Each cycle first averages each method over its four appearances and then over the three streams. Resampling entire cycles preserves contemporaneous comparisons. The [automatic-power rules](methodology.md#hardware-matching) also yielded seven matched cycles per cell. Their four point estimates in table order were +8.46%, +7.06%, +8.07% and +7.19%. The selected periods differ across streams, so there is no common-cycle interval for this sensitivity. The replay also reports the first seven cycles. These are discovery data from one machine.

Across 1,008 layer checks, cache images, next-token writes, following decode results, finite values, restores and repeat comparisons passed. Write alone has no attention output. Collapsing repeated call, graph and before/after checks, the two FI paths each differed from stock on 37,919,640 output words across the two physical orders. SDPA differed on 47,720. Direct FA2 matched throughout. See [checks](../results/attention_checks.csv), [times](../results/attention.csv) and [hardware masks](../results/attention_selection.csv).

## Live engine validation

The larger in-process test used the actual vLLM model and cache. Each of the six attention layers had 455 physical pages, 576 slots per page and table width 10. Each pass offered 32 requests across ten groups. All 32 completed in both passes.

The first pass used stock attention. In the second, both implementations computed each eligible output. The observer sent the direct result into the downstream layers and retained paged execution on history. A separate reference scatter checked the physical cache after the write and after attention. The observer included synchronization and shadow buffers, making this an **untimed correctness experiment**.

| Check | Observation |
|---|---|
| Fresh path | 54 layer calls, 344,457,216 output words compared, zero differences |
| Prefix follow-up | 1,152 cached tokens and 37 new queries, paged execution at all six layers |
| Observed cache updates | 120 across the two passes, no cache or guard discrepancies |
| Greedy output | 1,194 token positions compared between passes, zero ID changes |

The two passes share the same workload. There are 1,194 paired positions, with many positions from the same sequence. Captured decode graphs bypassed the Python observer. The investigators compared final logical cache signatures and token IDs, so transient states inside those graphs remain unobserved. The [layer records](../results/live_attention.csv) and [request totals](../results/live_outputs.csv) expose the distinction.

## A stronger comparison reversed a different result

A separate study tested a shape-specialized paged prototype, C, on **16-token pages with separate K and V planes**. This experiment had its own inputs and does not measure the direct route above. Each process used three fresh 4,096-token sequences, two page orders, two execution lanes, 14 methods and 48 complete randomized blocks. The paid lane includes metadata, staging, gather where applicable, dispatch and synchronization. Replay uses resident plans and includes any gather.

The fastest shipped control was the bundled FA4 grouped-query path. The expanded set added a dense ordered control with a paid gather and reordered FlashInfer controls. The fastest control was selected again inside each stratified paired bootstrap draw. The [first process](../results/alternative_selection.csv) supplied only 23 of 24 required balanced blocks. The second supplied 24. Only that second process is shown below.

| Second process | C vs fastest shipped | C vs fastest expanded | Fastest expanded |
|---|---:|---:|---|
| Identity, paid | +8.13% | −5.30% [−5.90, −4.71] | Dense ordered |
| Identity, graph | +9.00% | −4.96% [−5.54, −4.37] | Reordered FI ragged |
| Fragmented, paid | +9.85% | −1.98% [−2.77, −1.18] | Dense ordered |
| Fragmented, graph | +9.52% | −3.18% [−3.71, −2.67] | Reordered FI ragged |

The dense ordered control also matched stock arithmetic. C lost even when the paid path included a real gather. The incomplete replication and the losses to expanded controls each argue against promotion. [All comparisons](../results/alternative_kernel.csv) include unfiltered results for both processes. The [upstream FlashAttention scheduler](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/tile_scheduler.py) provides relevant prior art for tile ordering.
