# Where can an optimization change elapsed time?

[Trace replay](../benchmarks/profile.py) · [Raw intervals](../results/activities.csv) · [Window definitions](../results/windows.csv)

The stock vLLM trace contains **66,810 GPU activities** over eight workloads. It gives a practical reason to distinguish a busy kernel from an exposed one. In the mixed workload the small recurrent gate projection ran for **61.580 ms** in total. Only **0.099 ms** of the window contained that projection without other recorded GPU work.

![Exclusive matrix and attention shares of six stock execution windows. Matrix shares range from 70.60 to 74.54 percent for generation.](figures/exposure.svg)

## Capture boundary

The model was Qwen3.5-0.8B, BF16, text only, with six full-attention and 18 recurrent layers. Stock vLLM 0.35.0 used asynchronous scheduling, chunked prefill, prefix caching, a 3 GiB cache budget, maximum sequence length 5,120, up to 32 sequences and 8,192 tokens per iteration. Requested graph sizes were 1, 2, 3, 4, 6, 8, 12, 16, 24 and 32. The observed policy was `FULL_AND_PIECEWISE` with compiler mode `NONE`. The engine requested block size 16. Actual full-attention pages in this hybrid model held 576 tokens.

The workload was in-process and greedy. Each group began after a cache reset. All 30 offers completed and produced 1,189 token IDs with zero changes from the unprofiled warm pass. There were no prefix hits in this capture. The separate [live cache study](attention.md#live-engine-validation) added two requests, including a deliberate prefix hit.

CUPTI reported zero dropped activities. The capture includes kernels and transfers. The private audit mapped symbols and launch geometry to categories. The public trace retains relative GPU starts, durations and those categories. It omits device identifiers and raw symbol strings. CPU wall measurements use a different clock. The table uses the full device timestamp window, including gaps.

| Window | Requests × (prompt, output) | Activities | Span, ms | Matrix share | Attention + write share |
|---|---|---:|---:|---:|---:|
| Joined | 1 × (4,096, 1) | 501 | 78.211 | 60.52% | 8.37% |
| Repeat | 1 × (4,096, 1) | 501 | 74.947 | 64.80% | 8.93% |
| Uniform | 1 × (4,096, 1) | 501 | 74.599 | 65.14% | 8.98% |
| P256 | 1 × (256, 1) | 461 | 26.503 | 17.44% | 0.56% |
| P1536 | 1 × (1,536, 1) | 501 | 28.649 | 61.12% | 3.88% |
| D1 | 1 × (1,536, 32) | 10,173 | 123.672 | 74.54% | 4.86% |
| D16 | 16 × (256, 32) | 10,301 | 200.930 | 70.60% | 3.02% |
| MIX | 4 × (256, 32) and 4 × (1,536, 128) | 43,871 | 586.845 | 71.44% | 6.03% |

Joined used the first 4,096 IDs of concatenated development sequences. Repeat tiled one 512-token sequence eight times. Uniform sampled integers in $[0,248320)$ with NumPy seed 9751. The other groups used prefixes of the joined stream with distinct leading IDs. These generation windows include prefill. The profile is a development measurement of the deployed backend, with instrumentation overhead and no network path.

## Accounting for concurrent work

Within a window of length $T$, let $U$ be the union of all recorded half-open activity intervals. For a family $S$, let $U_{-S}$ be the union after deleting its intervals. The share

$$
f_S=\frac{|U|-|U_{-S}|}{T}
$$

counts each instant once when at least one activity from $S$ is present and no activity outside $S$ is present. Merge intervals in start order by tracking the furthest endpoint reached. For interval $[a,b)$ and current endpoint $e$, add $\max(0,b-\max(a,e))$ and update $e$ to $\max(e,b)$. The sweep costs linear time on sorted data and constant auxiliary space per union.

Consider a matrix activity on $[0,7)$, a gate on $[1,4)$ and attention on $[5,8)$. Deleting the gate changes the union by zero. Deleting matrix and gate together changes it by five. The union for a combined proposal must be recomputed. Summing estimated gains can misprice both shared work and hidden time.

## A test of the performance budget

Assume all other costs and gaps stay fixed, the exposed work shrinks uniformly by a factor $s\ge1$, and its saved duration can be perfectly compacted. The resulting rate change is

$$
G=\frac{1}{1-f_S(1-1/s)}-1.
$$

Reaching +10% under these assumptions needs $f_S(1-1/s)\ge 1/11$. Even erasing the entire attention and write share in the largest long-prompt case gives a conditional ceiling of **+9.87%**. Combining the largest measured share, 0.089835, with the best standalone rate factor, 1.081124, yields **+0.68%**. These maxima come from different tests. The calculation is deliberately favorable to the proposal.

A real engine can change contention, dependencies, batch composition and idle time. A tiny latency change can move many requests across a deadline. Interval deletion therefore gives neither a critical-path proof nor a bound on service goodput. The trace supports prioritizing matrix and cross-operator costs, but the [matrix experiment](kernels.md) shows why exposure alone cannot guarantee a speedup.
