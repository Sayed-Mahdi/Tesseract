# CUDA engineering and competitive controls

[CUDA C++](../src/cuda/warp_projection.cu) · [Numerical fixture](../benchmarks/gpu_check.py) · [Matrix replay](../benchmarks/matrix.py) · [Results](../results/README.md)

Two experiments used different matrices and arithmetic contracts. The first asked whether a dense tensor layout makes small-row inference faster. The second asked whether a compressed vocabulary projection retains an advantage when the best lossless competitor and all preparation costs are included. Only the generic dense CUDA controls are published here.

## One warp per output tile

The operation is $Y=XW^\mathsf{T}$ with BF16 operands and output, FP32 accumulators and $M\in\{4,8,16\}$. The source specializes the launch for `sm_120`, uses the [PTX floating-point fragment map](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16816-float), and emits `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`. The instruction is available on earlier architectures too.

| Path | MMA roles | Work per warp | Activation delivery |
|---|---|---|---|
| `w8` | A is activation, B is weight | Eight output channels | Read from the original rows |
| `w8pack` | Same as `w8` | Eight channels | Runtime pack into A fragments |
| `w16` | A is weight, B is activation | Sixteen channels, one accumulator set per group of eight rows | Original rows |
| `w16pack` | Same as `w16` | Sixteen channels | Runtime pack into B fragments |

Each warp holds four FP32 accumulator registers per result fragment. Unused short-batch rows are filled by wrapping input indices and their stores are masked. The dense layouts have no split across K. Per-call activation packing is inside the graph. Offline weight transforms and capture are separate setup costs.

### Why the layout is reversible

Write the lane as $\ell=4g+u$, with $0\le g<8$ and $0\le u<4$. For a weight tile of height $R\in\{8,16\}$, reduction slab $j$, bank $b<R/8$, half $h\in\{0,1\}$ and pair member $p\in\{0,1\}$, the source coordinates are

$$
r=R\,t+g+8b,\qquad c=16j+2u+8h+p.
$$

Division and remainders recover the tile, slab, bank, half and pair uniquely. The warp therefore reads a permutation of the weight words. This says nothing about rounding. [The CPU test](../tests/test_layout.py) uses lane and pair coordinates to invert the mapping for both tile heights over all 65,536 word patterns.

## The matrix experiment

Trained Qwen3.5-0.8B weights were paired with seeded synthetic activations at each M. Each tape repeats the relevant layer set at distinct addresses. The experiment avoids benchmarking the same small matrix out of a warm cache on every call. Actual cache residency was unmeasured.

| Projection | N × K | Layers | Matrices per tape |
|---|---:|---:|---:|
| Output | 1,024 × 2,048 | 24 | 48 |
| MLP down | 1,024 × 3,584 | 24 | 48 |
| Gate and up | 7,168 × 1,024 | 24 | 24 |
| Full QKV | 5,120 × 1,024 | 6 | 24 |
| Recurrent QKVZ | 8,192 × 1,024 | 18 | 18 |

Holding one packed copy alongside the original weights for all five classes adds 994,050,048 bytes before scratch. [Setup records](../results/packing.csv) report the measured tape transforms. The time per product below includes dispatch, per-input transforms and completion over six whole graph replays. It excludes offline packing and capture.

The exact reference was `torch.nn.functional.linear`. The test also included preallocated `torch.mm`, cuBLAS GEMMEx, the six returned cuBLASLt heuristic plans from a request for 24 with 32 MiB workspace, [FlashInfer TinyGEMM](https://docs.flashinfer.ai/generated/flashinfer.gemm.tinygemm_bf16.html) and cuDNN. The installed cuTile frontend lacked its compiler. The required competitor set remained incomplete. The fastest measured control was retained even with different arithmetic.

### A split changes the answer

The four variants agreed with each other and the observed unsplit plans. They matched stock in **52 of 60** cases including edge inputs. Every variant disagreed on the same two down projections.

| M | Differing BF16 words per variant | Changed edge words | Matching plan signature |
|---:|---:|---:|---|
| 4 | 82,642 / 196,608 | 829 / 4,096 | Requested split 16, scheme 4 |
| 8 | 164,922 / 393,216 | 2,508 / 8,192 | Requested split 16, scheme 4 |
| 16 | 0 / 786,432 | 0 / 16,384 | Unsplit |

[cuBLASLt's output-type reduction](https://docs.nvidia.com/cuda/cublas/index.html#cublasltreductionscheme-t) stores partials in the output type before a separate reduction. With BF16 output, a partial can lose information before cancellation. The [90 plan comparisons](../results/reductions.csv) identify an observed arithmetic signature. They do not identify the internal PyTorch handle. Requested split counts need not equal active partials.

**Minimal witness.** Use a 3,584-term dot with products $128,\ 1/4,\ -128$ at indices 0, 16 and 256, zeros elsewhere. The serial FP32 result is $1/4$. With 256-term chunks and BF16 partials, the first partial rounds from $128.25$ to $128$. The next cancels it exactly, returning zero. The [witness test](../tests/test_arithmetic.py) exercises the block updates and both final results. This proves a failure is possible without assuming any undisclosed vendor implementation.

### Lower instruction count did not win the comparison

In the unfiltered M=16 down projection, packing the activation for `w8` cut global-load instructions from 80 to 32 per inner loop and total instructions from 141 to 93 for the same 16 MMA instructions. The observed time fell from 47.29 to 27.53 µs. Native linear took 21.85 µs. The fastest recorded split plan took 14.50 µs with different arithmetic.

Across variants, the historical compiler reports used 36–48 registers per thread with no recorded spills. [Instruction counts](../results/instructions.csv) describe the compiled loop. They cannot measure DRAM bytes, L2 hits, executed instruction rate, achieved occupancy or energy. The `scan` path is a read-and-XOR control and never competes as a matrix implementation.

### Decision

Of 90 shape cycles, 56 passed the local hardware tests. Only five shapes had a full matched panel. The table reselects the fastest measured control and fastest bit-exact variant inside each of 20,000 paired resamples. Intervals are conditional on five cycles.

| Matched shape | Variant | Control | Rate gain, 95% interval |
|---|---|---|---:|
| Gate and up, 8 | w16pack | torch.mm | +0.84% [−1.69, 5.12] |
| QKV, 8 | w16pack | Lt1 | −0.86% [−3.86, 4.69] |
| QKV, 16 | w8pack | Lt1 | −4.59% [−5.95, −3.54] |
| QKVZ, 8 | w16pack | cuBLAS | +2.86% [−0.62, 7.47] |
| QKVZ, 16 | w16pack | F.linear | +0.92% [−0.95, 3.57] |

The decision rule required a single exact variant to improve wall rate by at least 5% with a positive event-rate change in **both** all-six and matched-five panels against the fastest measured control. Zero variants passed. The generic implementation is retained as an arithmetic and instrumentation reference.

## Vocabulary projection

A separate historical experiment used Qwen3-0.6B with two input vectors, 151,936 output rows and K=1,024. The reference was cuBLAS 120902 default GEMM. The original [incorrect implementation](numerics.md) was excluded. The corrected reader restored all 155,582,464 weight words in the local audit. Its proprietary format and implementation are withheld.

![Against NF12 the short result is positive. The sustained and inclusive 95% intervals span zero.](figures/projection.svg)

| Control | Short | Sustained | Inclusive module |
|---|---:|---:|---:|
| cuBLAS 120902 | +36.12% | +29.38% | +10.93% |
| cuBLAS 130101 | +35.55% | — | — |
| cuBLASLt 12 | +33.75% | — | — |
| cuBLASLt 13 | +35.09% | — | — |
| Selected CUTLASS | +28.58% | +30.38% | +7.83% |
| Binade R4 device path | +47.19% | +27.00% | — |
| **NF12 1.1.0** | **+4.79%** | **−1.56%** | **−0.36%** |

The [paired wall-time replay](../benchmarks/projection.py) includes all measured arms. Dashes indicate an absent comparison. The CUTLASS screen covered four CTA configurations. Both Lt searches used 32 MiB scratch. NF12 used the dphnAI implementation. The Binade control used the R4 CUDA body with a local launch wrapper in place of the original MLX plumbing. These are implementation-specific comparisons.

* **Short.** Eight distinct activation pairs, 40 randomized rounds per pair and ten projections per interval. All eight pairs favored the corrected reader against NF12. Its 95% interval was [4.00%, 5.53%].
* **Sustained.** Twenty-four blocks with 150 conditioning calls followed by 400 timed calls per method on the motivating pair. Reader 348.80 µs, NF12 343.37 µs. Four blocks favored the reader. The interval was [−2.90%, 0.06%].
* **Inclusive.** Twenty-four shuffled blocks of 512 projections per method from host-resident weights. Costs included allocation, transfers, preparation, GPU work, synchronization, host return, verification and disposal. Reader 417.83 ms per block, NF12 416.32 ms. Six blocks favored the reader. The interval was [−2.53%, 2.29%]. Startup, disk reads, oracle construction and warmup were separate.

The panels differ in conditioning and inputs. They cannot isolate duration as the cause of the reversal. The inclusive test returns all logits to the host, which differs from a resident server. These archival comparisons predate the later power-matching protocol. A controlled replication would need to repeat all three panels under the same accepted hardware rules before claiming sustained superiority.
