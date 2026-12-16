# Project Tesseract | GPU Systems & Deep Learning Research

*Exploring the performance and numerical limits of modern GPU inference systems.*

**Research Lead: Sayed Mahdi**

[Attention study](docs/attention.md) · [CUDA kernels](src/cuda/warp_projection.cu) · [Numerical analysis](docs/numerics.md) · [Reproduce the results](docs/reproduction.md)

How much faster can a GPU serve a language model while returning exactly the same answers? Tesseract measures where vLLM spends time, tests which operations can be skipped safely, and checks whether the gains hold against stronger implementations.

On an **NVIDIA GeForce RTX 5090 Laptop GPU**, reading fresh keys and values directly while still writing the persistent cache improved **attention throughput by 7.17–8.11%** over stock vLLM paged FlashAttention-2 in a 4,096-token prefill test. A separate check inside the live engine matched **344,457,216 BF16 attention outputs** and **1,194 generated token positions**. That check was untimed.

The fresh-input strategy has [precedent in SGLang](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/flashinfer_backend.py). This study measures its value on vLLM 0.35.0 and tests where a cached prefix makes the shortcut unsafe.

![Four attention throughput comparisons against stock paged FA2, ranging from 7.17% to 8.11% with paired 95% intervals.](docs/figures/attention.svg)

**The end-to-end objective remains open.** Across three long-prefill trace windows, the largest measured share for attention and cache writes was 8.98%. Applying the best component result to that largest share gives an optimistic **0.68% fixed-work rate gain**. This estimate explains why the project turned to matrix operations and execution dependencies. It cannot establish a service-level improvement.

## Research record

| Question | Finding | Evidence |
|---|---|---|
| Where does the engine spend time? | Matrix operations accounted for **70.60–74.54%** of elapsed span in three generation workloads. | [66,810 GPU activities](docs/profiling.md) |
| Can a cache read be avoided safely? | 54 eligible calls agreed bit for bit. A request with 1,152 cached tokens and 37 new queries required the paged path. | [Live validation](docs/attention.md#live-engine-validation) |
| Does lossless storage imply identical arithmetic? | A reduction change accounted for **201 differences in 303,872 outputs** despite exact weight recovery. | [Rounding and cancellation](docs/numerics.md) |
| Can host arithmetic explain the recorded scores? | Retrospective replay matched **1,883,750,400 GPU score words** across two paths and **2,128,396,288 CPU outputs**. | [Scope and counts](docs/numerics.md#what-the-counts-mean) |
| Does a faster layout beat optimized GEMM? | Four SM120 variants matched stock in **52 of 60** shape and implementation combinations. None cleared the performance gate. | [Warp mapping and controls](docs/kernels.md) |
| Does a short projection win hold up? | **+4.79%** against NF12 in the short panel fell to **−1.56%** under sustained execution. The sustained interval includes zero. | [Full-cost comparison](docs/kernels.md#vocabulary-projection) |

## How the system is tested

The numerical reference is the deployed operation at the tested shape and precision. A result closer to a real-number dot product can still fail that contract. The experiments separate three questions.

1. **Storage.** Does a transformation preserve every input bit? The [representation checks](src/representation/bf16.py) exercise all 65,536 BF16 words, including signed zeros and NaN payloads.
2. **Execution.** Does the operation preserve output words, cache state and downstream token choices? The [CUDA study](src/cuda/warp_projection.cu) uses warp-level `mma.sync`, BF16 inputs, FP32 accumulators and explicit reduction controls. [C++ and integer models](src/arithmetic/) test arithmetic hypotheses separately from the GPU implementation.
3. **Service.** Does the saved time survive competition, overlap, setup and request deadlines? The [analysis](benchmarks/) replays randomized order, hardware eligibility and paired confidence intervals. Every arrival belongs in the service evaluation.

For a component with exclusive share $f$ and measured rate factor $s$, a fixed-work estimate is

$$
G(f,s) = \frac{1}{1-f(1-1/s)}-1.
$$

The [trace analysis](docs/profiling.md) shows why summing kernel durations can overstate $f$. In the mixed workload, a small projection accumulated 61.58 ms of GPU time but occupied only 0.099 ms without concurrent recorded work.

## Reproduce the evidence

The public replay uses Python 3.12, NumPy and 27 checksummed tables. After dependency installation it runs offline on a CPU. For use within the [applicable rights](LICENSE), run these commands from the repository root.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make check
```

[Build and verification instructions](docs/reproduction.md) cover the optional AVX2/FMA checks, CUDA compilation and synthetic hardware fixture. [The data guide](results/README.md) distinguishes individual observations, comparison counts and derived estimates. The original model tensors and private implementations are excluded. Public replay verifies the released record. A fresh hardware replication requires separately obtained inputs and software.

## Status and attribution

[Sayed Mahdi](https://github.com/Sayed-Mahdi) owns and leads Tesseract. He set the research questions, the exactness standard, the competitive baselines and the conditions for accepting or retiring a result. [Research methodology](docs/methodology.md) records the division of work, experimental safeguards and attribution.

The target is **at least 10% higher end-to-end SLO-compliant goodput** against strongly optimized vLLM, with the specified confidence bound and all latency, throughput, rejection and fairness checks intact. No result in this edition qualifies as that win.

[Rights reserved](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES)
