# Reproduction and verification

[Evidence index](../results/README.md) · [Protocol](methodology.md) · [Source](../src/) · [Tests](../tests/)

These instructions describe the environment and procedures for authorized use. See the [rights notice](../LICENSE) and [third-party notices](../THIRD_PARTY_NOTICES). They grant no additional license.

## Verification levels

| Procedure | Equipment | What it establishes |
|---|---|---|
| Table replay | CPU | Integrity, pairing, eligibility, rates, intervals, trace overlap and count reconciliation |
| Arithmetic and layout tests | CPU | Synthetic reference calculations, failure witnesses, BF16 coverage and addressing |
| Compiled host comparison | x86-64 with AVX2 and FMA | C++ agreement with the integer models on deterministic inputs |
| CUDA build | CUDA toolkit with SM120 support | The published dense CUDA study compiles for the target architecture |
| Optional synthetic check | Exclusive SM120 GPU | Checks the local stack on new synthetic inputs if executed successfully |
| Original full replication | Additional private inputs, binaries and independent measurements | Outside the scope of this edition |

## CPU verification

Tested on Linux with Python 3.12.3, NumPy 1.26.4, GNU Make and a C++17 compiler. Run from the repository root. Only dependency installation needs a package source. The tests and replay do no network I/O.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
make check
```

Without Make, run `python -B -m unittest discover -s tests -v` and `python -B reproduce.py`. The optional native test is skipped until an explicit library path is provided. A plain replay checks all 27 CSV digests before analyzing the tables. With GNU coreutils, a separate integrity check is `(cd results && sha256sum -c SHA256SUMS)`. The checksums detect accidental drift within a reviewed version. Treat a modified manifest and data as a new version.

```bash
python -B reproduce.py --json > report.json
python -B -m benchmarks.figures build/figures
diff -r docs/figures build/figures
```

`report.json` includes both clocks where available, individual method means, the complete set of interleaved timing sensitivities, matched matrix decisions and every profiled window. Rate factors use one for equality. The console converts these factors to percentage changes.

### What to expect

* 4,704 interleaved intervals and 1,008 layer checks. Sequential call gain rounds to +8.11% with [7.81%, 8.47%] endpoints.
* 23/24 and 24/24 usable blocks for the two separate-page processes. The first process is ineligible.
* 52/60 exact dense cases and zero diagnostic passes.
* Zero reported differences against the path-specific arithmetic reconstructions. Changing the GPU path itself changes 469,945 BF16 words.
* 66,810 activities in eight windows. The illustrative fixed-work calculation rounds to +0.68%.

These checks can expose a miscomputed denominator, missing timing, corrupted table, invalid selection or incorrect implementation. They cannot authenticate the physical machine, recreate discarded buffers or establish that a measurement took place independently of the original data collector.

### Native arithmetic

Only load shared objects you have built and trust. The C++ entry points operate on caller-owned buffers and require valid dimensions, normal BF16 inputs represented in FP32, and ordinary nearest rounding. The tests provide those buffers. Skip this step on processors without AVX2 and FMA.

```bash
make native
TESSERACT_NATIVE=build/arithmetic.so make test
```

The sequential reference takes activations packed in groups of 64 observations, transposed within each group. The stripe reference takes row-major activations. Their result arrays have opposite axis order. The tests compare each element against the corresponding Python integer path.

## CUDA source check

```bash
make cuda
python -B -m benchmarks.gpu_check --help
```

The CUDA target compiles `src/cuda/warp_projection.cu` as a shared object with `-arch=sm_120`. It requires NVCC, a supported host compiler and matching CUDA Runtime, cuBLAS and cuBLASLt headers and libraries. The build uses a single NVCC worker. `NVCC`, `CUDA_FLAGS` and `CUDA_LIBS` can point to an existing toolkit. Use a fresh build directory when switching toolkits. The release source compiled with CUDA 12.9 and 13.0. Compilation does not run a kernel.

### Optional synthetic hardware check

The fixture targets Linux, a single visible SM120 device, PyTorch 2.14.0+cu130 and, for the attention check, vLLM 0.35.0 with the bundled FA2 backend. The historical attention comparisons also used FlashInfer 0.7.6.post1. Those competing paths are represented by measured tables. The fixture exercises the stock and direct routes and the dense controls. Use a compatible isolated environment and a build matching the installed runtime.

The `--exclusive` switch requires an operator assertion. It cannot reserve hardware. Before any launch, independently secure exclusive access, check other jobs and locks, confirm AC and safe idle conditions, and arrange continuous process, temperature, clock and power monitoring. Stop on contention or missing telemetry. No power or clock changes are required. The controls used for the archived experiments are described in [methodology](methodology.md#hardware-matching).

```bash
python -B -m benchmarks.gpu_check --exclusive --matrix-only
python -B -m benchmarks.gpu_check --exclusive
```

The second command includes the first check. Choose one. The matrix fixture tests a reversible layout and two deterministic cases with $N=1024$, $K=3584$ and $M=4,8,16$. Four variants must match an unsplit numerical control. The JSON also reports differences against stock PyTorch and the returned vendor plans. A nonzero stock difference disqualifies that variant for replacement even if the unsplit arithmetic check succeeds. The attention fixture checks full fresh prefill, a nonempty history, two physical orders, full cache images and a subsequent decode step. It raises on parity failures.

**Release verification status.** The CPU tests, optional native comparison and both compilation checks completed. The release-specific GPU preflight stopped when process telemetry became unavailable, before the fixture ran. The new hardware fixture therefore has no asserted runtime result. The historical GPU comparisons came from the original instrumented harnesses. The fixture contains no performance timer.

## What remains private

The public data cover elapsed intervals, relative telemetry, activity classes and comparison counts. Model files, activation tensors, original text, token sequences, raw profiler captures, proprietary readers and unreleased research are excluded. Independently obtaining the upstream models is insufficient to reconstruct the complete historical experiment. A future competitive claim requires new matched measurements, complete controls, exact numerical checks and a separate held-out service trial.
