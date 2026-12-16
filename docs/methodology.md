# Research methodology

[Overview](../README.md) · [Reproduction](reproduction.md) · [Evidence index](../results/README.md) · [Attribution and dependencies](../THIRD_PARTY_NOTICES)

## Research leadership and authorship

**Sayed Mahdi is the project owner and research lead.** His documented decisions shaped the project in four ways.

* He framed the question around deadline-compliant inference on the same hardware and set the 10% target with confidence, throughput, latency, rejection and fairness requirements.
* He proposed investigating adaptive, predictive, lossless tensor representation. He later broadened the scope to GPU memory traffic, cross-operator execution and numerical equivalence when compression alone lacked evidence of a service benefit.
* He required competition against optimized libraries, persistent cache writes, native shared-page FlashInfer where applicable, explicit disclosure of failed candidates and separate comparisons for sustained and full-cost execution.
* He supervised experimental access, required exclusive hardware checks and stopped manual power-control work. He retained automatic operation as a distinct measurement regime and required frozen references and historical evidence to be preserved.

AI coding and research agents contributed substantially to mathematical exploration, code generation in CUDA C++, C++ and Python, debugging, experiment execution, hypothesis testing, analysis and preparation of this edition. Project leadership and validation standards are credited to Mahdi. Individual implementations and derivations are presented as assisted project work. The project makes no claim of sole human authorship or independent external replication.

The public history records preparation of this edition. The research artifacts originated outside this repository and had no separate Tesseract commit history to import. Existing project and third-party credits are preserved. The release includes only screened records and implementations.

## From hypothesis to decision

| Evidence | Question it answers | Limitation |
|---|---|---|
| Storage tests | Does the inverse recover the original bits? | The arithmetic tree remains unconstrained. |
| Analytical witnesses | Can a proposed equivalence fail? | A counterexample gives no population frequency. |
| Host reconstruction | Which arithmetic hypothesis fits observed outputs? | Multiple hypotheses can match the same finite data. |
| GPU component timing | Did a specific operation finish sooner for equal work? | Setup, model execution and service demand can dominate. |
| Engine observation | Does a path preserve outputs and cache state during inference? | Instrumented correctness runs cannot establish timing. |
| Service trial | Did more offered requests meet the SLO under the frozen criteria? | No qualifying Tesseract victory is reported here. |

Discovery inputs, fitting regions, alternative implementations and historical failures remain part of the record. A later observation cannot retroactively turn a development workload into an untouched test. The scripts published here are read-only reanalyses of screened evidence. The original run controls and raw machine archives remain separate.

## Hardware matching

The interleaved attention, separate-page confirmation and dense matrix investigations used an RTX 5090 Laptop GPU under automatic power management on AC in WSL, driver 610.88. The supervisor checked exclusivity, process ownership, experiment locks, memory, utilization, temperature, operating clocks, power readings, effective ceiling and CPU activity. It required a stable idle preflight. Experiments used two logical CPUs with single-threaded numerical libraries. No settings changes were part of this protocol.

The ceiling is a limit reported by the driver. Board draw is a separate sampled signal. Power and clock samples can miss short events. The historical 120 W campaign remains a separate record. Neither the automatic-policy comparisons nor the earlier vocabulary experiment qualifies as a fresh fixed-120 W measurement. No per-arm energy claim is made.

The timing panels use hardware-only matching. For each cell take the last sample at or before the first start, the first at or after the last end, and all intervening samples. Require at least six samples, maximum gap 50 ms, effective ceiling within 95–120 W and aggregate host busy time at most 30%. Compute each invocation's exposure from the two samples bracketing its midpoint, averaged with equal weight. Average the four observations of each method. The permitted spreads are inclusive.

| Comparison | Effective ceiling | Board draw | Temperature | SM max/min | Memory max/min |
|---|---:|---:|---:|---:|---:|
| Within the cell window | 5 W | 15 W | 3 °C | 1.12 | 1.25 |
| Between method means in a cell | 2.5 W | 8 W | 2 °C | 1.04 | 1.05 |
| Between method means over the selected panel | 1 W | 3 W | 1.5 °C | 1.0125 | 1.0125 |

The [replay](../benchmarks/paired.py) recomputes these masks from relative sensor samples and checks them against archived selections. The published readings cover the timed regions. Identity, power-source and process checks were audited privately. A mask can depend indirectly on the workload's effects on hardware, so unfiltered analysis is also reported.

### Observed conditions

The sensor tables bracket the timed portions, including gaps within each panel. This summary uses every released reading before filtering. A single ceiling throughout a timed portion does not establish a fixed operating point across an entire process.

| Panel | Sensor samples | Effective ceiling, W | Temperature, °C | SM clock, MHz |
|---|---:|---:|---:|---:|
| Interleaved | 1,950 | 106.296–120 | 52–58 | 2,010–2,175 |
| Separate pages, first | 4,978 | 114.106–120 | 46–58 | 1,942–2,235 |
| Separate pages, second | 5,087 | 117.845–120 | 53–60 | 1,935–2,212 |
| Dense matrix | 1,741 | 120 | 40–51 | 307–2,722 |

## Statistics and stopping rules

The primary component metric is synchronized host wall time. Device events are a secondary clock. Event durations occasionally exceeded their surrounding host times. This occurred in 35 interleaved intervals, 1,095 and eight intervals in the two separate-page processes, and 66 matrix intervals. The largest excess across those panels was 0.5812% or less. All observations were retained. The difference between clocks cannot reliably measure host overhead here.

A positive rate gain means the same work completed faster. For matched units with reference time $b_i$ and candidate time $c_i$, the reported percentage is

$$
100\left(\frac{\sum_i b_i}{\sum_i c_i}-1\right).
$$

The bootstrap creates 20,000 replicates by sampling complete paired units with replacement using NumPy `default_rng(771)` and takes the 2.5th and 97.5th percentiles. Each resample contains as many units as the original panel and keeps all methods together. When estimating a fastest-control comparison, select the fastest summed control again inside each draw. These are conditional intervals on a particular machine and cohort. Uncertainty from new models, drivers, workloads or selected hypotheses is outside those intervals.

| Study | Unit and decision rule |
|---|---|
| Fresh attention | 14 calendar cycles, three streams per layout and lane. First seven sensitivity and earliest seven eligible cycles per cell. Matched estimates have no common-calendar interval. |
| Separate-page attention | 48 whole blocks in each of two new processes. All four cells must qualify together. Require earliest eight eligible blocks per stream. No replacement of a missing stream by another. Resample within streams. |
| Dense matrix | Six cycles per shape and the earliest five eligible cycles, subject to aggregate balance. The same exact variant must pass wall and event tests in both panels. |
| Vocabulary projection | Short inputs resample eight activation pairs. Sustained and inclusive panels each resample 24 complete blocks. The original implementation used multinomial counts. |

The separate-page promotion test also required the first 24 and all 48 unfiltered blocks, wall lower bounds above one and event point ratios above one across required cells and processes, with stratified and circular triplet sensitivities. A 10% kernel claim raises the comparison threshold to 1.10. The first process failed the required hardware count. The public replay reproduces the all-48 and eligible matched wall contrasts. The incomplete process stays ineligible, independent of its timings.

## The service target

For a fixed arrival horizon $T$, goodput counts completed requests meeting all required deadlines divided by $T$. Every offered request enters the population. Rejections, unfinished work and deadline misses contribute zero. The reference is strongly optimized vLLM with the applicable competitive controls. Numerical equivalence is required before service promotion.

The project retains its original acceptance safeguards. The following describes the decision criteria, separate from the small component panels in this edition.

* Average goodput equally across the six primary scenarios. Resample the 24 paired replication vectors across methods and scenarios together. Require the lower limit at the 2.5th percentile to exceed **+10%** against both applicable reference and tuned rival. Require at least four positive scenario means versus the tuned rival, no primary mean loss over 5% and positive pooled lift in each prescribed stress.
* Against each comparator, limit the rejection increase to two percentage points. Preserve at least 98% of drained token rate, completion rate and successful output token rate. Compare matched rejection on common support and retain the nominal result.
* Limit mean and p95 time to first token, p95 completion latency and p95 maximum inter-token gap to 110% of the comparator. Keep the mean time per output token criterion and report arrival-anchored deadlines.
* Limit loss in anchored attainment to one percentage point and loss in each of four prompt/output-size strata to three points. Split at 768 prompt tokens and 96 actual output tokens. Also inspect prompts of at least 1,280 tokens and common completions.
* If planning work is introduced, require mean planning time below 0.2 ms per step and mean conditional p99 planning time below 5 ms. This edition changes no scheduler.

For the supplemental all-token test, token $k$ must arrive by $t_{\rm send}+F+(k-1)D$, where $F$ is the first-token budget and $D$ the output-token budget. A stricter anchor replaces $F$ with $100\,\mathrm{ms}+0.2\,\mathrm{ms}\times\text{prompt tokens}$. The original terminal check uses the final token and requires the first-token test too. Report per-token fractions and per-request attainment. A component gain, a replayed trace or a favorable subset cannot substitute for the full service trial.
