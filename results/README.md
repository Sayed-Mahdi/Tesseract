# Evidence index

[Reproduction guide](../docs/reproduction.md) · [Statistical protocol](../docs/methodology.md) · [SHA-256 manifest](SHA256SUMS)

These tables contain observations and counts exported from the closed studies. Each table has a header, comma delimiter and LF endings. Indices start at zero unless stated otherwise. Empty fields mark unavailable or inapplicable measures. A difference count of zero is an observed check. A blank is never treated as a passing check.

## Interleaved attention

| Table | Meaning |
|---|---|
| [attention.csv](attention.csv) | 4,704 ordered intervals. Each timing contains six layers. Divide `wall_ns` by 6,000 or multiply `event_ms` by 1,000/6 to obtain µs per layer. |
| [attention_sensors.csv](attention_sensors.csv) | Relative bracketing readings for the timed region. |
| [attention_selection.csv](attention_selection.csv) | Eligible and selected cycles by order, stream and lane. Lists contain space-separated indices. |
| [attention_checks.csv](attention_checks.csv) | 1,008 layer checks across call and graph, before and after timing. The write-only path has no output. |
| [live_attention.csv](live_attention.csv) | 120 observed layer updates in the separate engine test. `queries` and `history` are group totals. `compared` counts words for direct vs paged attention only. |
| [live_outputs.csv](live_outputs.csv) | Ten groups per pass. Run 0 is stock, run 1 is the observed route. `tokens` counts generated positions and `cached_tokens` counts prefix hits. |

`write` and `reuse` isolate one side of the cache operation. `stock` uses the installed paged FA2 implementation. `direct` uses current K and V with FA2. `FIpages` and `FIflat` are FlashInfer paged and ragged paths. `SDPA` denotes PyTorch. See the [attention architecture](../docs/attention.md).

## Separate-page comparison

| Table | Meaning |
|---|---|
| [First](alternative_first.csv) and [second](alternative_second.csv) | 10,752 ordered six-layer intervals per fresh process. `cycle` is the chronological stream block. `position` counts arms within a cell. |
| [First sensors](alternative_first_sensors.csv) and [second sensors](alternative_second_sensors.csv) | Relative sensor readings on the corresponding process timeline. |
| [alternative_selection.csv](alternative_selection.csv) | Per-process eligible blocks, the earliest eight per stream where available, and the full panel status. |
| [alternative_checks.csv](alternative_checks.csv) | BF16 comparison totals by process, physical order, method and input stream. The same input can appear in two orders. |
| [alternative_kernel.csv](alternative_kernel.csv) | Archived synchronized wall contrasts for all 48 blocks and any complete matched panel. `ratio` is fastest control time divided by C time. `low` and `high` are paired percentile endpoints. |

`C` is the separate prototype. `B` is its less specialized paged control. `FA` and `FI` distinguish FlashAttention and FlashInfer. `cuFI` uses a cuDNN backend. `flatLPT` is an ordered dense control. `flipFI` denotes reordered FlashInfer. `metadata` includes host and staging costs. `graph` measures replay. These pages and inputs differ from the interleaved study.

## Dense projections

| Table | Meaning |
|---|---|
| [matrix.csv](matrix.csv) | 5,760 ordered intervals over 15 shapes. Divide by `calls` after converting ns or ms to µs. |
| [matrix_sensors.csv](matrix_sensors.csv) | Bracketing hardware readings. |
| [matrix_selection.csv](matrix_selection.csv) | Earliest five eligible cycles where available. `ok` includes the panel balance rule. |
| [matrix_checks.csv](matrix_checks.csv) | Trained-weight and edge comparisons, reference equality, matching and diagnostic pass by variant. `required_roster=0` flags an unavailable required competitor. |
| [reductions.csv](reductions.csv) | Six cuBLASLt signatures per shape. Requested splits, reduction scheme, workspace and output equality with stock and unsplit controls. |
| [packing.csv](packing.csv) | Separate weight-layout setup. `count` is matrices per tape. `layers` counts trained layer matrices. `tape_ns` is time to transform the tape. |
| [instructions.csv](instructions.csv) | Static compiled loop counts for the dense kernels. `loop_ldg32/64/128` count loads by operand width in bits. Fractions describe requested work. |

A shape suffix is the activation row count. The [kernel note](../docs/kernels.md) defines geometry and timing boundaries. `lt0` through `lt5` identify returned plans within each shape. The same plan index can denote different algorithms on other shapes.

## Vocabulary projection and arithmetic

| Table | Meaning |
|---|---|
| [projection.csv](projection.csv) | 3,416 ordered intervals. Both clocks are **already normalized** to µs per call. The inclusive panel has only host time. `unit` indexes a pair or a complete block. `repeats` is workload size. |
| [discrepancies.csv](discrepancies.csv) | Counts at the 201 historical failure coordinates grouped by BF16 spacing and proximity to the exact dot. Old and stock refer to the two outputs before repair. |
| [arithmetic_controls.csv](arithmetic_controls.csv) | Recalculated FP32 and BF16 miss counts for eight hypotheses on those same 201 positions. |
| [dispatches.csv](dispatches.csv) | GPU cohort dimensions, positions included in fit regions per path, and greedy ID differences between widths. |
| [score_tiles.csv](score_tiles.csv) | Non-overlapping vocabulary ranges. `column` is the starting vocabulary index and `rows` is the number of weight rows covered. Comparisons equal `states × rows × paths`. `errors` measures failures against each path's own reference. |

In `projection.csv`, `reader` denotes the corrected historical implementation. `layout_control` and `dense_control` are local ablations. `BinadeR4` is a device-path comparison. In the arithmetic tables `qwen` is Qwen3-0.6B, `q35` is Qwen3.5-0.8B, `smol` is SmolLM2-135M-Instruct and `pythia` is converted Pythia-70M. `between_paths` compares the two archived BF16 families once per position. `inferred_fp32_diffs` compares the host hypotheses. GPU groups use two paths, CPU groups one. See [numerical analysis](../docs/numerics.md).

## Stock engine

| Table | Meaning |
|---|---|
| [windows.csv](windows.csv) | Eight groups, offered and completed requests, generated positions, GPU window length, host wall duration and activity count. |
| [activities.csv](activities.csv) | 66,810 sorted CUPTI intervals. `begin_ns` is relative to the group start. `duration_ns` is the elapsed device time. Intervals may overlap. |

The [profiler analysis](../benchmarks/profile.py) includes `small_gate` in the matrix union and also reports it separately. `attention` and `kv_write` are combined by interval union. `other` retains unclassified work. Uncovered time includes anything outside recorded activity. The sums of raw durations can exceed the elapsed window.

## Timing conventions

For all automatic-policy panels, `offset_ns` is relative to the first timed start in that table. A negative first sensor offset brackets the start. Host tick counters are rebased cumulative counts. Their differences give the busy fraction. Sensor units are milliwatts, degrees Celsius and MHz. Access to original identifiers, prompts, absolute clocks, proprietary source or binaries is unnecessary for this replay. The published records support the stated statistical checks. Full machine qualification and original tensor readback require the separately retained archives.
