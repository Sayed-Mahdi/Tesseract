# Exact storage, arithmetic and token choice

[Overview](../README.md) · [Integer reference](../src/arithmetic/reference.py) · [C++ models](../src/arithmetic/) · [Tests](../tests/test_arithmetic.py)

A matrix can survive a bitwise round trip and produce different logits. The first vocabulary projection prototype demonstrated the distinction. Its dense and compressed paths agreed with each other, yet both differed from the selected cuBLAS reference at **201 of 303,872 BF16 outputs**. The apparent 36.21% event-rate gain was disqualified.

The incident used Qwen3-0.6B weights with 151,936 output rows, two activation vectors and reduction length 1,024. The old path reduced strided partials across a warp. Reconstructing that tree explained the observed discrepancies. Changing to 64 consecutive K16 updates recovered all 201 reference words. This conclusion applies to that operation, on those inputs, with that library dispatch.

## Three levels of correctness

| Level | Contract | Test |
|---|---|---|
| Representation | Every 16-bit pattern survives exactly | Compare unsigned words before any conversion to a floating type |
| Arithmetic | The reference operation returns the same words | Compare FP32 witnesses when available, then compare BF16 bit patterns |
| Inference | Greedy IDs and state match along the executed path | Compare tokens, cache contents, guards and repeat behavior |

The [incident counts](../results/discrepancies.csv) include 194 adjacent BF16 results and seven larger gaps. For 183 of those 201 disagreements the old output was closer to the exact real-number sum. Stock was closer for 18. Selecting the nearer result would change the specified reference.

### Reproducible storage control

For a word $u$, complement all 16 bits when its sign bit is set. Otherwise flip its sign bit. The two disjoint output halves identify which inverse to use. This is a bijection even for signed zero, infinities and NaN payloads. It makes no claim about a numerical order on NaNs.

The [portable control](../src/representation/bf16.py) separately stores little-endian words with DEFLATE level 1, a 16-byte descriptor including a checksum, and a payload padded to 128 bytes. For a payload of $b$ bytes and $n$ input words, storage is $16+128\lceil b/128\rceil$ bytes. A valid compression claim needs that total below $2n$. A valid speed claim also needs the encoding, reads, decoding, allocation and execution costs.

An earlier private codec was tested on all 65,536 patterns distributed across 16 tiles, forcing 33 representation choices per tile. Separate public controls exercise the full word set, noncontiguous storage, both fragment layouts and corrupt records. Neither exhaustive single-word coverage nor a checksum proves every multiword stream or arithmetic path correct.

## Integer arithmetic as a diagnostic

Write a finite, normal BF16 operand with sign $s$, biased exponent $e$ and seven-bit fraction $m$ as

$$
x=(-1)^s(128+m)2^{e-134}.
$$

Hence $X=2^{133}x$ is integral and $2^{266}\sum_j x_j w_j=\sum_j X_j W_j$. This lets a CPU reference accumulate the real dot exactly and apply an explicit rounding rule at each hypothesized boundary. The public implementation accepts zeros and biased exponents 77 through 139, at most 1,024 products per modeled dot. It treats signed zeros as the same arithmetic input. It rejects other encodings. The storage tests have a broader domain.

The three hypotheses are implemented separately.

* [Forward](../src/arithmetic/forward.cpp) performs one round-to-nearest-even FP32 fused multiply-add per term and a final BF16 conversion. Vector lanes carry different observations.
* [Eight stripes](../src/arithmetic/lanes.cpp) puts terms $j,j+8,\ldots$ in lane $j$, rounds each accumulation to FP32, then combines lanes at distances 4, 2 and 1.
* [Sixteen-term blocks](../src/arithmetic/reference.py) use the empirical alignment model of [Khattak and Mikaitis, Table 3 and `4.1](https://arxiv.org/pdf/2512.07004). Each step aligns the previous partial and 16 products. For each nonzero product the exponent is the sum of the operand exponents before product normalization. For the incoming partial use its actual leading exponent. Keep 25 fractional alignment positions relative to the maximum exponent. Truncate magnitudes toward zero, add the signed aligned terms, then truncate to a 24-bit significand. Round the final result to BF16, ties to even.

In product units the exponent index of a nonzero term before normalization is $e_x+e_w-254+266=e_x+e_w+12$. This explains the constant in `block16`. Truncating the magnitude of a negative integer and restoring its sign differs from an arithmetic right shift.

### An error identity

Let $z_b$ be the inferred partial after block $b$, starting with $z_0=0$. Let $p_j$ denote exact products in integer units. For the alignment quantum in block $b$, use $T_b$ for truncation toward zero and let

$$
a_b=T_b(z_{b-1})+\sum_{j\in b}T_b(p_j).
$$

Subtract $z_b$ from the exact update $z_{b-1}+\sum_{j\in b}p_j$. Insert $a_b$ and sum over blocks. The intermediate partials telescope, giving

$$
\sum_j p_j-z_B=P-N+C+H.
$$

Here $P$ and $N$ are the total magnitudes discarded from positive and negative products respectively. $C=\sum_b(z_{b-1}-T_b(z_{b-1}))$ is signed carry loss and $H=\sum_b(a_b-z_b)$ is signed normalization loss. `Ledger.closes()` verifies this identity. It checks the arithmetic bookkeeping. It cannot establish that a device implements the hypothesis.

### Trying to disprove the model

The historical incident preserved the 201 relevant FP32 pre-cast values. Replaying the model and changing one assumption at a time produced the [following counts](../results/arithmetic_controls.csv).

| Model or change | FP32 misses | BF16 misses |
|---|---:|---:|
| Published block hypothesis | 0 | 0 |
| Use the normalized exponent of each product | 5 | 0 |
| Keep 24 fractional positions | 193 | 62 |
| Keep 26 fractional positions | 155 | 6 |
| Normalize to nearest | 199 | 180 |
| Use eight-term blocks | 199 | 15 |
| Floor negative values | 186 | 43 |
| Reverse block order | 200 | 182 |

The normalized-exponent variant agrees at BF16 while missing five pre-cast values. End results alone cannot identify a unique mechanism. The incident positions were selected for disagreement and do not measure population error rates.

## What the counts mean

The archive contains two families of GPU outputs over **the same 941,875,200 positions**. Singleton dispatch matched the eight-stripe model. Wider dispatch matched the block model. Implementations and widths returning identical archived arrays count once per family. The CPU cohorts use the forward model. Vocabulary tiles partition the rows with no overlap.

| Archive | Models | States | Word comparisons | Differences from the corresponding reference |
|---|---|---:|---:|---:|
| GPU 13.1 | Converted Pythia, SmolLM2, Qwen3 | 4,032 | 675,741,696 | 0 |
| GPU 13.2 | Qwen3.5, Qwen3, SmolLM2 | 4,032 | 1,208,008,704 | 0 |
| CPU 13.3 | SmolLM2, Qwen3, Qwen3.5 | 14,208 | 2,128,396,288 | 0 |

This was retrospective reconstruction. The inputs had been examined and **63,963,136 positions per GPU path** belonged to regions used in fitting. Cross-width analysis found 930,529,381 differences between *inferred* FP32 values, 469,945 between the archived BF16 results and three changed greedy IDs, all in converted Pythia. The first number comes from host models, with no claim of observing those internal registers.

A full local replay against retained tensors checked the two GPU families and CPU outputs before publication. The public [tile records](../results/score_tiles.csv) and [dispatch counts](../results/dispatches.csv) support verification of dimensions, partitions, exclusions and totals. Re-running those original element comparisons needs the private tensors. The public synthetic tests check the arithmetic implementations without using the private tensors.

For reduction-order inference see [Xie et al., FPRev](https://arxiv.org/abs/2411.00442) and [Yang et al., Taming Bitwise Behavior](https://arxiv.org/abs/2609.11356). The observed agreement is evidence about particular shapes and data. It does not specify NVIDIA hardware semantics, establish priority for arithmetic modeling, or cover unseen dispatches.
