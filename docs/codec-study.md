# oQeL codec study

Measured on 2026-11-15, on an M3 Ultra. This study chose the codec this package implements: the scale search, the fitted level tables and the E2M5 scale byte. Its follow-up, on groups of 128, signed integer level tables and bfloat16 row scales, is [codec-study-128.md](codec-study-128.md). Two runs were not finished (the KL with error feedback at 2 bits, and the 4-bit kernel A/B with a tighter harness); they are marked "not run". Everything else below was run.

"The prototype" is the first oQeL implementation, which was not published; this study starts from it (§1).

## 0. Answer

No. The prototype is not the most accurate oQeL the same layout and the same kernel arithmetic allow. Three changes are free at inference and stack; a fourth, much larger at the layer level, does not reach the logits:

| What | Changes | 4-bit | 3-bit | 2-bit | Evidence |
|---|---|---|---|---|---|
| 1. Search every scale the byte can hold (the prototype tries 13 factors up to 1.15; groups want up to 2.4) | encoder only | −4.2% | −4.9% | −1.2% | weighted error, 24 held-out matrices |
| 2. Fitted level tables instead of the cubic | level constants | −11.6% | −12.1% | −14.0% | same (cumulative with 1) |
| 3. Scale byte read as sign + E2M5 instead of sign + E4M3 | meaning of one byte | −20.9% | −15.1% | −14.7% | same (cumulative with 1 and 2) |
| 1+2+3 at model level | | **KL −11.5% code, −8.9% prose** | **KL −7.4% code, −10.7% prose** | **KL −12.3% code, −11.1% prose** | KL to BF16, experts substituted |
| 4. Error feedback across columns on gate/up (one correlation matrix per layer) | encoder + one calibration statistic | output error of gate/up −39%; **KL −1.8% [−6.1, +2.8] code, −2.4% [−4.8, 0.0] prose** | −38% (KL not run) | −39% (KL not run) | held-out activations; KL on top of 1–3 |

Rows 1–3 are the importance-weighted reconstruction error against the prototype as it is. None of the four changes a tensor, a shape or a dtype on disk, and none changes what the rows kernel computes: 1 and 4 only choose other codes, 2 changes constants in a table, 3 changes one shift constant in `lq_scale`.

Against oQe at the same nominal bits the prototype's weighted error is 0.71 / 0.75 / 0.88 of oQe's (4 / 3 / 2 bits); with 1–3 it is 0.56 / 0.63 / 0.75. In KL (code / prose): prototype 0.80 / 0.83, 0.83 / 0.82, 0.89 / 0.87 of oQe at 4 / 3 / 2 bits; with 1–3: 0.71 / 0.75, 0.77 / 0.73, 0.78 / 0.78.

On two layout questions (§12): levels on an integer grid cost nothing (signed ±127: +0.1%; unsigned 0–127: +0.6% at 4 bits, less below); the group size is what costs (group 32: +39% / +33% / +23% error against group 16; group 64: +73% / +61% / +41%).

## 1. The prototype codec

- `w[r, k] = row_scale[r] * e4m3(scales[r, k // 16]) * level(code[r, k])`.
- Levels: `level(q) = u + RATIO[bits] * u^3`, `u = q - (2^(bits-1) - 1)`, `RATIO = {2: 0.0, 3: 0.012, 4: 0.0045}`. The table holds zero and one more positive level than negative ones (4-bit: u = −7..8). The sign bit of the scale byte mirrors the table for the group.
- Group: 16 weights along K. Scale: one byte, bit 7 = orientation, bits 0–6 = FP8 E4M3 magnitude (126 usable values, top 448). Kernel decode: `float(as_type<half>(ushort((b & 0x7F) << 7))) * (b & 0x80 ? -256 : 256)`.
- Row scale: float32 per row, `max|w_row| / (level_top * 448)`. It only places the row inside E4M3's range; it is not fitted.
- Encoder (one Metal thread per group): for each of 13 factors f = 0.55 … 1.15, the scale `max|w_g| * f / level_top` is rounded once to E4M3; both orientations; every weight goes to its nearest level; the candidate with the least `sum d_k (w - w^)^2` wins. `d` is oQe's imatrix (mean x² per input channel, per expert).
- Where the importance enters: only in the choice among the 26 candidates. Nearest-level assignment needs no weighting (the error is separable per weight, so nearest is optimal for any positive weights). The row scale ignores it.
- Bits per weight, exact: `bits + 8/16 + 32/K`. Flash-Next routed experts: gate and up K = 2560 → bits + 0.5125; down K = 640 → bits + 0.55; weighted by weights (2/3, 1/3) **bits + 0.525**. oQe on the same tensors (group 64, bf16 scale and bias): **bits + 0.5**. So oQeL is 0.025 bit per weight larger: 94,371,840 row scales = 377.5 MB over the 120,795,955,200 expert weights (+0.56% of the 4-bit expert payload, +0.71% at 3 bits, +1.0% at 2).
- What the format covers in Flash-Next: only the routed experts (and the MTP head's experts) sit at the base bits in oQ's plan; every other matrix is 5–8 bits and stays affine (`layout` returns None above 4 bits). Checked on an oQ4e build's safetensors headers and an oQ3e build's config.

## 2. Method

Sources. BF16 weights: Qwen3.8 Flash-Next's BF16 checkpoint (335 GB, 131 shards). Importance: oQe's imatrix of Flash-Next (524,288 calibration tokens).

Stage 1, weight space. Sample (seed 20261115): routed experts of layers 0, 3, 12, 24, 36, 47; four experts per layer by usage (most used, median, 10th percentile, one draw); gate+up (1280 × 2560) and down (2560 × 640): 48 matrices. Plus 27 dense matrices (attention q/k/v/o, linear-attention in/out, shared expert), which Flash-Next's plan does not code at 2–4 bits. Metric: `sum d (w - w^)^2 / sum d w^2` with the imatrix `d`, on 256 seeded rows per matrix, the same rows for every candidate. Level tables are fitted on layers 0, 12, 36 and every number reported is on layers 3, 24, 47.

Stage 2, model level. The BF16 model with only the 48 layers' routed experts replaced by a candidate's reconstruction (bf16); KL(BF16 ‖ candidate), top-1 agreement and perplexity over a code text and a prose text (16,384 tokens each, the documents and tokenization of earlier measurements). The loader, tokenization and metrics are those of an earlier KL harness; the reference log-probabilities are stored once (float32) instead of holding every model in memory. Intervals are paired bootstraps over blocks of 64 tokens.

Checks of the tooling:
- The study's encoder restricted to the prototype's 26 candidates gives the prototype kernel's error to six digits.
- `omlx.oq._weighted_affine_quantize` in the oMLX tree used (the quant-plugins fork as of 2026-11-15) reproduces an earlier simulation's numbers (layer 3, expert 374, gate, 4-bit: 0.00640; 3-bit: 0.02587).
- The Metal search used for whole models equals the reference search to seven digits.
- The substitution harness tracks a real build: a real oQ3e build has KL 0.0503 / 0.0890 (code / prose); the BF16 model with only oQe 3-bit experts has 0.0479 / 0.0871. The rest of a build adds 2–5%.

## 3. An earlier figure: "KL −10% on Flash-Next"

An earlier comparison of two whole 4-bit builds, oQe against an earlier oQeL codec, gave KL −10.5% / −9.7% (code / prose). It could not be reproduced as such: the two builds are no longer available. Re-measured by substitution, experts only:

| 4-bit experts | KL code | KL prose | vs oQe |
|---|---|---|---|
| oQe (affine, group 64) | 0.02065 | 0.03672 | 1 |
| the earlier codec (odd cubic, unsigned E4M3; the one that was KL-tested) | 0.01711 | 0.03108 | 0.829 [0.786, 0.874] / 0.846 [0.818, 0.875] |
| the prototype (zero-containing cubic, signed E4M3) | 0.01650 | 0.03032 | 0.799 [0.761, 0.838] / 0.826 [0.802, 0.851] |

The gain is real and larger than the earlier figure (−17% / −15% for the codec that was tested; the earlier −10.5% / −9.7% had the rest of the build's error in both numerators). **The prototype's codec is not the one that was KL-tested**: its levels and sign bit were changed afterwards and it had no model-level number until this study. It is 3.6% / 2.4% better than the tested one.

Prototype against oQe at the other widths: 3-bit 0.832 [0.794, 0.869] / 0.818 [0.796, 0.841]; 2-bit 0.889 [0.862, 0.918] / 0.873 [0.856, 0.890].

## 4. Stage 1: weighted error, 24 held-out expert matrices

Ratio of each candidate's error to the prototype's on the same matrix: geometric mean (min – max over the 24 matrices). "vs oQe" is the geometric mean ratio to oQe's affine fit.

| Candidate | 4-bit | vs oQe | 3-bit | vs oQe | 2-bit | vs oQe |
|---|---|---|---|---|---|---|
| oQe affine, group 64 | 1.411 | 1 | 1.340 | 1 | 1.143 | 1 |
| prototype | 1 | 0.709 | 1 | 0.746 | 1 | 0.875 |
| exhaustive scale search, same byte | 0.968 (0.926–0.974) | 0.686 | 0.956 (0.944–0.963) | 0.713 | 0.989 (0.905–0.995) | 0.866 |
| + headroom 1.5 on the row scale | 0.958 (0.897–0.972) | 0.679 | 0.951 (0.931–0.963) | 0.710 | 0.988 (0.903–0.995) | 0.865 |
| + fitted levels (E4M3 byte) | 0.884 (0.722–0.910) | 0.626 | 0.879 (0.762–0.894) | 0.656 | 0.860 (0.734–0.873) | 0.752 |
| prototype levels, E3M4 byte | 0.887 | 0.628 | 0.929 | 0.693 | 0.983 | 0.860 |
| prototype levels, E2M5 byte | 0.863 (0.777–0.883) | 0.612 | 0.922 | 0.688 | 0.981 | 0.859 |
| prototype levels, linear 7-bit byte | 0.861 | 0.610 | 0.922 | 0.688 | 0.982 | 0.859 |
| prototype levels, ideal scale (no byte limit) | 0.854 | 0.605 | 0.920 | 0.687 | 0.981 | 0.859 |
| **fitted levels, E2M5 byte** | **0.791 (0.621–0.819)** | 0.560 | **0.849 (0.720–0.866)** | 0.634 | **0.853 (0.723–0.866)** | 0.746 |
| fitted levels, ideal scale | 0.782 | 0.554 | 0.847 | 0.632 | 0.852 | 0.746 |
| a table fitted per matrix, E2M5 | 0.798 | 0.565 | 0.856 | 0.638 | 0.858 | 0.751 |
| per-tensor scale instead of per-row (E2M5 / E4M3, prototype levels) | 0.867 / 0.959 | | 0.924 / 0.951 | | 0.982 / 0.988 | |
| no orientation bit (prototype levels, E2M5) | 0.991 | 0.702 | 1.181 | 0.881 | 1.368 | 1.198 |
| JANGH odd cubic (symmetric), E4M3 | 1.026 | 0.727 | 1.042 | 0.778 | 1.082 | 0.947 |
| two tables per group (bit 6), sign, E2M4 scale | 0.746 (0.574–0.776) | 0.528 | 0.750 (0.614–0.772) | 0.560 | 0.748 (0.614–0.764) | 0.655 |
| four tables per group, sign, 5-bit log scale | 0.723 | 0.513 | 0.688 | 0.513 | 0.697 | 0.610 |

The fitted tables (weighted Lloyd over the training layers, 30 rounds, with the E2M5 byte; any common factor is absorbed by the scales):
- 4-bit: −9.199, −7.000, −5.482, −4.180, −3.055, −2.058, −1.137, −0.213, 0.753, 1.791, 2.909, 4.118, 5.430, 6.839, 8.404, 10.591
- 3-bit: −3.550, −2.090, −1.062, −0.174, 0.765, 1.848, 3.204, 4.965
- 2-bit: −1.307, −0.240, 0.653, 1.943

Read-outs:
- The E4M3 byte is the largest single loss at 4 bits: 3 mantissa bits give scale steps of 6–12%, and 4 exponent bits are unused (a row's group scales span about 2.5 octaves; 0.1% of groups sit 2.2–4 octaves below the row's largest). E2M5 is within 1% of an unlimited scale at every width.
- The cubic is far from the Lloyd optimum at 2 bits (fitted: −1.26, −0.20, 0.70, 1.99 against −1, 0, 1, 2) and worth 7–8% at 3–4 bits.
- The orientation bit is worth 13% at 4 bits, 22% at 3 and 28% at 2: keep it.
- One table per bit width is enough for the experts: tables fitted per class (gate/up, down) or per matrix give nothing (0.798 against 0.791 at 4 bits). A per-layer table as an extra operand is not needed for Flash-Next.
- The row scale buys nothing with E4M3 (0.959 against 0.958 with one scale per tensor) and 0.5% with E2M5.
- Row-scale phase search (best of 8 shifts inside an octave, per row): −1.8% at 4 bits with E4M3, −0.1% with E2M5. Not worth its 8× encode time once the byte is E2M5.
- The window [0.65, 2.6] × `max|w_g| / level_top` at 4 bits ([0.45, 2.5] at 3, [0.3, 2.2] at 2) holds every group's optimum on the sample (a wider one changes nothing).

Dense classes of Flash-Next (27 matrices; not coded at these widths in Flash-Next; tables fitted on experts only): the prototype beats oQe on every class (oQe/prototype 1.46–1.84 at 4 bits, 1.21–1.51 at 2). Fitted levels + E2M5 against the prototype: 0.67–0.79 at 4 bits, 0.76–0.86 at 3 bits; at 2 bits 0.82–0.95 except attention k and v, where the expert-fitted table is worse than the cubic (1.03 and 1.13). A table fitted on the matrix itself gains a further 9–15% on attention k and v at 4 bits. So for dense families the level table should be the checkpoint's data (see §8), not a constant of the format.

## 5. Stage 2: KL (experts only, against BF16)

| Experts coded by | KL code | KL prose | top-1 code / prose | vs oQe (code / prose) |
|---|---|---|---|---|
| oQe 4-bit | 0.02065 | 0.03672 | 95.64 / 91.35 | 1 |
| prototype 4-bit | 0.01650 | 0.03032 | 96.04 / 92.19 | 0.799 [0.761, 0.838] / 0.826 [0.802, 0.851] |
| oQe 3-bit | 0.04786 | 0.08707 | 93.39 / 86.88 | 1 |
| prototype 3-bit | 0.03982 | 0.07122 | 94.20 / 88.35 | 0.832 [0.794, 0.869] / 0.818 [0.796, 0.841] |
| oQe 2-bit | 0.13729 | 0.25543 | 88.93 / 77.92 | 1 |
| prototype 2-bit | 0.12201 | 0.22290 | 89.98 / 79.35 | 0.889 [0.862, 0.918] / 0.873 [0.856, 0.890] |
| **fitted levels + E2M5, 4-bit** | **0.01460** | **0.02761** | 96.45 / 92.62 | 0.707 [0.674, 0.746] / 0.752 [0.726, 0.779]; vs prototype 0.885 [0.844, 0.925] / 0.911 [0.879, 0.944] |
| **fitted levels + E2M5, 3-bit** | **0.03688** | **0.06360** | 94.27 / 88.95 | 0.771 [0.735, 0.808] / 0.730 [0.708, 0.753]; vs prototype 0.926 [0.886, 0.968] / 0.893 [0.871, 0.916] |
| **fitted levels + E2M5, 2-bit** | **0.10706** | **0.19816** | 90.46 / 79.96 | 0.780 [0.756, 0.807] / 0.776 [0.761, 0.791]; vs prototype 0.877 [0.850, 0.906] / 0.889 [0.869, 0.909] |
| the same + error feedback on gate/up, 4-bit | 0.01434 | 0.02695 | 96.51 / 92.83 | 0.694 [0.664, 0.727] / 0.734 [0.712, 0.758]; vs the row above 0.982 [0.939, 1.028] / 0.976 [0.952, 1.000] |
| the same + error feedback, 2-bit | not run | | | |
| fitted levels on the integer grid (unsigned 0–127 with an offset) + E2M5, 4-bit | 0.01470 | 0.02820 | 96.40 / 92.30 | 0.712 [0.674, 0.751] / 0.768 [0.737, 0.802]; vs float levels 1.007 [0.969, 1.043] / 1.021 [0.989, 1.054] |

The prototype run was repeated and gave the same KL to every printed digit (the substitution is deterministic). KL moves less than the weighted error: the prototype is 0.71 / 0.75 / 0.88 of oQe in weighted error and 0.80–0.83 / 0.82–0.83 / 0.87–0.89 in KL; changes 1–3 are 0.79 / 0.85 / 0.85 of the prototype in weighted error and 0.89–0.91 / 0.89–0.93 / 0.88–0.89 in KL.

## 6. Error feedback across columns (GPTQ / OBQ style) under the codebook

Needs the full second moments `H = X^T X` of a layer's inputs, which oQe's imatrix (a diagonal) does not hold. Captured for 12 sampled experts of layers 3, 24, 47 from oQe's own calibration text through the BF16 model: 245,760 tokens to fit, 98,304 other tokens to test. Score: the true output error `tr(D H D^T) / tr(W H W^T)`, `D = W − W^`, on the held-out split. "F" is fitted levels + E2M5 + exhaustive search, no feedback.

| held-out output error, relative to F | 4-bit gate/up (11 experts) | 3-bit gate/up (4) | 2-bit gate/up (4) | 4-bit down (8) |
|---|---|---|---|---|
| oQe | 1.795 | 1.594 | 1.356 | 1.730 |
| prototype | 1.243 | 1.181 | 1.163 | 1.237 |
| F | 1 | 1 | 1 | 1 |
| F + feedback, the expert's own H, damping 0.1 | 0.596 (0.486–0.701) | 0.585 | 0.573 | 0.941 (0.816–1.110) |
| F + feedback, the expert's own H, damping 1.0 | 0.569 (0.513–0.636) | 0.568 | 0.560 | 0.901 (0.798–0.959) |
| **F + feedback, the layer's correlation matrix under the expert's imatrix diagonal** | **0.611 (0.537–0.681)** | **0.616** | **0.607** | not measured |
| prototype's format + feedback (own H, 0.1) | 0.703 | 0.638 | 0.660 | 1.108 |
| oQe's affine format + feedback (own H, 0.1) | 1.052 | 0.918 | 0.767 | 1.626 |

- The imatrix-weighted error and the true output error agree on the candidates without feedback (prototype / F: 1.24 by both), so stage 1's metric ranks formats correctly. It is blind to feedback: the weighted error rises 20–44% while the true error falls 39%.
- For gate/up the gain does not need a Hessian per expert. `H_e = D_e^1/2 C D_e^1/2`, with `C` the correlation matrix of the layer's MLP input (one 2560 × 2560 matrix per layer) and `D_e` the expert's existing imatrix diagonal, gives 0.61 against 0.60 with the expert's own H, and generalizes better (fit/test 0.96 against 0.51; the own-H version overfits experts with few tokens). One Cholesky factor per layer then serves all 512 experts.
- For down the gain is small (−6% to −10%) and needs a 640 × 640 matrix per expert. Not pursued.
- Feedback helps oQe's affine format as much, so oQeL's advantage over oQe is unchanged by it (0.56 without, 0.58 with).
- Cost: calibration collects one K × K matrix per layer (26 MB each in float32, 1.26 GB for Flash-Next); the encoder codes groups left to right. The GPU version (one Metal thread per row and group, later columns updated by matmuls per block of 128) reproduces the numpy reference: held-out output error 0.001502 against 0.001500 and 0.001389 against 0.001388 on two experts, the same reconstruction on 99.6–99.7% of the weights. A whole Flash-Next layer (512 experts, gate/up with feedback, down without) takes 6.7–7.0 s. Nothing changes on disk or at inference.
- **Model level: the gain does not transfer.** With feedback on every gate/up of the 48 layers (6.7 s per layer on the GPU), KL at 4 bits moves by −1.8% [−6.1, +2.8] on code and −2.4% [−4.8, 0.0] on prose against the same format without feedback. The build is right: layer 24 taken from the built bundle shows the sampled experts' held-out gate/up error at 0.0015 / 0.0019 / 0.0014 / 0.0017 against 0.0027 / 0.0029 / 0.0024 / 0.0026 without feedback. So a 40% cut of the gate/up output error on calibration-like text buys about 2% of KL, where the 21% cut of the weighted error from changes 1–3 buys 9–11%. Feedback lowers the error along the directions the calibration inputs vary in and raises it elsewhere (its imatrix-weighted error is 20–25% higher); the logits do not reward that trade.
- **Why: the KL is far from additive in the two projections** (4-bit, fitted levels + E2M5):

  | substituted | KL code | KL prose | share of "both" |
  |---|---|---|---|
  | gate/up and down | 0.01460 | 0.02761 | 1 |
  | gate/up only (down stays BF16) | 0.01235 | 0.02313 | 0.85 / 0.84 |
  | down only | 0.01092 | 0.01976 | 0.75 / 0.72 |
  | gate/up only, with feedback | 0.01087 | 0.02073 | 0.880 [0.840, 0.920] / 0.896 [0.862, 0.928] of the gate/up-only row |

  Either projection alone already produces 72–85% of the total. In isolation feedback does lower the KL of gate/up by 10–12% (from a 39% cut of its output error), but with down's error present the total moves 2%. The same concavity is why a 21% cut of the weighted error in every projection (changes 1–3) gives 9–11% of KL: the mean KL is carried by a tail of tokens (mean 0.0146, median 0.0009 on code) that a smaller weight error does not rescue in proportion.

## 7. Inference cost of each candidate

| Candidate | Rows kernel | How established |
|---|---|---|
| exhaustive search, headroom, phase search, error feedback | identical | same tensors, same kernel source; only other code values |
| fitted levels | identical arithmetic, other constants in `LQ_LEVELS_b` | by construction |
| E2M5 (or E3M4) byte | `lq_scale` shifts by 5 instead of 7; same instruction sequence. It is the one function every Lloyd kernel shares (rows, tile loader, NAX gather) | by construction; A/B on the M3 Ultra agrees (below) |
| two tables per group | a table offset per group in the level lookup | measured, not free |
| a level table per layer as an operand | not needed (§4) | not measured |

Paired A/B of the prototype's decode rows kernel (`gather_qmv`) against source variants, Flash-Next expert shapes, 3-bit, 1200 pairs per shape, samples of 8 launches, rotating order (variant / prototype, ratio of medians):

| shape | same source (A/A) | E2M5 | two tables |
|---|---|---|---|
| gate+up, 1 token | 0.9940 | 0.9949 | 0.945 |
| down, 1 token | 0.9946 | 0.9959 | 0.993 |
| gate+up, 3 tokens | 0.9991 | 1.0007 | 0.937 |
| down, 3 tokens | 0.9992 | 1.0006 | 1.036 |
| gate+up, 8 tokens | 0.9991 | 0.9985 | 0.924 |
| down, 8 tokens | 0.9967 | 0.9974 | 1.025 |

- E2M5 is within 0.2% of the A/A in every shape. The one-token A/A (0.994) is outside a 0.997–1.003 noise band, so this harness alone cannot show E2M5 free at one token; the claim for E2M5 rests on the source being the same instruction sequence. The bench used bytes with exponent field 1–2; subnormal bytes (exponent 0) were not timed.
- Two tables: 2.5–3.6% slower on down (K = 640, lanes of 8) at 3 and 8 tokens, 5–8% faster on gate+up. A first run at 4 bits with a noisier harness showed the same pattern (down +3.7% to +9.5%). Not free: a loss in one shape is not offset by a gain in another. It would need kernel work.
- Not measured: the M5 Max (NAX tile path), prefill tiles on either machine, whole-model speed.

## 8. Ruled out, or not free

- **Per-group table choice** (two or four tables, 6- or 5-bit scale): −5.7% at 4 bits, −12% at 3, −12% to −18% at 2 on top of fitted levels + E2M5, but slower on down rows (§7). Not free as implemented.
- **A level table per layer or per expert**: no gain on experts (§4).
- **Symmetric (odd) levels, no orientation**: worse (§4).
- **Row-scale phase search**: worthless with E2M5 (§4).
- **Dropping the row scale for one scale per tensor**: loses 0.5% with E2M5 and saves 0.025 bit per weight; left as is.
- **A bias per group, or a scale per column**: the rows kernel has no `sum(x)` term and the layers have no bias; a per-column scale would have to be folded into the producer of the residual stream and into every other reader. Not free.
- **Column permutation, Hadamard rotation, trellis or vector codes**: need a gather, a transform or a different decode at inference.
- **Feedback on down with per-expert Hessians**: −6% to −10% of down's error for a 640 × 640 matrix per expert in calibration; not worth it now.
- **The bit-budget plan** ranks layers by `_measure_sensitivity*` → `_temporary_quantize_block` → `_qdq_weight_only`, which is `mx.quantize` (MLX's plain min/max affine): neither oQe's weighted fit nor a plugin's `encode`. In Flash-Next the plan keeps routed experts at the base bits whatever their score, so the codec is unaffected there. For dense families the ranking and the size estimate (`_bytes_per_group`, affine) are both affine's while the layers are coded by the plugin: unmeasured, and a change for oMLX's quantizer (rank through `fmt.encode` / `decode` when a format is active; price the row scales).

## 9. Recommendation

Adopt before the format is final (all free at inference; KL of the set against the prototype: −11.5% / −8.9% at 4 bits, −7.4% / −10.7% at 3, −12.3% / −11.1% at 2, code / prose):

| # | Change | Gain (weighted error vs prototype, cumulative) | Cost | Disk layout |
|---|---|---|---|---|
| 1 | Encoder: try every value of the scale byte whose scale lies in a window around `max|w_g| / level_top` (factors 0.65–2.6 at 4 bits, 0.45–2.5 at 3, 0.3–2.2 at 2), both orientations; row scale with headroom 1.5 | −4% / −5% / −1% | encoder 3.6–4.1 s per Flash-Next layer instead of 1.3–1.8 s | none: encoder only |
| 2 | Level table fitted by weighted Lloyd, written in the checkpoint's config and compiled into the kernel as constants (the face's key carries the table) | −12% / −12% / −14% | a fit over a sample of the checkpoint's matrices (seconds); kernel source keyed by the table | none for the tensors; the declared levels change, so every code changes |
| 3 | Scale byte = orientation (bit 7) + E2M5 magnitude (bits 5–6 exponent, bits 0–4 mantissa): `float(as_type<half>(ushort((b & 0x7F) << 5)))` times a signed constant | −21% / −15% / −15% | one shift constant in `lq_scale`; the byte is no longer FP8, so the reference decode cannot use `mx.from_fp8` | same tensors, shapes and dtypes; the byte's meaning changes |
| 4 | Keep the levels on the integer grid: integers 0–127 minus an integer offset (4-bit: 0, 14, 24, 32, 39, 46, 52, 58, 64, 71, 78, 85, 94, 103, 113, 127 minus 59; 3-bit: 0, 22, 37, 50, 64, 81, 101, 127 minus 53; 2-bit: 0, 42, 77, 127 minus 51) | costs +0.6% / +0.2% / 0% error; KL at 4 bits 1.007 / 1.021 of the float table, inside the interval | none in the rows kernel (the table holds the same numbers as floats) | none; it keeps sg8 and A8 possible for these checkpoints later |

Keep: the group of 16, the orientation bit, the row scale, one table per bit width for the experts.

Do not adopt now:
- Error feedback across columns: −39% output error on gate/up but −2% KL (§6). It never touches the format, so it can be revisited later.
- Two or four tables per group: −6% to −18% error, not free in the rows kernel as implemented (§7).
- Groups of 32 or 64: they give back most or all of oQeL's gain over oQe (§12).

What the released format (layout revision 1) took: 1 and 3 as above, and 2 with the table written in the checkpoint's record and handed to the kernel as data (a table oMLX stages in threadgroup memory) rather than compiled in as constants. For 4 it holds the levels as signed bytes, integers within −128..127 with zero kept and the top at 127, instead of 0–127 minus an offset, and its row scales are bfloat16; both were measured in [codec-study-128.md](codec-study-128.md), §7.

Notes for the implementation:
- 1 changes only the encoder. 2, 3 and 4 change what a published checkpoint means: they are the ones to settle before publishing. The plugin's declaration (`levels`, `group_scale`) should name them, and a prototype checkpoint (cubic, E4M3) must keep loading under its own declaration or be refused.
- E2M5 magnitudes, up to the constant: exponent field 0 → `m/32 · 2`, else `(1 + m/32) · 2^e`; 127 values from 0.0625 to 15.75 (three octaves at 32 steps each, linear below). Row scale = `1.5 · max|w_row| / (level_top · 15.75)` in those units.
- The integer tables above were measured with the real offsets 59.03, 52.95 and 51.07; rounding the offset to an integer moves every level by at most 0.07 of a unit and was not re-measured here (it was in [codec-study-128.md](codec-study-128.md), §7).
- A group of all zeros: the study's search gives it the smallest scale and the level nearest zero; the plugin should write byte 0 (magnitude 0), as the prototype does.
- The fitted tables come from Flash-Next's routed experts. On Flash-Next's dense matrices they still beat the cubic at 4 and 3 bits but not on attention k and v at 2 bits (§4), so the quantizer should fit the table on the checkpoint it is coding rather than ship one table for every family.
- Face rules: none of 1–4 changes a tensor's layout (all row-major) or the face's constructor. See §12 for the existing `lane * 8 / 16`.

## 10. Files

The study's scripts, intermediate outputs and logs are not published. Its fitted tables are in §4. This package's tests pin what the package reproduces of the study: the float tables (`tests/support.py`), the reference search's error on fixed data (`tests/test_encode.py`) and the Lloyd fit (`tests/test_fit.py`).

## 11. Not measured

- Not run: KL with error feedback at 2 bits; the kernel A/B at 4 bits with the tighter harness.
- Not measured: anything on the M5 Max (NAX tile path); prefill and whole-model speed; subnormal scale bytes in the kernel A/B; other families (the fitted tables come from Flash-Next experts only); the integer tables with the offset rounded to an integer (measured later, [codec-study-128.md](codec-study-128.md) §7); KL of groups of 32 and 64 and of the affine-64 layout with a level table; feedback on down, with other damping, or with more calibration tokens; MTP acceptance under any candidate; the bit-budget plan ranked by the plugin's own error.
- The earlier KL −10% itself was not reproduced on its two builds (no longer available); §3 re-measures the same codec by substitution.

## 12. Layouts: group size and integer level grids

Same sample, metric and rows as §4. Error relative to the prototype, geometric mean over the 24 held-out matrices; "oQe" is the ratio to oQe's own fit at the same nominal bits. All layouts spend the same side bits per weight (0.5): group 16 = orientation + E2M5 byte; group 32 = orientation + 15-bit scale; group 64 = orientation + 31-bit scale; "affine 64" = oQe's own layout (bf16 scale and bf16 bias per 64) with the codes read through a fitted level table. The larger groups are searched at E2M5's scale density, so an unlimited scale would give them at most 1% more at 4 bits and 0.3% below. Integer tables are the fitted float table scaled and rounded, not refitted.

| Layout, levels | 4-bit | oQe | 3-bit | oQe | 2-bit | oQe |
|---|---|---|---|---|---|---|
| group 16, float | 0.791 | 0.560 | 0.849 | 0.634 | 0.853 | 0.746 |
| group 16, signed integers within ±127 | 0.792 | 0.561 | 0.850 | 0.634 | 0.853 | 0.746 |
| group 16, unsigned 0–127 with an offset | 0.796 | 0.564 | 0.851 | 0.635 | 0.853 | 0.746 |
| group 16, signed within ±31 | 0.819 | 0.580 | 0.855 | 0.638 | 0.853 | 0.747 |
| group 16, unsigned 0–15 (the raw code at 4 bits) | 1.173 | 0.831 | 0.970 | 0.723 | 0.853 | 0.747 |
| group 32, float | 1.097 | 0.777 | 1.131 | 0.844 | 1.052 | 0.921 |
| group 32, signed ±127 | 1.098 | 0.778 | 1.132 | 0.845 | 1.052 | 0.921 |
| group 32, unsigned 0–127 | 1.110 | 0.787 | 1.134 | 0.846 | 1.053 | 0.921 |
| group 64, float | 1.370 | 0.971 | 1.366 | 1.019 | 1.200 | 1.050 |
| group 64, signed ±127 | 1.372 | 0.972 | 1.367 | 1.020 | 1.200 | 1.050 |
| group 64, unsigned 0–127 | 1.372 | 0.972 | 1.366 | 1.019 | 1.200 | 1.050 |
| affine 64 (scale and bias), fitted table, float | 1.169 | 0.828 | 1.169 | 0.872 | 1.110 | 0.972 |
| affine 64, fitted table, unsigned 0–127 | 1.175 | 0.832 | 1.172 | 0.874 | 1.110 | 0.972 |
| affine 64, uniform codes (this study's fit of oQe's layout) | 1.448 | 1.026 | 1.372 | 1.023 | 1.168 | 1.022 |

- **Integer levels are free in accuracy.** Seven-bit integers move the error by +0.1% (signed) to +0.6% (unsigned) at 4 bits and by nothing measurable at 3 and 2 bits. Five-bit signed integers cost 3.5% at 4 bits. A table of integers 0–127 with an integer offset is also a signed table within ±127, so one table can serve both integer kernels.
- **The group size is the whole cost.** Orientation + scale per 32 is worse than the prototype (1.05–1.13) and per 64 no better than oQe. The gain of oQeL over oQe is mostly the scale per 16 weights.
- **A level table inside oQe's own layout** (group 64, scale and bias) is 0.83 / 0.87 / 0.97 of oQe. The last row is this study's simpler fit of that layout with uniform codes: it lands 2–3% above oQe's own fit, so the two rows above it are pessimistic by about that much.
- KL of the integer-grid finalist (group 16, unsigned 0–127 with an offset, E2M5, 4-bit): 0.01470 / 0.02820, that is 1.007 [0.969, 1.043] / 1.021 [0.989, 1.054] of the float-level version: no measurable cost. The other layouts were not run at model level.

What each layout asks of oMLX's kernels: its decode rows kernel (the dot face), its sg8 verify kernel for 4–8 rows, its A8 kernel (INT8 × INT8) and its NAX prefill tile loop. This is from reading those kernels' source; nothing was run.

| Layout | Rows kernel (dot face) | sg8, verify at 4–8 rows | A8, INT8 × INT8 | NAX prefill tile loop |
|---|---|---|---|---|
| group 16, float levels (prototype, recommendation 1–3) | as now | no: operands must be exact integers | no | its own tile loader (the prototype has one); the loop's group-64 correction does not apply |
| group 16, unsigned 0–127 + integer offset | as now (the table holds the integers minus the offset) | operand = `128 + level[code]` (a lookup replaces the raw code); the fold becomes `s * (acc − (128 + offset) * sum(x))`; two folds per 32-wide K block | levels minus the offset are INT8; its fragment is 16 deep, so one group per fragment; the bias term is unused | as above |
| group 16, signed ±127 | as now | no (unsigned operands) | as the row above | as above |
| group 32 | as now | one fold per K block, with the lookup | two fragments per group | as above |
| affine 64 + level table | MLX's affine arithmetic with a lookup on the code: a member of the affine family, not of the Lloyd one | unchanged except the lookup (`128 + level[code]`, level 0–127) | unchanged except the lookup | unchanged except the lookup when it dequantizes |

No integer kernel can take any codebook layout strictly unchanged: each needs the code-to-level lookup. With it, "unsigned 0–127 with an integer offset" is the grid that opens both sg8 and A8, at +0.6% error.

Face rules. Row-major: every layout above keeps codes, scales and row scales row-major. Constructor linear in `lane`: for a group of 16 the scale pointer of a lane of 8 values is `lane * 8 / 16` (not linear); it is linear only when a lane holds whole groups, that is lanes of 16 for every K with group 16. Groups of 32 or 64 make it worse (`lane * VPT / G` floors more), not better. None of the recommended changes (1–3, integer levels) alters this.
