# oQeL codec study: groups of 128

Measured on 2026-11-15, on an M3 Ultra. Extends the codec study ([codec-study.md](codec-study.md)) with one question: would groups of 128, as in MiMo V2.5, serve oQeL? It also measures the last two choices of the released format, signed integer level tables and bfloat16 row scales (§7). The study was stopped before every run had finished: everything measured is below, and what was not run is listed in §9.

At the time of these runs the layout chosen after the first study was group 16 with its levels on the integer grid 0–127 minus an integer offset (codec-study.md §9, row 4); the tables below call it "0–127 grid". The released format (layout revision 1) instead holds its levels as signed bytes and its row scales in bfloat16, both measured in §7.

## 0. Answer

Status: groups along K complete (weight space and KL at 4/3/2 bits); block FP8 against 8-bit affine complete (weight space); the checks of §7 (G1, G3, the dense k/v check, signed int8 levels, 16-bit row scales) complete except the int8 table's 3-bit KL; 2-D blocks fitted but not scored (§5, §9).

- **The reference.** oQ gives routed experts group 64 in every model, MiMo V2.5 included (§1). MiMo V2.5's "128" is its release format, block FP8: E4M3 codes with one float32 scale per 128 x 128 block.
- **Groups of 128 along K with one scale byte** (0.0875 side bit per weight against 0.525 for group 16) make Flash-Next's checkpoint 6.6 GB smaller at every width (4-bit: 101.2 against 107.8 GB; oQe 107.4) and give back the format's whole accuracy gain: weighted error 1.14 / 1.15 / 1.14 of oQe at 4 / 3 / 2 bits, KL 1.00 / 1.06, 1.09 / 1.10, 1.18 / 1.16 of oQe (code / prose), where group 16 is 0.71 / 0.77, 0.76 / 0.75, 0.79 / 0.78 (0–127 grid).
- **Spending group 16's side bits on a group of 128 does not beat group 16**: the best use of 64 side bits per 128 weights is eight sub-scales of 16, i.e. group 16 again (1.013 / 1.004 / 1.001 of its error); a wider scale, scale + offset or 64 tables gain 0.4–12% over the one byte and stay at oQe's error.
- **At equal checkpoint size group 128 is as good as group 16**: group 128's KL is 0.94 / 0.98 (4-bit point) and 0.89 / 0.92 (3-bit point) of group 16's KL interpolated to the same bits per weight, and every orientation-and-byte layout (groups 32, 64, 128, super-blocks) lies on that curve within about ±10% in weight error. oQe's affine layouts lie 1.2–1.7x above it. So the group size picks a point on the curve (a 6% smaller checkpoint at the same nominal width, with oQe's accuracy), not a better curve.
- **Block FP8 for the 8-bit layers** (§6): on every 8-bit class of a Flash-Next oQe build, E4M3 with one float32 scale per 128 x 128 block (8.002 bits) has 12x the plain error and 19–21x the importance-weighted error of oQe's 8-bit affine (8.5 bits): about the accuracy of oQe's 6-bit affine (0.90x its plain, 1.6x its weighted error). A searched scale per block recovers 4–11%, one scale per 128 weights of a row 9–19%. oQe's 8-bit affine at group 128 (8.25 bits) is 1.36–1.44x its group-64 error. So for the 8-bit layers oQe's affine is far more accurate than block FP8, for 0.5 bit more per weight.
- **Checks on the chosen layout** (§7): the integer grid with a rounded offset holds (≤ 0.7% weighted error, KL within 1.3% / 3% of the float table); a table per layer would gain at most 0.6% on experts, so the per-checkpoint table stands.
- **Signed int8 levels and 16-bit row scales** (§7): a signed int8 table (−128..127, zero kept) is within 0.1% of the float table in weighted error at every width and, at 4 bits, equal to it in KL (1.000 / 0.985) and 0.994 / 0.964 [0.933, 0.994] of the 0–127 grid; its 3-bit KL was not finished. bf16 row scales change the weighted error by at most 0.015% (no KL needed). On dense k/v a table fitted on k/v beats the expert table by 14–20% (held out), and the format beats oQe there at every width.

## 1. The reference: what group size oQ gives MiMo V2.5 and Flash-Next

Read from oMLX's `omlx/oq.py` (the quant-plugins fork as of 2026-11-15) and checked against files on disk (no weights downloaded).

- oQ's default group is 64 (`_OQ_DEFAULT_GROUP_SIZE = 64`; `group_size=64` in the quantize entry points; `_gs_for_mode` returns it unchanged). `universal_quant_predicate` has one exception, `gs()`: 128 when the config's expert count is at least 150, 64 for routers. But `gs()` is used only where the predicate answers with an explicit `bits(n)` floor, and every oQ level (2 to 6) runs the byte-budget plan (`_OQ_BPW_TARGETS`), under which those floors are: shared experts (8 bits), linear-attention `conv1d` (8) and `out_proj` (5, unless the plan already gave it more), `ssm_out`, `lora.2`. Routed experts at the base width are answered `True` and take the caller's group, 64; every plan boost (head, embeddings, the always-on ladder, the oQ3.5 expert `down_proj` boost, the oQ2.5/2.7 expert boosts) is priced and written at 64 (`_OQ_DEFAULT_GROUP_SIZE`); dense models below 3 bits lift their always-on tensors to 3 bits at group 128 (`_DENSE_FLOOR_GROUP_SIZE`). So in oQ, routed experts are at group 64 in every model; 128 is for a few always-on tensors.
- The expert count is read from `num_local_experts` or `num_experts` (or Inkling 2's `n_routed_experts` only for Inkling 2). Flash-Next (`qwen4_exp`, `num_experts: 512`) passes the test. A real Flash-Next oQ4e build agrees (its safetensors headers): routed experts gate/up/down at group 64, shared-expert gate/up/down at 8 bits group 128, `linear_attn.out_proj` at 5 bits group 128.
- **MiMo V2.5 does not.** Its published `config.json` (read without the weights) declares `n_routed_experts: 256` and neither `num_experts` nor `num_local_experts`, so the predicate counts 0 experts and every MiMo V2.5 tensor oQ quantizes is at group 64, routed experts included. (MiMo V2.5 has 48 layers, 256 experts, top 8, hidden 4096, expert width 2048; V2.5-Pro 70 layers, 384 experts, hidden 6144.)
- **Where MiMo's 128 comes from**: block FP8, the layout of Xiaomi's MiMo V2.5 / V2.5-Pro and DeepSeek V3 releases: `quantization_config = {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]}` (read in the MiMo V2.5 config): unpacked uint8 E4M3 codes, one float32 scale per square 128 x 128 block of the matrix (`[N/128, K/128]` scales), 8 + 32/16384 = 8.002 bits per weight. Each E4M3 value carries its own exponent, so one scale per 16,384 weights works there; 2–4-bit codes have none. So this study measures three things: groups of 128 along K for the 2–4-bit codes (§3, §4), 2-D blocks (128 x 128, 16 x 128, 128 x 16) for the same codes (§5), and block FP8 itself against oQe's 8-bit affine on the layers a Flash-Next oQe checkpoint stores at 8 bits (§6).

## 2. Method

Same as [codec-study.md](codec-study.md) §2 and §12, unchanged where not said otherwise.

- Stage 1, weight space: the 48 sampled routed-expert matrices of Flash-Next (seed 20261115); level tables fitted by weighted Lloyd on layers 0, 12, 36 (128 rows per matrix, seed 11), every number reported on layers 3, 24, 47 (24 matrices, 256 rows, seed 7: the rows of codec-study.md §4 and §12). Metric: `sum d (w - w^)^2 / sum d w^2` with oQe's imatrix `d`. Each layout's error is a geometric mean of per-matrix ratios to the prototype (min–max over the 24 matrices), and to oQe at group 64 and 128, oQe's own fit (`omlx.oq._weighted_affine_quantize`) recomputed on the same rows.
- The scale byte everywhere below is the one the first study chose: orientation bit + E2M5 magnitude, full search of every byte value in the window, row scale with headroom 1.5. Every layout gets its own table, fitted from the group-16 table (30 Lloyd rounds for the byte layouts, 8 for the others).
- The search runs as a Metal kernel for any group size (one thread per group). Checked against the study's MLX reference search: the same error to 7 digits and the same codes at groups 16 and 128, 2 and 4 bits; at group 16 its outputs are bit-identical to the first study's Metal search.
- Stage 2, model level: the BF16 model with the 48 layers' routed experts replaced by a candidate's reconstruction; KL(BF16 ‖ candidate) over the same code and prose texts (16,384 tokens each) against the first study's stored reference log-probabilities; paired bootstrap intervals over blocks of 64 tokens. One change, to fit a 50 GB scratch-disk limit: layers 0–35 are coded into a bundle on disk, layers 36–47 are coded inside the KL process by the same function. The first study's group-16 and oQe group-64 KL runs are reused (the substitution is deterministic; the first study repeated one run to every printed digit).
- Bits per weight are exact for Flash-Next's routed experts: 2/3 of the 120,795,955,200 weights are gate/up (K = 2560), 1/3 down (K = 640), so a float32 row scale costs 0.025 bit per weight. Checkpoint size = the routed experts at that rate + everything else as in the real builds' headers (oQ4e: 39.49 GB outside the routed experts, of which 32.04 GB PLE table and 1.42 GB MTP-head experts; oQ3e: 39.72 GB; no oQ2e build exists, so the 2-bit sizes use oQ3e's 39.72 GB). The oQ4e build is 107.44 GB, the oQ3e build 92.57 GB.

## 3. Weighted error: groups along K (1-D)

24 held-out expert matrices. Error as the geometric mean of per-matrix ratios to oQe at group 64 (same bits), and to group 16 (float table); bits per weight exact (codes + every side tensor); checkpoint = Flash-Next with these experts (§2).

| layout (side bits per weight) | 4-bit: GB | vs oQe g64 | vs g16 | 3-bit: GB | vs oQe g64 | vs g16 | 2-bit: GB | vs oQe g64 | vs g16 |
|---|---|---|---|---|---|---|---|---|---|
| oQe, group 64 (0.5) | 107.44 | 1 | 1.784 | 92.57 | 1 | 1.578 | 77.47 | 1 | 1.340 |
| oQe, group 128 (0.25) | 103.66 | 1.290 | 2.301 | 88.80 | 1.212 | 1.913 | 73.70 | 1.122 | 1.503 |
| prototype (0.525) | 107.82 | 0.709 | 1.264 | 92.95 | 0.746 | 1.178 | 77.85 | 0.875 | 1.173 |
| **group 16, float table (0.525)** | 107.82 | **0.560** | 1 | 92.95 | **0.634** | 1 | 77.85 | **0.746** | 1 |
| group 16, integer table, 0–127 grid (0.525) | 107.82 | 0.564 | 1.007 | 92.95 | 0.635 | 1.002 | 77.85 | 0.746 | 1.000 |
| group 32, one byte (0.275) | 104.04 | 0.776 | 1.385 | 89.17 | 0.843 | 1.331 | 74.07 | 0.921 | 1.235 |
| group 64, one byte (0.15) | 102.15 | 0.969 | 1.728 | 87.29 | 1.013 | 1.599 | 72.19 | 1.050 | 1.407 |
| **group 128, one byte (0.0875)** | **101.21** | **1.136** | 2.027 | **86.34** | **1.151** | 1.817 | **71.24** | **1.137** | 1.524 |
| group 128, one byte, integer table | 101.21 | 1.142 | 2.037 | 86.34 | 1.153 | 1.819 | 71.24 | 1.137 | 1.524 |
| group 128 with group 16's table (not refitted) | 101.21 | 1.167 | 2.082 | 86.34 | 1.185 | 1.870 | 71.24 | 1.153 | 1.545 |
| group 128 without the orientation bit (0.0797) | 101.09 | 1.217 | 2.172 | 86.22 | 1.235 | 1.950 | 71.12 | 1.194 | 1.600 |
| group 128, unlimited scale (bound for any wider scale) | | 1.131 | 2.019 | | 1.150 | 1.815 | | 1.137 | 1.524 |
| group 128, scale + offset: oQ affine 128, fitted table (0.25) | 103.66 | 1.042 | 1.860 | 88.80 | 1.068 | 1.686 | 73.70 | 1.103 | 1.478 |
| the same, integer table | 103.66 | 1.046 | 1.866 | 88.80 | 1.069 | 1.687 | 73.70 | 1.104 | 1.479 |
| the same, float32 scale and offset (0.5) | 107.44 | 1.039 | 1.853 | 92.57 | 1.068 | 1.685 | 77.47 | 1.103 | 1.478 |
| oQ affine 128, uniform codes (this study's fit) | | 1.318 | 2.352 | | 1.239 | 1.955 | | 1.142 | 1.530 |
| group 128 + a choice of 4 tables (0.103) | 101.45 | 1.044 | 1.862 | 86.58 | 1.075 | 1.696 | 71.48 | 1.089 | 1.459 |
| group 128 + 16 tables (0.119) | 101.68 | 1.001 | 1.786 | 86.81 | 1.035 | 1.634 | 71.71 | 1.067 | 1.430 |
| group 128 + 64 tables (0.134) | 101.92 | 0.995 | 1.775 | 87.05 | 1.031 | 1.628 | 71.95 | 1.063 | 1.425 |
| super-block 128, orientation per 16, no sub-scale (0.15) | 102.15 | 0.919 | 1.640 | 87.29 | 0.929 | 1.466 | 72.19 | 0.952 | 1.276 |
| super-block 128, orientation + 3-bit sub-scale per 16 (0.3375) | 104.99 | 0.797 | 1.423 | 90.12 | 0.791 | 1.248 | 75.02 | 0.800 | 1.072 |
| **super-block 128, orientation + 6-bit sub-scale per 16 (0.525, equal size)** | 107.82 | 0.568 | 1.013 | 92.95 | 0.636 | 1.004 | 77.85 | 0.747 | 1.001 |

Read-outs:
- The group size is the cost, not the scale's precision, its offset or the table: at 4 bits an unlimited scale per 128 gains 0.4% over the byte, refitting the table for 128 gains 2.7%, scale + offset instead of the row scale and byte 8%, a choice of 64 tables 12%; one scale per 16 weights halves the error.
- The orientation bit still pays at 128 (7% at 4 bits, 5–7% below), and so does refitting the table for the group size (2–3%). The integer grid is free at every group size (≤ 0.6%).
- What a group of 16 buys is the scale every 16 weights: the super-block layouts show it directly (0.15 → 0.34 → 0.525 side bit: 0.92 → 0.80 → 0.57 of oQe at 4 bits). The orientation per 16 alone, without any sub-scale, already takes group 128's 1.136 down to 0.919.
- oQe's own fit at group 128 is 1.29 / 1.21 / 1.12 of oQe at 64; the one-byte group 128 is 0.88 / 0.95 / 1.01 of oQe at 128 with 0.16 side bit less.

## 4. KL to BF16

Experts substituted in the BF16 model; KL(BF16 ‖ candidate), paired bootstrap intervals over blocks of 64 tokens. Group 16 and oQe group 64 rows are the first study's runs.

| 4-bit experts | GB | KL code | KL prose | top-1 code / prose | vs oQe g64 (code / prose) | vs group 16 float |
|---|---|---|---|---|---|---|
| oQe, group 64 | 107.44 | 0.02065 | 0.03672 | 95.64 / 91.35 | 1 | 1.414 [1.349, 1.485] / 1.330 [1.287, 1.378] |
| oQe, group 128 | 103.66 | 0.02309 | 0.04140 | 95.27 / 91.54 | 1.118 [1.063, 1.175] / 1.127 [1.092, 1.165] | 1.582 [1.506, 1.662] / 1.500 [1.445, 1.557] |
| group 16, float table | 107.82 | 0.01460 | 0.02761 | 96.45 / 92.62 | 0.707 [0.673, 0.742] / 0.752 [0.726, 0.777] | 1 |
| group 16, integer table (0–127 grid) | 107.82 | 0.01470 | 0.02820 | 96.40 / 92.30 | 0.712 [0.675, 0.748] / 0.768 [0.735, 0.802] | 1.007 [0.971, 1.045] / 1.021 [0.989, 1.056] |
| **group 128, one byte** | **101.21** | **0.02059** | **0.03886** | 95.74 / 91.28 | **0.997 [0.945, 1.056] / 1.058 [1.026, 1.090]** | 1.410 [1.342, 1.485] / 1.408 [1.365, 1.453] |

| 3-bit experts | GB | KL code | KL prose | top-1 code / prose | vs oQe g64 (code / prose) | vs group 16 float |
|---|---|---|---|---|---|---|
| oQe, group 64 | 92.57 | 0.04786 | 0.08707 | 93.39 / 86.88 | 1 | 1.298 [1.235, 1.361] / 1.369 [1.329, 1.410] |
| oQe, group 128 | 88.80 | 0.05610 | 0.10009 | 92.93 / 85.85 | 1.172 [1.129, 1.216] / 1.150 [1.120, 1.179] | 1.521 [1.455, 1.589] / 1.574 [1.526, 1.626] |
| group 16, float table | 92.95 | 0.03688 | 0.06360 | 94.27 / 88.95 | 0.771 [0.735, 0.810] / 0.730 [0.709, 0.753] | 1 |
| group 16, integer table (0–127 grid) | 92.95 | 0.03638 | 0.06544 | 94.37 / 88.78 | 0.760 [0.726, 0.797] / 0.752 [0.730, 0.773] | 0.987 [0.957, 1.016] / 1.029 [1.009, 1.049] |
| **group 128, one byte** | **86.34** | **0.05219** | **0.09619** | 93.08 / 86.20 | **1.090 [1.046, 1.136] / 1.105 [1.078, 1.132]** | 1.415 [1.353, 1.481] / 1.512 [1.467, 1.558] |

| 2-bit experts | GB | KL code | KL prose | top-1 code / prose | vs oQe g64 (code / prose) | vs group 16 float |
|---|---|---|---|---|---|---|
| oQe, group 64 | 77.47 | 0.13729 | 0.25543 | 88.93 / 77.92 | 1 | 1.282 [1.241, 1.323] / 1.289 [1.263, 1.316] |
| oQe, group 128 | 73.70 | 0.15609 | 0.27934 | 88.29 / 76.98 | 1.137 [1.106, 1.171] / 1.094 [1.073, 1.116] | 1.458 [1.415, 1.506] / 1.410 [1.381, 1.438] |
| group 16, float table | 77.85 | 0.10706 | 0.19816 | 90.46 / 79.96 | 0.780 [0.756, 0.805] / 0.776 [0.760, 0.792] | 1 |
| group 16, integer table (0–127 grid) | 77.85 | 0.10847 | 0.19975 | 90.36 / 79.86 | 0.790 [0.763, 0.817] / 0.782 [0.766, 0.799] | 1.013 [1.000, 1.027] / 1.008 [0.999, 1.018] |
| **group 128, one byte** | **71.24** | **0.16158** | **0.29744** | 88.09 / 76.15 | **1.177 [1.142, 1.214] / 1.164 [1.142, 1.187]** | 1.509 [1.460, 1.563] / 1.501 [1.472, 1.530] |

At 2 bits group 128 with one byte is 1.035 [1.004, 1.067] / 1.065 [1.044, 1.085] of oQe's own fit at group 128 (2.5% smaller checkpoint); at 3 bits 0.930 / 0.961 of it, at 4 bits 0.892 / 0.939.

Not run: the KL of the equal-size super-block layout at 4 bits (its weight error is within 1.3% of group 16 at every width).

**At equal size.** No layout here is measured at exactly another's size, so each is compared with group 16's curve interpolated to its bits per weight (log error or log KL linear in bits per weight between group 16's 2-, 3- and 4-bit points; a group-16 checkpoint at those sizes would need widths mixed by layer, which was not run):

| layout | bits/weight | weighted error / group 16 curve | KL / group 16 curve (code / prose) |
|---|---|---|---|
| oQe group 64, 4-bit / 3-bit | 4.500 / 3.500 | 1.718 / 1.520 | 1.382 / 1.303; 1.264 / 1.331 |
| oQe group 128, 4-bit / 3-bit | 4.250 / 3.250 | 1.518 / 1.268 | 1.226 / 1.192; 1.135 / 1.151 |
| group 128 one byte, 4-bit / 3-bit | 4.0875 / 3.0875 | 1.046 / 0.945 | 0.940 / 0.977; 0.888 / 0.920 |
| group 64 one byte, 4-bit / 3-bit | 4.150 / 3.150 | 0.980 / 0.913 | not run |
| group 32 one byte, 4-bit / 3-bit | 4.275 / 3.275 | 0.949 / 0.916 | not run |
| super-block 128, orientation per 16, 4-bit / 3-bit | 4.150 / 3.150 | 0.930 / 0.837 | not run |
| group 128 + 64 tables, 4-bit / 3-bit | 4.134 / 3.134 | 0.983 / 0.908 | not run |
| oQ affine 128 + fitted table, 4-bit / 3-bit | 4.250 / 3.250 | 1.227 / 1.118 | not run |

So every orientation-and-byte layout lies on one size–accuracy curve within about ±10%, whatever its group size, and oQe's affine layouts lie 1.2–1.7x above it. The group size only chooses where on the curve a checkpoint sits.

## 5. 2-D blocks for the 2–4-bit codes

Not measured: the study stopped before these were scored. Forms: one scale per 128 x 128, 16 x 128 (16 rows, 128 columns) and 128 x 16 block and 1 x 128, each (a) float32 scale, no row scale ("fp32"), and (b) float32 row scale + one E2M5 byte per block ("byte"); orientation bit per block. All 21 tables are fitted (6 Lloyd rounds on 256-row slabs of layers 0, 12, 36). The scores on the 24 held-out matrices were not run. A first scoring attempt failed on an index-type bug (uint32 argmin with negative offsets); its partial rows are not reported.

Bits per weight on Flash-Next's experts: 128 x 128 fp32 b + 0.0020; 128 x 128 byte b + 0.0255; 16 x 128 and 128 x 16 fp32 b + 0.0161, byte b + 0.0289; 1 x 128 fp32 b + 0.258. From the training fits only (not held out, mean training error before the last refit, 4 / 3 / 2 bits): 128 x 128 fp32 0.0130 / 0.0415 / 0.130, against 0.0072 / 0.0291 / 0.109 for the 1-D group of 128 with one byte on held-out rows. That suggests one scale per 128 x 128 block costs about 1.8x / 1.4x / 1.2x the 1-D group-128 error, but these are different rows and not a measurement to cite.

## 6. Block FP8 against oQe's 8-bit affine (the 8-bit layers)

Sample: every class a Flash-Next oQe build stores at 8 bits (oQ4e headers): attention q/k/v/o and the indexer's qk (layers 3, 23, 47), GDN in_proj_qkv / z (layers 0, 24, 46) and in_proj_a / b (24), hyper-connection input_mix down / up (attention and MLP, layers 3, 24, 47), block_inject (24), the hyper-connection mixer, shared experts gate / up / down (layers 0, 24, 47; 8 bits at group 128 in the build), shared_expert_gate, PLE key / value; lm_head and embed_tokens (four 512-row slabs each). 58 matrices from the BF16 source, contiguous rows (the whole matrix up to 1024 rows, else 1024 rows from a seeded multiple of 128). `linear_attn.out_proj` is 5 bits in the build and not sampled.

Candidates, all encodes from BF16:
- oQe 8-bit affine: `_weighted_affine_quantize(w, g, 8, d)` with the imatrix where oQe has one (`mx.quantize` for lm_head and embed_tokens, as oQe does without importance), bf16 scale and bias per g = 64 (8.5 bits) or 128 (8.25 bits).
- Block FP8, 128 x 128 (8 + 32/16384 = 8.002 bits): E4M3 by `mx.to_fp8` (round to nearest even, saturating at 448: PyTorch's conversion, which MLX copies). Scale per block either amax / 448 (the standard fit, as the MiMo and DeepSeek releases use) or searched: amax / 448 x 2^(j/64), j = −64..64, the one with the least error (importance-weighted where the imatrix has the tensor, plain otherwise).
- Block FP8 with one scale per 128 weights of a row (8.25 bits), to show the direction.

Ratio of each candidate's error to oQe's 8-bit affine at group 64, geometric mean over the class's matrices (importance-weighted error where the imatrix has the tensor, plain relative error for lm_head, embed_tokens and the mixer):

| class (matrices) | oQe 8-bit g64 error | oQe 8-bit g128 | block FP8 128x128, amax | block FP8 128x128, searched | FP8, 1 x 128 |
|---|---|---|---|---|---|
| attention q (3) | 3.1e-5 | 1.360 | 21.1 | 19.9 | 18.3 |
| attention k (3) | 4.6e-5 | 1.500 | 15.1 | 13.9 | 11.7 |
| attention v (3) | 5.4e-5 | 1.559 | 12.2 | 11.3 | 9.6 |
| attention o (3) | 2.8e-5 | 1.408 | 24.8 | 22.8 | 21.9 |
| indexer qk (3) | 3.5e-5 | 1.454 | 20.1 | 18.5 | 15.7 |
| GDN in_proj_qkv (3) | 3.1e-5 | 1.406 | 21.7 | 20.1 | 17.6 |
| GDN in_proj_z (3) | 3.1e-5 | 1.406 | 22.6 | 20.7 | 18.0 |
| GDN in_proj_a / b (1 + 1) | 2.8e-5 / 2.6e-5 | 1.648 / 1.755 | 24.6 / 27.9 | 19.1 / 20.0 | 13.1 / 10.6 |
| hyper-connection input_mix down (6) | 3.9e-5 | 1.372 | 18.0 | 16.6 | 15.8 |
| hyper-connection input_mix up (6; K = 320) | 2.2e-5 | (128 does not divide K) | 31.6 | 27.1 | 24.5 |
| hyper-connection block_inject (1; 4 rows) | 3.4e-5 | 1.441 | 18.9 | 9.8 | 18.2 |
| shared expert gate / up / down (3 each) | 3.5e-5 / 3.2e-5 / 2.6e-5 | 1.470 / 1.443 / 1.614 | 19.2 / 20.9 / 25.6 | 17.7 / 19.2 / 21.4 | 15.9 / 17.4 / 22.3 |
| shared_expert_gate (1; 1 row) | 3.5e-5 | 1.273 | 16.6 | 12.0 | 16.6 |
| PLE key / value (1 + 1) | 3.0e-5 / 3.1e-5 | 1.225 / 1.233 | 23.2 / 22.8 | 22.2 / 21.9 | 21.9 / 21.6 |
| lm_head (4 slabs, plain error) | 5.7e-5 | 1.247 | 12.4 | 12.0 | 11.6 |
| embed_tokens (4 slabs, plain error) | 5.2e-5 | 1.166 | 13.5 | 13.1 | 12.6 |
| hyper-connection mixer down / up (plain error) | 7.3e-5 / 8.8e-5 | 1.338 / – | 9.5 / 7.9 | 8.9 / 7.4 | 8.5 / 6.7 |
| **all, importance-weighted (48 matrices)** | | **1.441** (1.23–1.84) | **21.1** (9.7–142) | **18.7** (9.1–114) | **17.1** (7.3–86) |
| **all, plain error (58 matrices)** | | **1.358** (1.16–1.72) | **12.4** (1.07–22.8) | **12.0** (1.06–21.9) | **11.0** (0.92–21.7) |

- Block FP8 is the less accurate by far: at 0.5 bit per weight less, its error is about 12x oQe's 8-bit affine (plain) and about 19–21x (importance-weighted: oQe's fit spends its precision where the imatrix says, block FP8 cannot). Searching the block scale instead of amax / 448 recovers 4–11%; smaller blocks along the row (1 x 128) 9–19%. The one class where the two are close in plain error (hyper-connection input_mix up, 2.9x) is the one where oQe's weighted fit gives up plain error for the imatrix-weighted one.
- **Block FP8 at 8.002 bits is about as accurate as oQe's affine at 6 bits (6.5 bits per weight)**: oQe affine 6-bit, group 64, on the same 58 matrices has 13.8x (plain) / 13.0x (weighted) the error of its 8-bit fit; block FP8 (amax) is 0.902 (0.08–1.65) of oQe 6-bit in plain error and 1.616 (0.66–11.6) in weighted error; against oQe 5-bit (5.5 bits) it is 0.228 / 0.419. So by error, block FP8 sits between oQe's 5- and 6-bit affine, nearer 6, while costing 8 bits.
- Why (arithmetic, not measured): E4M3 has 3 mantissa bits, a relative step of 6.7–12.5% inside each octave, so every weight is kept to about 4 significant bits whatever its group; 8-bit affine puts 256 uniform levels on each group of 64. Speed of either format was not measured here.

## 7. Checks on the chosen layout

The layout chosen after the first study: groups of 16, orientation + E2M5 byte, full search, one float32 scale per row, a level table per checkpoint and bit width compiled into the Metal (the released format hands the table to the kernel as data instead; the arithmetic is the same). Same sample and metric as §3; KL as §4.

**G1, integer-grid tables** (unsigned 0–127 minus an integer offset, the offset rounded to an integer): 4-bit `0, 14, 24, 32, 39, 46, 52, 58, 64, 71, 78, 85, 94, 103, 113, 127` minus 59 (fitted offset 59.033); 3-bit `0, 22, 37, 50, 64, 81, 101, 127` minus 53 (52.946); 2-bit `0, 42, 77, 127` minus 51 (51.075).

| | 4-bit | 3-bit | 2-bit |
|---|---|---|---|
| weighted error, integer offset / float table | 1.0073 (1.005–1.019) | 1.0018 (0.996–1.003) | 1.0003 (0.999–1.001) |
| weighted error, fitted (unrounded) offset / float table | 1.0067 | 1.0019 | 1.0003 |
| KL, integer table / float table (code / prose) | 1.007 [0.971, 1.045] / 1.021 [0.989, 1.056] (first study's run, unrounded offset) | 0.987 [0.957, 1.016] / 1.029 [1.009, 1.049] | 1.013 [1.000, 1.027] / 1.008 [0.999, 1.018] |
| KL of the integer table | 0.01470 / 0.02820 | 0.03638 / 0.06544 | 0.10847 / 0.19975 |
| KL, integer table / oQe g64 | 0.712 / 0.768 | 0.760 [0.726, 0.797] / 0.752 [0.730, 0.773] | 0.790 [0.763, 0.817] / 0.782 [0.766, 0.799] |
| top-1 code / prose | 96.40 / 92.30 | 94.37 / 88.78 | 90.36 / 79.86 |

The integer grid with a rounded offset holds: at most +0.7% weighted error and at most +3% KL (prose at 3 bits, the only interval that excludes 1). That is the KL scatter between candidates whose weight errors differ by 0.2%. Rounding the offset changes nothing measurable. The grid keeps 0.71–0.79 of oQe's KL at every width.

**G2** (one scale per matrix) was not run; one scale per row stays.

**G3, a table per layer against one per checkpoint** (weighted error, ratio to the checkpoint's table):

| | 4-bit | 3-bit | 2-bit |
|---|---|---|---|
| a table fitted on the matrix it encodes (upper bound) | 0.9942 (0.991–0.996) | 0.9989 (0.987–1.000) | 0.9993 (0.992–1.000) |
| a table per layer and projection, fitted on its 4 sampled experts | 0.9947 (0.992–0.997) | 0.9993 (0.993–1.000) | 0.9996 (0.997–1.000) |

At most 0.6%, under the 5% threshold set for a KL run: no KL run, and nothing reopens the per-checkpoint table for Flash-Next's experts.

**Dense k/v check** (weight space; Flash-Next's attention k and v of layers 3, 23, 47, all 512 rows; ratio to oQe g64 at the same bits):

| | 4-bit | 3-bit | 2-bit |
|---|---|---|---|
| the expert-fitted table | 0.430 (0.386–0.465) | 0.487 (0.440–0.517) | 0.718 (0.644–0.848) |
| a k/v table fitted on all six | 0.350 (0.275–0.440) | 0.409 (0.316–0.512) | 0.565 (0.483–0.642) |
| a k/v table fitted on the other two layers (held out) | 0.357 (0.290–0.444) | 0.417 (0.329–0.524) | 0.573 (0.500–0.650) |
| the same, integer grid 0–127 minus a rounded offset | 0.361 (0.293–0.452) | 0.417 (0.328–0.527) | 0.572 (0.496–0.652) |

On dense k/v the format beats oQe at every width even with the expert table (0.43–0.72), and a table fitted on the class gains 17% / 14% / 20% more (held out); the integer grid is free there too. So the table belongs to the checkpoint and class being coded (the format's record names a checkpoint's tables), never a shipped constant.

**Signed integer levels, −128..127** (the float table scaled into int8 with zero kept, no offset, rounded: 4-bit `−110, −84, −66, −50, −37, −25, −14, −3, 9, 21, 35, 49, 65, 82, 101, 127`; 3-bit `−91, −53, −27, −4, 20, 47, 82, 127`; 2-bit `−85, −16, 43, 127`). These are the released format's default tables.

| | 4-bit | 3-bit | 2-bit |
|---|---|---|---|
| weighted error, int8 / float table | 1.0012 (1.000–1.003) | 1.0011 (1.000–1.006) | 1.0002 (1.000–1.002) |
| weighted error, 0–127 grid (minus offset) / float | 1.0073 | 1.0018 | 1.0003 |
| KL of the int8 table (code / prose) | 0.01460 / 0.02718 | not run | not run |
| KL, int8 / float table | 1.000 [0.959, 1.047] / 0.985 [0.961, 1.008] | | |
| KL, int8 / 0–127 grid (first study's run, unrounded offset) | 0.994 [0.948, 1.039] / 0.964 [0.933, 0.994] | | |
| KL, int8 / oQe g64 | 0.707 [0.675, 0.741] / 0.740 [0.715, 0.764] | | |
| top-1 code / prose | 96.51 / 92.54 | | |

At 4 bits the int8 table is no worse than the float table in KL and 3.6% better in prose than the 0–127 grid (the interval excludes 1); its weighted error is within 0.1% of the float table at every width (the 0–127 grid's +0.7% at 4 bits goes away). The 3-bit KL was not measured.

**16-bit row scales** (the row scale times 2^15, the scale byte's factor folded in, rounded to bf16 or f16 and back; the encoder fits the group scales against the rounded value; ratio to float32 row scales):

| | 4-bit | 3-bit | 2-bit |
|---|---|---|---|
| bf16 row scale, 0–127 grid | 1.0000 (1.000–1.000) | 1.0000 | 1.0000 |
| f16 row scale, 0–127 grid | 1.0000 | 1.0000 | 1.0000 |
| int8 table, f32 / bf16 / f16 row scale (ratio to the 0–127 grid with f32) | 0.9939 / 0.9939 / 0.9939 | 0.9993 / 0.9993 / 0.9993 | 0.9999 / 0.9999 / 0.9999 |

bf16 moves the weighted error by at most 0.015% on any matrix (no matrix identical, largest relative difference 1.5e-4): under the 0.5% threshold set for a KL run, so no KL run. bf16 row scales save 0.0125 bit per weight (189 MB on Flash-Next). Speed was not measured here.

The released format (layout revision 1) takes both: the default tables are the signed bytes above, and the row scales are bfloat16.

## 8. Decision table

Flash-Next routed experts; checkpoint = the whole Flash-Next build with these experts (§2); error = weighted error / oQe g64 at the same bits (§3); KL / oQe g64, code / prose (§4).

| layout | bits | bits/weight | checkpoint GB | error vs oQe | KL vs oQe |
|---|---|---|---|---|---|
| oQe, group 64 (today) | 4 / 3 / 2 | 4.500 / 3.500 / 2.500 | 107.44 / 92.57 / 77.47 | 1 | 1 |
| oQe, group 128 | 4 / 3 / 2 | 4.250 / 3.250 / 2.250 | 103.66 / 88.80 / 73.70 | 1.290 / 1.212 / 1.122 | 1.118 / 1.127; 1.172 / 1.150; 1.137 / 1.094 |
| **oQeL group 16, integer table (0–127 grid)** | 4 / 3 / 2 | 4.525 / 3.525 / 2.525 | 107.82 / 92.95 / 77.85 | 0.564 / 0.635 / 0.746 | 0.712 / 0.768; 0.760 / 0.752; 0.790 / 0.782 |
| oQeL group 16, int8 table | 4 / 3 / 2 | as above | as above | 0.561 / 0.635 / 0.746 | 0.707 / 0.740; not run; not run |
| oQeL group 32, one byte | 4 / 3 / 2 | 4.275 / 3.275 / 2.275 | 104.04 / 89.17 / 74.07 | 0.776 / 0.843 / 0.921 | not run |
| oQeL group 64, one byte | 4 / 3 / 2 | 4.150 / 3.150 / 2.150 | 102.15 / 87.29 / 72.19 | 0.969 / 1.013 / 1.050 | not run |
| **oQeL group 128, one byte** | 4 / 3 / 2 | 4.0875 / 3.0875 / 2.0875 | 101.21 / 86.34 / 71.24 | 1.136 / 1.151 / 1.137 | 0.997 / 1.058; 1.090 / 1.105; 1.177 / 1.164 |
| group 128, equal side bits (super-block, 6-bit sub-scales) | 4 / 3 / 2 | 4.525 / 3.525 / 2.525 | 107.82 / 92.95 / 77.85 | 0.568 / 0.636 / 0.747 | not run |
| oQ affine 128 + fitted table | 4 / 3 / 2 | 4.250 / 3.250 / 2.250 | 103.66 / 88.80 / 73.70 | 1.042 / 1.068 / 1.103 | not run |
| 2-D 128 x 128 blocks (codes) | | b + 0.002 / b + 0.026 | | not scored (§5) | |
| block FP8 128 x 128 (8-bit layers only) | 8 | 8.002 | | 12x (plain) / 19–21x (weighted) oQe's 8-bit affine; about oQe's 6-bit | |

The bits per weight and sizes of the oQeL rows are with float32 row scales; bfloat16 row scales (§7) take 0.0125 bit per weight off.

At equal checkpoint size (§4): group 128 at 4 bits (101.2 GB) has 0.94 / 0.98 of the KL of group 16 interpolated to that size, at 3 bits (86.3 GB) 0.89 / 0.92; oQe is 1.2–1.4x above group 16's curve. Group 128 at 4 bits against group 16 at 3 bits: not close in size (101.2 against 93.0 GB); group 16 at 3 bits has 1.79 / 1.64x group 128-at-4's KL.

Recommendation: keep group 16 as the format (it is the accuracy); if a smaller checkpoint is wanted at a fixed nominal width, group 128 with one byte is a legitimate second point on the same curve (6% smaller, oQe's accuracy), better than oQe's own group 128 at 3 and 4 bits; adopt the int8 table if its 3-bit KL confirms the 4-bit result, and bf16 row scales (free in error); keep 8-bit layers on oQe's affine rather than block FP8. The released format keeps group 16 and took the int8 table and bf16 row scales; the int8 table's 3-bit KL is still not measured.

## 9. Not measured

- 2-D blocks for the 2–4-bit codes (§5): fitted, not scored.
- The int8 table's KL at 3 bits; the equal-size super-block layout's KL at 4 bits.
- KL of groups 32 and 64, of oQ affine 128 with a table, and of any 2-D form; KL of block FP8 (weight space only).
- Speed of anything; MTP acceptance; the M5 Max.
- MiMo V2.5 itself (config only; no weights downloaded).
- Mixed-width group-16 checkpoints at the sizes of §4's equal-size comparison (interpolated, not built).

## 10. Files

The study's scripts, intermediate outputs and logs are not published.
