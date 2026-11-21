# omlx-oqel

oQeL quant formats for [oMLX](https://github.com/jundot/omlx), as a plugin: **oQ2eL**, **oQ3eL** and **oQ4eL**.

An oQeL checkpoint is an oQe checkpoint whose 2-, 3- and 4-bit matrices are kept on a Lloyd codebook instead of MLX's affine grid:

- **oQ** is oMLX's quantizer, which gives each layer its bits within a budget.
- **e** is oQe, its enhanced mode: each weight's error counts by how much its input matters, measured on calibration text.
- **L** is the Lloyd codebook this package adds.

Once the package is installed, oMLX quantizes to these formats and runs them. Nothing in oMLX is changed: it finds the format through the `omlx.quant_formats` entry point.

> [!WARNING]
> **Experimental.** This package is a proof of concept of a quant-format plugin interface for oMLX. That interface is not upstream oMLX: it lives on the branch `quant-plugins-poc` of a fork, [yohann-bearzi/omlx](https://github.com/yohann-bearzi/omlx/tree/quant-plugins-poc), and stock oMLX neither uses this package nor loads its checkpoints. The formats, the plugin interface, this package's APIs and the checkpoints may change without notice, and a checkpoint written today may not load tomorrow. Do not rely on it for anything you cannot redo.

The first real model in the format is Qwen3.8 Flash-Next oQ4eL, at [bearzi/Qwen3.8-Flash-Next-oQ4eL](https://huggingface.co/bearzi/Qwen3.8-Flash-Next-oQ4eL).

## The format

A matrix is kept as three tensors:

| Tensor | Type | Shape, for an N by K matrix | What it holds |
|---|---|---|---|
| `codes` | uint32 | (N, K × bits / 32) | each row's codes, a little-endian bitstream |
| `group_scales` | uint8 | (N, K / 16) | a scale byte per group of 16 weights: an orientation bit and an E2M5 magnitude |
| `row_scales` | bfloat16 | (N,) | a scale per row |

```
w = levels[code] × (scale(group's byte) × row_scale)
```

A weight is computed in float32, the product of the two scales first.

A table of levels is fitted to the matrices it codes by weighted Lloyd, then held as signed bytes: integers from -128 to 127, one per code, increasing, scaled so that the largest in magnitude is 127, zero kept, and rounded (the scales take the unit). The default tables are fitted to Qwen3.8 Flash-Next's routed experts: -85, -16, 43, 127 at 2 bits; -91, -53, -27, -4, 20, 47, 82, 127 at 3; -110, -84, -66, -50, -37, -25, -14, -3, 9, 21, 35, 49, 65, 82, 101, 127 at 4. A group's scale byte holds an orientation bit, which picks the mirrored table for a group whose largest weight is negative, and a magnitude in E2M5: 2 bits of exponent e and 5 of mantissa m, m / 16 when e is 0 and (1 + m / 32) × 2^e otherwise, from 1/16 to 15.75, times 2^-15. The byte is a float16's sign and its bits 5 to 11, so a kernel reads it as a float16 and multiplies by nothing more: the 2^15 is in the row's scale.

That is bits + 0.5 + 16 / K bits per weight: half a bit for a group's scale, and 16 bits per row. MLX's affine quantization costs bits + 0.5 in groups of 64 and bits + 0.25 in groups of 128. So a matrix that oQe keeps in groups of 64 is 16 bits per row larger in oQeL (0.00625 bit per weight at K = 2560, 0.025 at K = 640), and one that it keeps in groups of 128 a quarter of a bit per weight larger again. An oQ*N*eL checkpoint is a little larger than the oQ*N*e one.

The encoder fits each group of 16 weights by itself. It tries the zero scale, then every scale the byte holds from 0.65 to 2.6 times the group's largest weight over the table's largest level in magnitude (0.45 to 2.5 at 3 bits, 0.3 to 2.2 at 2), in both orientations. It gives every weight its nearest level and keeps the candidate with the least squared error, weighed by oQe's importance of each input. A row's scale puts the row's largest weight on the top level at two thirds of the byte's largest scale, so a group can also take a scale above it; it is rounded to bfloat16 before the groups are fitted under it.

How this codec was chosen, with its measurements against oQe on Qwen3.8 Flash-Next's routed experts: [docs/codec-study.md](docs/codec-study.md), and for groups of 128, the signed-byte tables and the bfloat16 row scales, [docs/codec-study-128.md](docs/codec-study-128.md).

## Setup

You need an Apple Silicon Mac with Python 3.11 to 3.13 (the versions oMLX takes), git, a network connection, and an oMLX with quant-format plugins. That is the branch `quant-plugins-poc` of the fork https://github.com/yohann-bearzi/omlx, at revision 1 of its format contract (`docs/quant-formats.md` in that branch). Install both into an environment of their own:

```sh
python3.13 -m venv oqel-env
. oqel-env/bin/activate
git clone --branch quant-plugins-poc https://github.com/yohann-bearzi/omlx.git
python -m pip install -e ./omlx
```

oMLX takes mlx-lm, mlx-vlm, mlx-embeddings and mlx-audio from GitHub at pinned commits, so pip runs git to fetch them. This install does not build oMLX's native kernels: oMLX then takes its generic paths where they would serve, and this package does not use them (`docs/custom-kernels.md` in oMLX says how to build them).

Then install this package into the same environment, from a clone of this repository:

```sh
python -m pip install .
```

oMLX logs the plugin at INFO when it first uses its formats:

```
quant format plugin oqel (omlx-oqel 0.1.0) registered oqel
```

The command below logs at INFO. From Python, the line shows after `logging.basicConfig(level=logging.INFO)`.

## Quantize

```sh
omlx-oqel /path/to/source-model /path/to/model-oQ4eL --bits 4
```

`--bits` is 2, 3 or 4 (oQ2eL, oQ3eL, oQ4eL). The source is the full-precision checkpoint, as for oQ. The output folder must not exist. Other options: `--samples` and `--seq-length` (oQe's calibration), `--imatrix-cache`, `--preserve-mtp`, `--text-only`. `omlx-oqel --help` lists them.

oQe first measures how much each input matters on calibration text. It keeps that in `.oqe_imatrix/` beside the output folder, as `<source>-oQe-s<samples>-l<length>.npz` (`<source>` the source folder's name) with a `.json` of what it was measured on, and a later run on the same source with the same calibration reuses it: the three levels of a model calibrate once. `--imatrix-cache` names another file. oQ also caches the source model’s verification reference as `<source>.verify.reference.npz` with its signature in `<source>.verify.reference.json`.

`--fit` fits the table of `--bits` to the source before quantizing, as the default tables were fitted to Flash-Next: weighted Lloyd, from the default table, over the matrices oQ offers the format at `--bits` in three layers of the model's stack (of a stack of experts, four by usage), 256 rows of each, the source's floats weighed by oQe's importance (`oq.iter_format_offers`). It runs oQe's calibration first (`calibrate_oq_streaming`, into the file above), fits, then hands oQ the format configured with the fitted table; the quantization reuses the calibration, and the checkpoint's record keeps the table.

The command is oQe at that level with the format:

```python
from omlx.oq import quantize_oq_streaming
from omlx_oqel import FORMAT

quantize_oq_streaming(
    source, output, 4, enhanced=True, quant_format=FORMAT, preserve_ngram_table=True
)
```

What is written in the format is a matrix, or a stack of matrices:

- that oQe has an importance for (the linears and the experts its calibration ran through) and that oQ quantizes affine,
- that oQ gives 2, 3 or 4 bits,
- whose K is a multiple of oQ's group size for it (64 or 128) and of 32, and whose N is a multiple of 8,
- whose matrices are no larger than what oQ quantizes in one piece.

Everything else is written as oQe writes it: MLX's affine tensors at the bits oQ chose (5 bits and more, embeddings, tables). A tensor that the source ships quantized (MXFP4, MXFP8) is passed through as it is when oQ would give it no fewer bits. The checkpoint records what reads it, with the layout's record (its revision, groups, scale byte and level tables):

```json
"omlx_quant_formats": {"oqel": {"plugin": "omlx-oqel 0.1.0", "contract": 1, "record": {"revision": 1, ...}}}
```

and each layer in the format has its entry in the quantization config:

```json
"model.layers.0.mlp.switch_mlp.down_proj": {"bits": 4, "group_size": 64, "mode": "oqel"}
```

`group_size` is oQ's. The format's own groups are 16.

## Load and run

Put the folder where oMLX looks for models. The checkpoint’s model family must be verified for quant formats in oMLX. With the plugin installed, oMLX loads the layers of mode `oqel` as its format layers and runs their rows through this package's Metal. Without it, the load fails:

```
no quant format is registered for mode 'oqel': install the plugin the checkpoint was written with
```

Apply oMLX’s pre-load patches before loading the checkpoint. Calling `load_model` through its module picks up the loader those patches install for the model family.

```python
from pathlib import Path

import mlx_lm.utils
from omlx.utils.model_loading import maybe_apply_pre_load_patches

path = Path("/path/to/model-oQ4eL")
maybe_apply_pre_load_patches(str(path))
model, config = mlx_lm.utils.load_model(path, strict=True)
```

For input rows that oMLX processes together, the dot face decodes each block of
weights once. Applying it to each input gives the same bits as processing that
input alone. Each GPU lane reads 16 inputs when K is divisible by 512 and eight
otherwise.

## Results

Qwen3.8 Flash-Next oQ4eL ([bearzi/Qwen3.8-Flash-Next-oQ4eL](https://huggingface.co/bearzi/Qwen3.8-Flash-Next-oQ4eL)): only the routed experts are in oQeL; everything else is the same oQ4e build. Against the oQ4e written by the same fork from the same source, calibration and bit plan:

| | oQ4eL | oQ4e |
|---|---|---|
| KL to BF16, code / prose (16,384 tokens each, full vocabulary) | 0.01580 / 0.02866 | 0.02131 / 0.03737 |
| Top-1 agreement with BF16, code / prose | 96.06% / 92.28% | 95.43% / 91.41% |
| Decode tok/s, 1 stream, MTP off, M3 Ultra / M5 Max | 75.69 / 71.24 | 76.26 / 72.66 |
| Decode tok/s, 1 stream, MTP adaptive, M3 Ultra / M5 Max | 94.27 / 91.09 | 99.39 / 90.73 |
| Prefill tok/s at 8k, M3 Ultra / M5 Max | 1,387 / 2,688 | 1,392 / 2,713 |

With MTP off, decode is within 1-2.3% of oQ4e on both Macs; with adaptive MTP it is at parity on the M5 Max. The M3 Ultra's 1-stream adaptive row is 5% behind only because, on that benchmark's single prompt, oQ4eL's drafts are accepted less often (63 verify cycles against 60 for the same 128 tokens); per verify cycle the two are at parity, and over 32 prompts acceptance is equal. The model card has the full table, the methods and the current limits.

## Limits

- **An N-gram table is not oQeL, and today oMLX writes it in BF16.** oQ has no importance for a table of embeddings, so it never offers one to the format, and the command passes `preserve_ngram_table=True`, so oQ does not requantize the N-gram (PLE) table of Qwen3.8 Flash-Next either. But oMLX reads that table's FP8 shards as BF16 (`omlx/patches/mlx_vlm_qwen4_exp_compat/virtual_ple.py`) and writes what it read: the lab's values, in twice the bytes of its FP8.
- **Not every model.** oQ refuses a quant format for DeepSeek V4.1 and Muse Spark, which it writes through writers of their own. oMLX loads a format's layers only where a model's linears are `nn.Linear` or the `SwitchLinear` of mlx-lm and mlx-vlm.
- **Decode steps only, for now.** A linear's call of 1 to 16 rows, and a switch layer's pairs, run through the format's kernel. A longer call of a linear (a prompt's prefill) decodes the matrix and runs MLX's matmul: correct, and slow.
- **One real model so far.** The first real model is Qwen3.8 Flash-Next oQ4eL, at [bearzi/Qwen3.8-Flash-Next-oQ4eL](https://huggingface.co/bearzi/Qwen3.8-Flash-Next-oQ4eL); what was measured on it is under Results, and no other real checkpoint written by this package is measured. The codec is the one the codec study chose ([docs/codec-study.md](docs/codec-study.md), section 9), measured there on Qwen3.8 Flash-Next's routed experts substituted into the BF16 model; this package reproduces its search to 1e-4 on fixed data. This package's tests run on synthetic tensors and a tiny synthetic checkpoint.
- **Checkpoints depend on the plugin.** A machine that loads one needs this package, at a version that reads it.

First speed numbers, not tuned: on an M3 Ultra, one row through an oQeL layer takes 0.96 to 1.06 of the time of MLX's affine layer of the same shape and bits, each launch timed alone (`python bench/one_row.py --burst 1`).

## Development

The tests need the package installed, because they check that oMLX finds it by its entry point: nothing in them registers the format.

```sh
python -m pip install -e ".[test]"
python -m pytest
python bench/one_row.py
```

They need Metal, so they run on an Apple Silicon Mac.

| File | What it holds |
|---|---|
| `src/omlx_oqel/codebook.py` | the levels, the scale bytes, the reference decode |
| `src/omlx_oqel/encoder.py` | the Metal kernel that fits a matrix |
| `src/omlx_oqel/face.py` | the Metal dot face and its lane geometry |
| `src/omlx_oqel/format.py` | the `QuantFormat` that oMLX registers |
| `src/omlx_oqel/fit.py` | a level table's fit by weighted Lloyd |
| `src/omlx_oqel/sample.py` | the matrices a fit takes, and oQe's importance |
| `src/omlx_oqel/cli.py` | the `omlx-oqel` command |

## License

Apache-2.0. See `LICENSE`.
