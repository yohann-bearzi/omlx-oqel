---
license: {{SOURCE_LICENSE_ID}}
base_model: {{SOURCE_REPO}}
library_name: mlx
tags:
- mlx
- omlx
- oqel
- quantized
- experimental
---

# {{MODEL_NAME}}

> [!WARNING]
> **Experimental.** This checkpoint needs a fork of oMLX that is not upstream yet ({{FORK_URL}}, branch `quant-plugins-poc`) and the omlx-oqel plugin ({{PLUGIN_URL}}). Stock oMLX and mlx-lm cannot load it. The oQeL layout (revision {{LAYOUT_REVISION}}) and the plugin's kernels may change; a later plugin may refuse this checkpoint, which would then be quantized again. Do not rely on it for anything you cannot redo.

## What it is

[{{SOURCE_REPO}}](https://huggingface.co/{{SOURCE_REPO}}) quantized to **oQ{{BITS}}eL** with omlx-oqel {{PLUGIN_VERSION}} on oMLX {{FORK_REVISION}}:

- oQ, oMLX's quantizer, gives each layer its bits at level {{BITS}}; oQe weighs each weight's error by how much its input matters, measured on calibration text.
- The matrices oQ gives 2, 3 or 4 bits are kept on a level table instead of MLX's affine grid: groups of 16 weights with a scale byte each, one bfloat16 scale per row, codes into the table. Everything else is oQe's own affine quantization.
- The {{BITS}}-bit table: {{LEVELS}} ({{TABLE_ORIGIN}}).
- Size: {{SIZE_GB}} GB, against {{OQE_SIZE_GB}} GB for oQ{{BITS}}e of the same model.

## Install

An Apple Silicon Mac with Python 3.11 to 3.13, git and a network connection:

```sh
python3.13 -m venv oqel-env
. oqel-env/bin/activate
git clone --branch quant-plugins-poc {{FORK_URL}} omlx
python -m pip install -e ./omlx
git clone {{PLUGIN_URL}} omlx-oqel
python -m pip install ./omlx-oqel
hf download {{HF_REPO}} --local-dir ./models/{{MODEL_NAME}}
```

## Run

As a server (OpenAI-compatible, port 8000):

```sh
omlx serve --model-dir ./models
```

From Python:

```python
from pathlib import Path

import mlx_lm.utils
from omlx.utils.model_loading import maybe_apply_pre_load_patches

path = Path("./models/{{MODEL_NAME}}")
maybe_apply_pre_load_patches(str(path))
model, config = mlx_lm.utils.load_model(path, strict=True)
```

Without the plugin the load stops with `no quant format is registered for mode 'oqel'`.

## Measured

| | oQ{{BITS}}eL | oQ{{BITS}}e |
|---|---|---|
| KL to BF16, code / prose | {{KL_CODE}} / {{KL_PROSE}} | {{OQE_KL_CODE}} / {{OQE_KL_PROSE}} |
| Perplexity | {{PPL}} | {{OQE_PPL}} |
| MTP acceptance | {{MTP_ACCEPT}} | {{OQE_MTP_ACCEPT}} |
| Decode tok/s, M3 Ultra / M5 Max | {{DECODE_M3U}} / {{DECODE_M5}} | {{OQE_DECODE_M3U}} / {{OQE_DECODE_M5}} |
| Prefill tok/s 2k / 8k, M3 Ultra | {{PREFILL_M3U}} | {{OQE_PREFILL_M3U}} |
| Prefill tok/s 2k / 8k, M5 Max | {{PREFILL_M5}} | {{OQE_PREFILL_M5}} |

Methods:

- KL: {{KL_METHOD}}
- Perplexity: {{PPL_METHOD}}
- MTP acceptance: {{MTP_METHOD}}
- Decode and prefill: {{SPEED_METHOD}}

## Current limits

{{CURRENT_LIMITS}}

Each speed loss above 2% against oQ{{BITS}}e at equal bytes is listed here with its measured cause and what would remove it.

## Not measured

{{NOT_MEASURED}}

## Reproduce

```sh
omlx-oqel {{SOURCE_DIR}} {{MODEL_NAME}} --bits {{BITS}}{{FIT_OPTION}}
```

## Licence

The weights are {{SOURCE_REPO}}'s, under its licence: {{SOURCE_LICENSE}}. omlx-oqel is Apache-2.0.
