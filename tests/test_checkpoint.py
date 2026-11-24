# SPDX-License-Identifier: Apache-2.0
"""End to end, on a tiny synthetic checkpoint: oQ writes it in the format,
oMLX's loader builds format layers from it, and the model computes what the
decoded weights compute."""

import json
import math
from importlib.metadata import version

import mlx.core as mx
import mlx.nn as nn
import mlx_lm.utils
import numpy as np
import pytest
from mlx_lm.models.switch_layers import SwitchLinear
from omlx.formats import testing
from omlx.formats.linear import FormatLinear, FormatSwitchLinear
from omlx.oq import quantize_oq_streaming
from omlx.utils.model_loading import maybe_apply_pre_load_patches
from support import (
    LINEAR_DOT_PROOFS,
    LINEAR_TILE_PROOFS,
    SWITCH_DOT_PROOFS,
    assert_c2,
    assert_no_proof_ran,
    assert_proof_ran,
    decoded,
    face_rows,
    weighted_error,
)
from support import bits as float_bits

from omlx_oqel import FORMAT

LAYERS = "language_model.model.layers"
# The matrices that oQ gives the level's bits, whatever the level: a linear
# and the stacks of experts, of K 512 (whole blocks of lanes of 16) and 320
# (a block of lanes of 8, then a partial one).
EXPERTS = [
    f"{LAYERS}.{layer}.mlp.switch_mlp.{name}"
    for layer in (0, 1)
    for name in ("gate_proj", "up_proj", "down_proj")
]
LINEAR = f"{LAYERS}.0.linear_attn.in_proj_qkv"
# A ceiling on the error of the weights kept, every input counting the same.
# The layers written are at 0.084-0.089 (2 bits), 0.020-0.021 and
# 0.0045-0.0048.
KEPT = {2: 0.1, 3: 0.025, 4: 0.006}


@pytest.fixture(scope="module", params=[2, 3, 4], ids=["oQ2eL", "oQ3eL", "oQ4eL"])
def checkpoint(request, source, tmp_path_factory):
    """The source through oQe at a level, in the format: the level, the
    folder, its config and its tensors."""
    level = request.param
    output = tmp_path_factory.mktemp("quantized") / f"tiny-oQ{level}eL"
    quantize_oq_streaming(
        str(source),
        str(output),
        level,
        enhanced=True,
        quant_format="oqel",
        imatrix_num_samples=4,
        imatrix_seq_length=16,
        sensitivity_map_override={0: 0.1, 1: 0.2},
    )
    tensors = {}
    for shard in sorted(output.glob("*.safetensors")):
        tensors.update(mx.load(str(shard)))
    config = json.loads((output / "config.json").read_text())
    return level, output, config, tensors


def _entries(config):
    return {
        name: entry
        for name, entry in config["quantization"].items()
        if isinstance(entry, dict) and entry["mode"] == "oqel"
    }


def test_the_checkpoint_records_the_plugin_that_reads_it(checkpoint):
    _, _, config, _ = checkpoint
    assert config["omlx_quant_formats"] == {
        "oqel": {
            "plugin": f"omlx-oqel {version('omlx-oqel')}",
            "contract": 1,
            "record": FORMAT.record(),
        }
    }
    # The top-level mode stays MLX's, for the layers the format left.
    assert config["quantization"]["mode"] == "affine"


def test_oq_writes_the_matrices_oqe_weighs_in_the_format(checkpoint, source):
    level, _, config, tensors = checkpoint
    entries = _entries(config)
    # The experts and the linear at the level's bits, in oQ's groups of 64.
    for name in (*EXPERTS, LINEAR):
        assert entries[name] == {"bits": level, "group_size": 64, "mode": "oqel"}
    # What oQ gives more than 4 bits stays affine.
    assert {entry["bits"] for entry in entries.values()} <= {2, 3, 4}
    affine = [
        entry
        for entry in config["quantization"].values()
        if isinstance(entry, dict) and entry["mode"] == "affine"
    ]
    assert affine and all(entry["bits"] > 4 for entry in affine)
    weights = mx.load(str(source / "model.safetensors"))
    for name, entry in entries.items():
        w = weights[f"{name.removeprefix('language_model.')}.weight"]
        *stack, n, k = w.shape
        kept = {
            tensor: tensors[f"{name}.{tensor}"]
            for tensor in (FORMAT.codes_name, *FORMAT.tensors)
        }
        # The format's tensors, as the layout states them, and no affine one.
        assert {t: (a.shape, a.dtype) for t, a in kept.items()} == {
            t: ((*stack, *shape), dtype)
            for t, (shape, dtype) in FORMAT.layout(k, n, entry["bits"], 64).items()
        }
        assert f"{name}.biases" not in tensors
        # They keep the source's weights.
        back = FORMAT.decode(kept, entry["bits"], entry["group_size"])
        ones = mx.ones((k,))
        assert weighted_error(w, back, ones) < KEPT[entry["bits"]]


def _load(output):
    maybe_apply_pre_load_patches(str(output))
    # Through its module: oMLX wraps it when its patches apply.
    model, _ = mlx_lm.utils.load_model(output, strict=True)
    layers = {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, FormatLinear | FormatSwitchLinear)
    }
    return model, layers


def _dense(layer):
    """MLX's dense layer over a format layer's decoded weights."""
    k, n = layer.input_dims, layer.output_dims
    if isinstance(layer, FormatSwitchLinear):
        dense = SwitchLinear(k, n, layer.num_experts, bias=False)
    else:
        dense = nn.Linear(k, n, bias=False)
    dense.weight = decoded(layer)
    return dense


def _replace(model, path, module):
    *parents, leaf = path.split(".")
    node = model
    for key in parents:
        node = node[int(key)] if key.isdigit() else node[key]
    node[leaf] = module


def test_omlx_loads_the_checkpoint_as_format_layers(checkpoint):
    level, output, config, tensors = checkpoint
    entries = _entries(config)
    _, layers = _load(output)
    assert sorted(layers) == sorted(entries)
    for name, layer in layers.items():
        kind = FormatSwitchLinear if name in EXPERTS else FormatLinear
        assert type(layer) is kind and layer.mode == "oqel"
        assert (layer.bits, layer.group_size) == (entries[name]["bits"], 64)
        for tensor in (FORMAT.codes_name, *FORMAT.tensors):
            assert mx.array_equal(layer[tensor], tensors[f"{name}.{tensor}"])
        assert FORMAT.dot(layer, layer.input_dims, layer.output_dims) is not None


def test_the_loaded_layers_run_their_rows_through_the_faces(checkpoint, kernel_proofs):
    _, output, _, _ = checkpoint
    _, layers = _load(output)
    rng = np.random.RandomState(0)
    for layer in layers.values():
        k, n = layer.input_dims, layer.output_dims
        x = mx.array(rng.standard_normal(k).astype(np.float32)).astype(mx.bfloat16)
        if isinstance(layer, FormatSwitchLinear):
            last = layer.num_experts - 1
            y = layer(x[None, None], mx.array([last], dtype=mx.uint32))[0, 0]
            want = face_rows(layer, x, rows=layer.num_experts * n)[last * n :]
        else:
            y, want = layer(x[None])[0], face_rows(layer, x)
        assert mx.array_equal(float_bits(y), float_bits(want))
    assert_proof_ran(
        kernel_proofs,
        LINEAR_DOT_PROOFS,
        face_prefix="oqel_",
        label="loaded FormatLinear single-row",
        executed=True,
    )
    assert_proof_ran(
        kernel_proofs,
        SWITCH_DOT_PROOFS,
        face_prefix="oqel_",
        label="loaded FormatSwitchLinear single-row",
        executed=True,
    )


def _calls(monkeypatch):
    """Every format layer's calls from now on: the layer, its arguments and
    what it gave."""
    calls = []
    for kind in (FormatLinear, FormatSwitchLinear):

        def call(self, x, *args, _call=kind.__call__, **kwargs):
            y = _call(self, x, *args, **kwargs)
            calls.append((self, x, args, kwargs, y))
            return y

        monkeypatch.setattr(kind, "__call__", call)
    return calls


def test_a_forward_pass_is_the_decoded_weights(checkpoint, monkeypatch, kernel_proofs):
    _, output, _, _ = checkpoint
    model, layers = _load(output)
    tokens = mx.array([[1, 5, 9, 2, 30, 7]])
    # As loaded, in the checkpoint's bfloat16: single-row FormatLinear calls
    # and FormatSwitchLinear decode calls stay bitwise equal to their float32
    # call rounded once, while multi-row FormatLinear calls (here 6 rows) take
    # oMLX's scheduled tile/wide kernels (reordered FP32 accumulation) and are
    # held to numerics contract C2 (rel_l2 <= 1.05x the float32-Dot baseline
    # + 1e-6 against the decoded float32 matmul). No bound holds between this
    # forward and a float32 one for every set of weights: the router's top 2
    # jumps where two of its gates tie (gaps of 0.0003 occur on these tokens),
    # and a token's error in bfloat16 depends on the weights, in a model of
    # dense layers as much as in this one.
    calls = _calls(monkeypatch)
    with testing.layer_calls() as routed_calls:
        served = model(tokens)
        mx.eval(served)
    assert served.shape == (1, 6, 64) and mx.isfinite(served).all()
    assert {type(layer) for layer, *_ in calls} == {FormatLinear, FormatSwitchLinear}
    monkeypatch.undo()
    # Assert proof outcomes BEFORE the float32 and 1-row calls below so a
    # failed or silently declined multi-row tile route cannot hide behind Dot.
    # Load-time warm-up may populate Proof.ran for 1-row Dot ahead of serving;
    # requiring executed graphs + zero FormatLinear Dot/decode layer_calls
    # verifies every 6-row FormatLinear call ran through its compiled Tile.
    assert_proof_ran(
        kernel_proofs,
        LINEAR_TILE_PROOFS,
        face_prefix="oqel_",
        label="checkpoint multi-row bfloat16 FormatLinear",
        executed=True,
    )
    assert_no_proof_ran(
        kernel_proofs,
        LINEAR_DOT_PROOFS,
        face_prefix="oqel_",
        label="checkpoint multi-row bfloat16 Dot fallback",
        executed_only=True,
    )
    linear_fallbacks = [
        call for call in routed_calls if isinstance(call.layer, FormatLinear)
    ]
    assert (
        not linear_fallbacks
    ), f"multi-row bfloat16 FormatLinear fell back to Dot/decode: {linear_fallbacks}"
    assert_proof_ran(
        kernel_proofs,
        SWITCH_DOT_PROOFS,
        face_prefix="oqel_",
        label="checkpoint FormatSwitchLinear",
        executed=True,
    )
    saw_multi_row_linear = False
    for layer, x, args, kwargs, y in calls:
        assert x.dtype == y.dtype == mx.bfloat16
        rows = layer(x.astype(mx.float32), *args, **kwargs)
        assert rows.dtype == mx.float32
        if isinstance(layer, FormatLinear) and x.size // layer.input_dims > 1:
            saw_multi_row_linear = True
            assert "bias" not in layer
            fp32_ref = x.astype(mx.float32) @ decoded(layer).T
            assert_c2(y, rows.astype(mx.bfloat16), fp32_ref)
            # Single-row on the same layer stays bitwise with the Dot face.
            x0 = x.reshape(-1, layer.input_dims)[:1].reshape(
                (1,) * (x.ndim - 1) + (layer.input_dims,)
            )
            y0 = layer(x0)
            r0 = layer(x0.astype(mx.float32))
            assert mx.array_equal(float_bits(y0), float_bits(r0.astype(mx.bfloat16)))
        else:
            assert mx.array_equal(float_bits(y), float_bits(rows.astype(mx.bfloat16)))
    assert saw_multi_row_linear
    # The same model over MLX's dense layers of the decoded weights, both in
    # float32: what separates them is the rounding of the rows' sums.
    reference, _ = _load(output)
    for name, layer in layers.items():
        _replace(reference, name, _dense(layer))
    model.set_dtype(mx.float32)
    reference.set_dtype(mx.float32)
    logits, want = model(tokens), reference(tokens)
    assert mx.isfinite(want).all() and mx.abs(want).max() > 1e-3
    # The furthest logit met is at 1.3e-6 of the largest (M3 Ultra).
    assert mx.abs(logits - want).max() <= 1e-5 * mx.abs(want).max()
    assert_proof_ran(
        kernel_proofs,
        LINEAR_DOT_PROOFS,
        face_prefix="oqel_",
        label="checkpoint 1-row and float32 FormatLinear",
        executed=True,
    )
    assert_proof_ran(
        kernel_proofs,
        LINEAR_TILE_PROOFS,
        face_prefix="oqel_",
        label="checkpoint multi-row bfloat16 FormatLinear",
        executed=True,
    )
    assert_proof_ran(
        kernel_proofs,
        SWITCH_DOT_PROOFS,
        face_prefix="oqel_",
        label="checkpoint FormatSwitchLinear",
        executed=True,
    )


def test_oqel_checkpoint_uses_its_declared_codes_and_scales(checkpoint):
    _, _, config, tensors = checkpoint
    entries = _entries(config)
    assert entries
    expected = {"codes", "group_scales", "row_scales"}
    for name in entries:
        prefix = name + "."
        stored = {
            key[len(prefix) :]: value
            for key, value in tensors.items()
            if key.startswith(prefix)
        }
        assert set(stored) == expected, name
        assert stored["codes"].dtype == mx.uint32
        assert stored["group_scales"].dtype == mx.uint8
        assert stored["row_scales"].dtype == mx.bfloat16
    reader = FORMAT.accept(config["omlx_quant_formats"]["oqel"]["record"])
    assert reader.codes_name == "codes"
    assert reader.tensors == ("group_scales", "row_scales")


def test_oq_refines_oqel_layers_and_verifies(checkpoint):
    """A finished oQeL build refines its format layers and verifies the
    written checkpoint (the writer-side refinement, not the faces)."""
    from omlx.oq_verify import verify_written_format_checkpoint

    _, output, config, _ = checkpoint
    refine = json.loads((output / "oq_imatrix_report.json").read_text())["refine"]
    assert refine["status"] == "done"
    layers = refine["format_layers"]
    assert layers["mode"] == "oqel"
    assert layers["refined"] == len(_entries(config))
    assert layers["kept"] == 0
    assert layers["skipped"] == 0
    assert math.isfinite(layers["hessian_error_reduction"])
    assert layers["hessian_error_reduction"] > 0
    verify_written_format_checkpoint(output, mode="oqel")


def test_a_custom_fit_layout_refines_and_verifies(source, tmp_path_factory):
    """A checkpoint written in a --fit layout refines and verifies too."""
    from omlx_oqel import OQeLFormat, codebook

    custom = OQeLFormat(codebook.Layout((codebook.Table((-60, -30, 0, 67)),)))
    output = tmp_path_factory.mktemp("custom") / "tiny-oQ2eL-fit"
    quantize_oq_streaming(
        str(source),
        str(output),
        2,
        enhanced=True,
        quant_format=custom,
        imatrix_num_samples=4,
        imatrix_seq_length=16,
        sensitivity_map_override={0: 0.1, 1: 0.2},
    )
    config = json.loads((output / "config.json").read_text())
    refine = json.loads((output / "oq_imatrix_report.json").read_text())["refine"]
    assert refine["format_layers"]["mode"] == "oqel"
    assert refine["format_layers"]["refined"] == len(_entries(config))
    model, layers = _load(output)
    assert model is not None
    assert any(type(layer).__name__ == "FormatLinear" for layer in layers.values())
