# SPDX-License-Identifier: Apache-2.0
"""Check sorted switch prefill on the actual oQeL Tile."""
import mlx.core as mx
import pytest
from omlx.formats import kernels
from omlx.formats.linear import FormatSwitchLinear
from support import bits as words
from support import tensors, weights

from omlx_oqel import FORMAT


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_sorted_prefill_runs_tile_with_composed_bits(bits, dtype, monkeypatch):
    n, k = 96, 640
    kept = tensors(73, n, k, bits, stack=(3,))
    # Bound the largest dot below fp16 overflow while preserving the scale ratios.
    kept["row_scales"] = kept["row_scales"] * (2.0 ** -16)
    layer = FormatSwitchLinear("oqel", bits, 64, k, kept)
    indices = mx.array([0] * 13 + [2] * 24, mx.uint32)
    x = weights(81, indices.size, 1, k).astype(dtype)
    decoded = FORMAT.decode(kept, bits, 64).astype(dtype)
    expected = mx.gather_mm(
        x, decoded.swapaxes(-1, -2), rhs_indices=indices, sorted_indices=True
    )

    assert mx.all(mx.isfinite(expected))
    monkeypatch.setattr(kernels, "_PROOFS", {})
    actual = layer(x, indices, sorted_indices=True)
    mx.eval(actual, expected)
    assert any(
        key[0] in {"format_switch_tile_steel", "format_switch_tile_nax"}
        and proof.ran and not proof.failed
        for key, proof in kernels._PROOFS.items()
    ), "sorted prefill did not run the Tile"
    assert actual.dtype == expected.dtype == dtype
    assert mx.array_equal(words(actual), words(expected))
