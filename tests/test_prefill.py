# SPDX-License-Identifier: Apache-2.0
"""Check sorted switch prefill on the actual oQeL Tile."""

import mlx.core as mx
import pytest
from omlx.formats.linear import FormatSwitchLinear
from support import (
    SWITCH_DOT_PROOFS,
    SWITCH_TILE_PROOFS,
    assert_no_proof_ran,
    assert_proof_ran,
    tensors,
    weights,
)
from support import bits as words

from omlx_oqel import FORMAT


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_sorted_prefill_runs_tile_with_composed_bits(bits, dtype, kernel_proofs):
    n, k = 96, 640
    kept = tensors(73, n, k, bits, stack=(3,))
    # Bound the largest dot below fp16 overflow while preserving the scale ratios.
    kept["row_scales"] = kept["row_scales"] * (2.0**-16)
    layer = FormatSwitchLinear("oqel", bits, 64, k, kept)
    indices = mx.array([0] * 13 + [2] * 24, mx.uint32)
    x = weights(81, indices.size, 1, k).astype(dtype)
    decoded = FORMAT.decode(kept, bits, 64).astype(dtype)
    expected = mx.gather_mm(
        x, decoded.swapaxes(-1, -2), rhs_indices=indices, sorted_indices=True
    )

    assert mx.all(mx.isfinite(expected))
    actual = layer(x, indices, sorted_indices=True)
    mx.eval(actual, expected)
    assert_proof_ran(kernel_proofs, SWITCH_TILE_PROOFS, label="sorted prefill")
    assert_no_proof_ran(
        kernel_proofs, SWITCH_DOT_PROOFS, label="sorted prefill Dot fallback"
    )
    assert actual.dtype == expected.dtype == dtype
    assert mx.array_equal(words(actual), words(expected))
