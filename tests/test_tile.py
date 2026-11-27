# SPDX-License-Identifier: Apache-2.0
"""oQeL tile weights match the decoder before and after the activation cast."""

import mlx.core as mx
import pytest
from omlx import formats
from omlx.formats import testing
from omlx.formats.linear import FormatSwitchLinear
from support import bits as words
from support import tensors

from omlx_oqel import FORMAT, OQeLFormat, codebook


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("k", [96, 640, 2560])
def test_tile_reads_the_decoded_weights_of_expert_rows(bits, k):
    n = 8
    kept = tensors(37, n, k, bits, stack=(3,))
    layer = FormatSwitchLinear("oqel", bits, 64, k, kept)
    face = formats.tile(layer, k, n)
    assert face is not None
    assert face.key == f"oqel_tile_b{bits}"
    operands = [layer[name] for name in ("codes", *face.tensors)]
    rows = [3 * n - 1, 0, n, n - 1]
    decoded = FORMAT.decode(kept, bits, 64).reshape(-1, k)[mx.array(rows)]
    for dtype in (mx.float32, mx.float16, mx.bfloat16):
        raw, rounded = testing.tile_rows(face, operands, k, rows, dtype)
        assert mx.array_equal(words(raw), words(decoded))
        assert mx.array_equal(words(rounded), words(decoded.astype(dtype)))


def test_tile_reads_the_checkpoint_table():
    bits, n, k = 2, 8, 96
    table = codebook.Table((-50, -10, 30, 77))
    fmt = OQeLFormat(codebook.Layout(tables=(table,)))
    kept = tensors(11, n, k, bits, stack=(1,))
    layer = FormatSwitchLinear(fmt, bits, 64, k, kept)
    face = formats.tile(layer, k, n)
    assert face is not None
    assert face.key == f"oqel_tile_b{bits}{fmt.spec.tag}"
    default = FORMAT.tile(FormatSwitchLinear("oqel", bits, 64, k, kept), k, n)
    assert default.key == f"oqel_tile_b{bits}"
    assert face.key != default.key
    rows = list(range(n))
    actual, _ = testing.tile_rows(
        face, [kept[name] for name in ("codes", *face.tensors)], k, rows, mx.float32
    )
    expected = fmt.decode(kept, bits, 64)[0]
    assert not mx.array_equal(words(expected), words(FORMAT.decode(kept, bits, 64)[0]))
    assert mx.array_equal(words(actual), words(expected))


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("k", [96, 640, 2560])
def test_tile_constructor_reads_nothing(bits, k):
    n = 8
    kept = tensors(41, n, k, bits, stack=(2,))
    layer = FormatSwitchLinear("oqel", bits, 64, k, kept)
    face = formats.tile(layer, k, n)
    assert face is not None
    operands = [layer[name] for name in ("codes", *face.tensors)]
    testing.check_constructor_reads(
        face, operands, k, [0, n - 1, 2 * n - 1], mx.bfloat16, codes_name="codes"
    )


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("k", [640, 1024])
def test_dot_constructor_reads_nothing(bits, k):
    n = 8
    kept = tensors(43, n, k, bits)
    layer = FormatSwitchLinear(
        "oqel", bits, 64, k, {k_: v[None] for k_, v in kept.items()}
    )
    face = formats.dot(layer, k, n)
    assert face is not None
    operands = [layer[name] for name in ("codes", *face.tensors)]
    testing.check_constructor_reads(
        face, operands, k, [0, n - 1], mx.bfloat16, codes_name="codes"
    )
