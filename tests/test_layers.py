# SPDX-License-Identifier: Apache-2.0
"""oMLX's format layers over oQeL tensors: the rows of a decode step go
through the faces, in oMLX's own launches, and everything else through
decode."""

import logging

import mlx.core as mx
import numpy as np
import pytest
from omlx.formats.linear import MAX_ROWS, FormatLinear, FormatSwitchLinear
from support import bits as float_bits
from support import decoded, face_rows, tensors

BITS = (2, 3, 4)
N = 16


@pytest.fixture(autouse=True)
def no_fallback(caplog):
    """A face that does not compile in a layer's kernel is logged, and the
    layer decodes: the tests would compare decode with itself."""
    caplog.set_level(logging.WARNING, logger="omlx.formats.linear")
    yield
    said = [r.getMessage() for r in caplog.records if r.name == "omlx.formats.linear"]
    assert not said


def _x(seed, *shape, dtype=mx.float32):
    x = np.random.RandomState(seed).standard_normal(shape).astype(np.float32)
    return mx.array(x).astype(dtype)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("shape", [(1,), (3,), (1, MAX_ROWS), (2, 1, 4)])
@pytest.mark.parametrize("k", [96, 640, 1024])
@pytest.mark.parametrize("bits", BITS)
def test_a_linear_s_rows_are_the_face_s(bits, k, shape, dtype):
    layer = FormatLinear("oqel", bits, 64, k, tensors(bits, N, k, bits))
    x = _x(k, *shape, k, dtype=dtype)
    y = layer(x)
    assert y.shape == (*shape, N) and y.dtype == dtype
    # Each row has the bits it has alone, in the skeleton's own launch:
    # the layer's kernel ran, and not decode.
    flat, got = x.reshape(-1, k), y.reshape(-1, N)
    for row in range(flat.shape[0]):
        assert mx.array_equal(
            float_bits(got[row]), float_bits(face_rows(layer, flat[row]))
        )


@pytest.mark.parametrize("bits", BITS)
def test_a_linear_adds_its_bias(bits):
    k = 96
    bias = _x(1, N)
    kept = tensors(bits, N, k, bits)
    layer = FormatLinear("oqel", bits, 64, k, kept, bias=bias)
    x = _x(2, 1, k)
    assert mx.array_equal(layer(x)[0], face_rows(layer, x[0]) + bias)


@pytest.mark.parametrize("bits", BITS)
def test_what_no_launch_takes_isdecoded(bits):
    k = 96
    layer = FormatLinear("oqel", bits, 64, k, tensors(bits, N, k, bits))
    # More rows than a decode step and the short blocks around one.
    x = _x(3, MAX_ROWS + 1, k)
    assert mx.array_equal(layer(x), x @ decoded(layer).T)
    # An N that is not whole tiles of 8 outputs.
    odd = FormatLinear("oqel", bits, 64, k, tensors(bits, 12, k, bits))
    x = _x(4, 1, k)
    assert mx.array_equal(odd(x), x @ decoded(odd).T)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("bits", BITS)
def test_a_switch_layer_s_pairs_are_the_face_s(bits, dtype):
    experts, k = 6, 96
    kept = tensors(bits, N, k, bits, stack=(experts,))
    layer = FormatSwitchLinear("oqel", bits, 64, k, kept)
    assert layer.num_experts == experts

    def pair(x, expert):
        every = face_rows(layer, x, rows=experts * N).reshape(experts, N)
        return every[expert]

    # A row of x for each index.
    x = _x(5, 5, 1, k, dtype=dtype)
    indices = mx.array([4, 0, 5, 5, 2], dtype=mx.uint32)
    y = layer(x, indices)
    assert y.shape == (5, 1, N) and y.dtype == dtype
    for p, expert in enumerate(indices.tolist()):
        assert mx.array_equal(float_bits(y[p, 0]), float_bits(pair(x[p, 0], expert)))
    # As mlx-vlm's SwitchGLU calls it: each token's top experts.
    x = _x(6, 1, 2, 1, 1, k, dtype=dtype)
    indices = mx.array([[[3, 1, 4], [0, 5, 3]]], dtype=mx.uint32)
    y = layer(x, indices)
    assert y.shape == (1, 2, 3, 1, N)
    for token in range(2):
        for j in range(3):
            expert = indices[0, token, j].item()
            want = pair(x[0, token, 0, 0], expert)
            assert mx.array_equal(float_bits(y[0, token, j, 0]), float_bits(want))


@pytest.mark.parametrize("bits", BITS)
def test_a_switch_layer_adds_each_expert_s_bias(bits):
    experts, k = 6, 96
    kept = tensors(bits, N, k, bits, stack=(experts,))
    bias = _x(7, experts, N)
    layer = FormatSwitchLinear("oqel", bits, 64, k, kept, bias=bias)
    plain = FormatSwitchLinear("oqel", bits, 64, k, kept)
    x, indices = _x(8, 3, 1, k), mx.array([5, 1, 1], dtype=mx.uint32)
    want = plain(x, indices) + mx.expand_dims(bias[indices], -2)
    assert mx.array_equal(layer(x, indices), want)
