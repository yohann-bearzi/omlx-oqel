# SPDX-License-Identifier: Apache-2.0
"""oMLX's format layers over oQeL tensors: the rows of a decode step go
through the faces, in oMLX's own launches, and everything else through
decode."""

from collections import namedtuple
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from omlx.formats import testing
from omlx.formats.linear import MAX_ROWS, FormatLinear, FormatSwitchLinear
from support import (
    LINEAR_DOT_PROOFS,
    LINEAR_TILE_PROOFS,
    SWITCH_DOT_PROOFS,
    assert_c2,
    assert_no_failed_proofs,
    assert_no_proof_ran,
    assert_proof_ran,
    decoded,
    face_rows,
    tensors,
)
from support import bits as float_bits

BITS = (2, 3, 4)
N = 16


def _x(seed, *shape, dtype=mx.float32):
    x = np.random.RandomState(seed).standard_normal(shape).astype(np.float32)
    return mx.array(x).astype(dtype)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("shape", [(1,), (3,), (1, MAX_ROWS), (2, 1, 4)])
@pytest.mark.parametrize("k", [96, 640, 1024])
@pytest.mark.parametrize("bits", BITS)
def test_a_linear_s_rows_are_the_face_s(bits, k, shape, dtype, kernel_proofs):
    layer = FormatLinear("oqel", bits, 64, k, tensors(bits, N, k, bits))
    x = _x(k, *shape, k, dtype=dtype)
    y = layer(x)
    mx.eval(y)
    assert y.shape == (*shape, N) and y.dtype == dtype
    # Single-row and float32 calls run the Dot face bitwise; multi-row
    # bfloat16 calls take oMLX's scheduled tile/wide route under contract C2.
    flat, got = x.reshape(-1, k), y.reshape(-1, N)
    if flat.shape[0] == 1 or dtype == mx.float32:
        assert_proof_ran(kernel_proofs, LINEAR_DOT_PROOFS, label="FormatLinear rows")
        for row in range(flat.shape[0]):
            assert mx.array_equal(
                float_bits(got[row]), float_bits(face_rows(layer, flat[row]))
            )
    else:
        assert_proof_ran(
            kernel_proofs, LINEAR_TILE_PROOFS, label="multi-row bfloat16 FormatLinear"
        )
        assert_no_proof_ran(
            kernel_proofs, LINEAR_DOT_PROOFS, label="multi-row bfloat16 Dot fallback"
        )
        base = mx.stack([face_rows(layer, flat[row]) for row in range(flat.shape[0])])
        ref = flat.astype(mx.float32) @ decoded(layer).T
        assert_c2(got, base, ref)


def test_multi_row_bfloat16_linear_runs_kernel_under_c2_and_keeps_1row_bitwise(
    kernel_proofs,
):
    """Multi-row bfloat16 FormatLinear runs a compiled tile format kernel within
    C2 (including across midpoint-rounding seeds), never retiring to Dot, while
    single-row stays bitwise with the Dot face."""
    k = 640
    layer = FormatLinear("oqel", 4, 64, k, tensors(4, N, k, 4))
    w_fp32 = decoded(layer)
    xs = [_x(seed, 1, MAX_ROWS, k, dtype=mx.bfloat16) for seed in (105, 122, 130)]
    ys = [layer(x) for x in xs]
    mx.eval(*ys)
    # Check BEFORE calling face_rows or 1-row so the proof registry proves the
    # multi-row launch itself ran a compiled tile kernel and did not retire to
    # Dot or decode.
    assert_proof_ran(
        kernel_proofs, LINEAR_TILE_PROOFS, label="multi-row bfloat16 FormatLinear"
    )
    assert_no_proof_ran(
        kernel_proofs, LINEAR_DOT_PROOFS, label="multi-row bfloat16 Dot fallback"
    )
    for x, y in zip(xs, ys, strict=True):
        flat, got = x.reshape(-1, k), y.reshape(-1, N)
        base = mx.stack([face_rows(layer, flat[r]) for r in range(flat.shape[0])])
        ref = flat.astype(mx.float32) @ w_fp32.T
        assert_c2(got, base, ref)
        # Single-row stays bitwise equal to the Dot face.
        y1 = layer(x[:, :1, :])
        assert mx.array_equal(
            float_bits(y1[0, 0]), float_bits(face_rows(layer, flat[0]))
        )
    assert_proof_ran(
        kernel_proofs, LINEAR_DOT_PROOFS, label="single-row bfloat16 FormatLinear"
    )


def test_multi_row_bfloat16_linear_rejects_failed_tile_proof_fallback(monkeypatch):
    """Negative control: a broken or silently declined multi-row tile route
    that retires to Dot must fail proof assertions directly on the registry."""
    tile_wide = pytest.importorskip("omlx.formats.tile_wide")

    broken = mx.fast.metal_kernel(
        name="broken_oqel_wide",
        input_names=["x", "c", "g", "r"],
        output_names=["y"],
        source="invalid_metal;",
    )
    monkeypatch.setattr(tile_wide, "kernel", lambda face: broken)
    with testing.fresh_proofs() as proofs:
        with pytest.raises(AssertionError, match="compiled format kernel proof failed"):
            test_multi_row_bfloat16_linear_runs_kernel_under_c2_and_keeps_1row_bitwise(
                proofs
            )
        assert any(
            key[0] in LINEAR_TILE_PROOFS and proof.failed
            for key, proof in proofs.items()
        )
        with pytest.raises(AssertionError, match="compiled format kernel proof failed"):
            assert_no_failed_proofs(proofs)

    # Silent decline (kernel builder returns None without proving or logging)
    # must also fail: no tile proof ran and Dot took the fallback.
    monkeypatch.setattr(tile_wide, "kernel", lambda face: None)
    with testing.fresh_proofs() as proofs:
        with pytest.raises(AssertionError, match="did not prove every kernel"):
            test_multi_row_bfloat16_linear_runs_kernel_under_c2_and_keeps_1row_bitwise(
                proofs
            )
        assert not any(
            key[0] in LINEAR_TILE_PROOFS and proof.ran for key, proof in proofs.items()
        )
        with pytest.raises(AssertionError, match="unexpected fallback proof ran"):
            assert_no_proof_ran(proofs, LINEAR_DOT_PROOFS)


def test_proof_helpers_reject_failed_unrun_and_fallback_proofs():
    """Negative control for the direct proof-registry assertion helpers."""
    face = namedtuple("_Face", "key")
    oqel_face = face("oqel_tile_b4")
    other_face = face("affine_tile_b4")
    ok = SimpleNamespace(ran={("wide",)}, failed=False)
    unrun = SimpleNamespace(ran=set(), failed=False)
    failed = SimpleNamespace(ran={("wide",)}, failed=True)

    # Empty registry fails assert_proof_ran.
    with pytest.raises(AssertionError, match="did not prove every kernel"):
        assert_proof_ran({}, LINEAR_TILE_PROOFS)
    # Partial unrun alongside a healthy proof still fails.
    mixed = {
        ("format_linear_tile_nax", oqel_face, 3): ok,
        ("format_linear_tile_nax", oqel_face, 4): unrun,
    }
    with pytest.raises(AssertionError, match="did not prove every kernel"):
        assert_proof_ran(mixed, LINEAR_TILE_PROOFS, face_prefix="oqel_")
    # face_prefix isolates oQeL proofs from non-oQeL unrun entries.
    prefixed = {
        ("format_linear_tile_nax", oqel_face, 4): ok,
        ("format_linear_tile_nax", other_face, 4): unrun,
    }
    assert_proof_ran(prefixed, LINEAR_TILE_PROOFS, face_prefix="oqel_")
    # Any failed proof fails every helper, even if ran is non-empty.
    retired = {("format_linear_tile_nax", oqel_face, 4): failed}
    with pytest.raises(AssertionError, match="compiled format kernel proof failed"):
        assert_no_failed_proofs(retired)
    with pytest.raises(AssertionError, match="compiled format kernel proof failed"):
        assert_proof_ran(retired, LINEAR_TILE_PROOFS)
    with pytest.raises(AssertionError, match="compiled format kernel proof failed"):
        assert_no_proof_ran(retired, LINEAR_DOT_PROOFS)
    # Unexpected fallback proof ran fails assert_no_proof_ran.
    dot_ran = {
        ("format_linear", oqel_face, 4): ok,
        ("format_linear", other_face, 4): ok,
    }
    assert_no_proof_ran(
        {("format_linear", other_face, 4): ok}, LINEAR_DOT_PROOFS, face_prefix="oqel_"
    )
    with pytest.raises(AssertionError, match="unexpected Dot fallback proof ran"):
        assert_no_proof_ran(
            dot_ran, LINEAR_DOT_PROOFS, face_prefix="oqel_", label="Dot fallback"
        )
    # Load-time warm-up populates Proof.ran without Proof.graphs: executed=True
    # must reject warmed-only entries, while executed_only=True allows warmed
    # Dot proofs yet still rejects executed or failed Dot proofs.
    warmed_only = SimpleNamespace(ran={("wide",)}, graphs={}, failed=False)
    executed = SimpleNamespace(ran={("wide",)}, graphs={"sig": object()}, failed=False)
    failed_empty = SimpleNamespace(ran={("wide",)}, graphs={}, failed=True)
    with pytest.raises(AssertionError, match="did not prove every kernel"):
        assert_proof_ran(
            {
                ("format_linear_tile_nax", oqel_face, 3): executed,
                ("format_linear_tile_nax", oqel_face, 4): warmed_only,
            },
            LINEAR_TILE_PROOFS,
            face_prefix="oqel_",
            executed=True,
        )
    assert_proof_ran(
        {("format_linear_tile_nax", oqel_face, 4): executed},
        LINEAR_TILE_PROOFS,
        face_prefix="oqel_",
        executed=True,
    )
    assert_no_proof_ran(
        {("format_linear", oqel_face, 4): warmed_only},
        LINEAR_DOT_PROOFS,
        face_prefix="oqel_",
        executed_only=True,
    )
    with pytest.raises(AssertionError, match="unexpected Dot fallback proof ran"):
        assert_no_proof_ran(
            {("format_linear", oqel_face, 4): executed},
            LINEAR_DOT_PROOFS,
            face_prefix="oqel_",
            label="Dot fallback",
            executed_only=True,
        )
    with pytest.raises(AssertionError, match="compiled format kernel proof failed"):
        assert_no_proof_ran(
            {("format_linear", oqel_face, 4): failed_empty},
            LINEAR_DOT_PROOFS,
            face_prefix="oqel_",
            executed_only=True,
        )


def test_c2_bound_rejects_excess_error_and_non_finite():
    """Negative control: assert_c2 catches excess rel_l2 (including above
    1.05x and +1e-6 slack), zero/tiny reference norms, exact boundary equality,
    NaN, Inf and shape mismatches rather than passing vacuously."""
    ref = mx.array([1.1, -2.3, 3.7, -4.9], dtype=mx.float32)
    base = ref.astype(mx.bfloat16)
    err = base.astype(mx.float32) - ref
    assert_c2(base, base, ref)
    assert_c2(ref + 1.02 * err, base, ref)
    # 1.10x the baseline error exceeds the 1.05x + 1e-6 C2 bar.
    with pytest.raises(AssertionError, match="C2 rel_l2"):
        assert_c2(ref + 1.10 * err, base, ref)
    nan_arr = mx.array([float("nan"), -2.3, 3.7, -4.9], dtype=mx.bfloat16)
    inf_arr = mx.array([float("inf"), -2.3, 3.7, -4.9], dtype=mx.bfloat16)
    with pytest.raises(AssertionError, match="non-finite output"):
        assert_c2(nan_arr, base, ref)
    with pytest.raises(AssertionError, match="non-finite output"):
        assert_c2(inf_arr, base, ref)
    with pytest.raises(AssertionError, match="non-finite baseline"):
        assert_c2(base, nan_arr, ref)
    with pytest.raises(AssertionError, match="non-finite reference"):
        assert_c2(base, base, nan_arr.astype(mx.float32))
    with pytest.raises(AssertionError, match="shape mismatch"):
        assert_c2(base.reshape(2, 2), base, ref)
    # Misshaped ref with equal element count must not silently flatten.
    with pytest.raises(AssertionError, match="shape mismatch"):
        assert_c2(base.reshape(2, 2), base.reshape(2, 2), ref)
    # Exact baseline (rb == 0): +1e-6 slack permits 5e-7 and rejects 2e-6.
    exact = mx.array([1.0, -2.0, 4.0, -8.0], dtype=mx.float32)
    exact_bf16 = exact.astype(mx.bfloat16)
    assert_c2(exact + 5e-7 * exact, exact_bf16, exact)
    with pytest.raises(AssertionError, match="C2 rel_l2"):
        assert_c2(exact + 2e-6 * exact, exact_bf16, exact)
    # Zero reference stays finite via the 1e-30 denominator floor, while a small
    # non-zero reference is not masked by an inflated floor.
    zeros = mx.zeros((4,), dtype=mx.float32)
    assert_c2(zeros.astype(mx.bfloat16), zeros.astype(mx.bfloat16), zeros)
    tiny = mx.array([1e-3, 0.0, 0.0, 0.0], dtype=mx.float32)
    with pytest.raises(AssertionError, match="C2 rel_l2"):
        assert_c2(tiny + 2e-6 * tiny, tiny, tiny)
    # Exact boundary rn == limit (1.05 * 20*2^35 + 1e-6 == 21*2^35 in float64).
    unit = mx.array([0.0, 1.0, 0.0, 0.0], dtype=mx.float32)
    rb_exact = float(20 * (1 << 35))
    rn_exact = float(21 * (1 << 35))
    assert_c2(
        mx.array([rn_exact, 1.0, 0.0, 0.0], dtype=mx.float32),
        mx.array([rb_exact, 1.0, 0.0, 0.0], dtype=mx.float32),
        unit,
    )


@pytest.mark.parametrize("bits", BITS)
def test_a_linear_adds_its_bias(bits, kernel_proofs):
    k = 96
    bias = _x(1, N)
    kept = tensors(bits, N, k, bits)
    layer = FormatLinear("oqel", bits, 64, k, kept, bias=bias)
    x = _x(2, 1, k)
    assert mx.array_equal(layer(x)[0], face_rows(layer, x[0]) + bias)
    assert_proof_ran(kernel_proofs, LINEAR_DOT_PROOFS, label="FormatLinear bias")


@pytest.mark.parametrize("bits", BITS)
def test_what_no_launch_takes_isdecoded(bits, kernel_proofs):
    k = 96
    layer = FormatLinear("oqel", bits, 64, k, tensors(bits, N, k, bits))
    # More rows than a decode step and the short blocks around one.
    x = _x(3, MAX_ROWS + 1, k)
    assert mx.array_equal(layer(x), x @ decoded(layer).T)
    # An N that is not whole tiles of 8 outputs.
    odd = FormatLinear("oqel", bits, 64, k, tensors(bits, 12, k, bits))
    x = _x(4, 1, k)
    assert mx.array_equal(odd(x), x @ decoded(odd).T)
    assert_no_proof_ran(
        kernel_proofs,
        LINEAR_DOT_PROOFS | LINEAR_TILE_PROOFS,
        label="decoded-only FormatLinear",
    )


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("bits", BITS)
def test_a_switch_layer_s_pairs_are_the_face_s(bits, dtype, kernel_proofs):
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
    assert_proof_ran(kernel_proofs, SWITCH_DOT_PROOFS, label="FormatSwitchLinear rows")


@pytest.mark.parametrize("bits", BITS)
def test_a_switch_layer_adds_each_expert_s_bias(bits, kernel_proofs):
    experts, k = 6, 96
    kept = tensors(bits, N, k, bits, stack=(experts,))
    bias = _x(7, experts, N)
    layer = FormatSwitchLinear("oqel", bits, 64, k, kept, bias=bias)
    plain = FormatSwitchLinear("oqel", bits, 64, k, kept)
    x, indices = _x(8, 3, 1, k), mx.array([5, 1, 1], dtype=mx.uint32)
    want = plain(x, indices) + mx.expand_dims(bias[indices], -2)
    assert mx.array_equal(layer(x, indices), want)
    assert_proof_ran(kernel_proofs, SWITCH_DOT_PROOFS, label="FormatSwitchLinear bias")
