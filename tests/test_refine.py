# SPDX-License-Identifier: Apache-2.0
"""The refinement's code packing and its Hessian coordinate descent."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from omlx_oqel import codebook


def _gram(rng, k):
    a = rng.normal(size=(k, k))
    g = a.T @ a
    return g + 3 * np.diag(np.diag(g))


def _build(rng, w, bits):
    n, k = w.shape
    codes = mx.array(rng.integers(0, 1 << bits, size=(n, k)).astype(np.uint32))
    return {
        "codes": codebook.pack_codes(codes, bits),
        "group_scales": mx.array(
            rng.integers(1, 128, size=(n, k // 16)).astype(np.uint8)
        ),
        "row_scales": mx.array(
            rng.uniform(3.0, 8.0, size=(n,)).astype(np.float32)
        ).astype(mx.bfloat16),
    }


def _objective(decode, w, h):
    d = np.asarray(decode.astype(mx.float32), dtype=np.float64) - np.asarray(
        w.astype(mx.float32), dtype=np.float64
    )
    return float(np.sum((d @ np.asarray(h, dtype=np.float64)) * d))


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("k", [32, 64, 96, 640])
def test_pack_codes_inverts_codes_and_matches_encoder(bits, k):
    rng = np.random.default_rng(0)
    codes = mx.array(rng.integers(0, 1 << bits, size=(16, k)).astype(np.uint32))
    packed = codebook.pack_codes(codes, bits)
    assert packed.dtype == mx.uint32
    assert packed.shape == (16, k * bits // 32)
    assert mx.array_equal(codebook.codes(packed, bits), codes)
    from omlx_oqel import encoder

    enc = encoder.encode(
        mx.array((rng.normal(size=(16, k)) * 0.05).astype(np.float32)),
        mx.ones((k,), mx.float32),
        bits,
        codebook.DEFAULT.levels(bits),
    )
    assert mx.array_equal(
        codebook.pack_codes(codebook.codes(enc["codes"], bits), bits), enc["codes"]
    )


def test_runtime_dependencies_include_numpy():
    import tomllib
    from pathlib import Path

    data = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    )
    assert any(dep.startswith("numpy") for dep in data["project"]["dependencies"])


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_pack_codes_no_out_of_bounds_stream_write(bits):
    import os
    import subprocess
    import sys

    script = (
        "import mlx.core as mx\n"
        "from omlx_oqel import codebook\n"
        f"out = codebook.pack_codes(mx.zeros((16, 32), mx.uint32), {bits})\n"
        "mx.eval(out)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, "MTL_SHADER_VALIDATION": "1"},
    )
    assert done.returncode == 0, done.stderr[-2000:]


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_pack_codes_round_trips_a_stack_and_an_odd_width(bits):
    rng = np.random.default_rng(1)
    codes = mx.array(rng.integers(0, 1 << bits, size=(3, 16, 96)).astype(np.uint32))
    packed = codebook.pack_codes(codes, bits)
    assert packed.shape == (3, 16, 96 * bits // 32)
    assert mx.array_equal(codebook.codes(packed, bits), codes)


def test_pack_codes_rejects_bad_bits_and_unaligned_width():
    for shape, bits in (((32,), 1), ((32,), 5)):
        with pytest.raises(ValueError, match="has no packing"):
            codebook.pack_codes(mx.zeros(shape, mx.uint32), bits)
    for shape, bits in (((16,), 4), ((48,), 3), ((16, 0), 4), ((0,), 3)):
        with pytest.raises(ValueError, match="not whole words"):
            codebook.pack_codes(mx.zeros(shape, mx.uint32), bits)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_pack_codes_handles_empty_leading_dims(bits):
    for lead in ((0,), (2, 0)):
        empty = mx.zeros((*lead, 32), mx.uint32)
        packed = codebook.pack_codes(empty, bits)
        assert packed.dtype == mx.uint32
        assert packed.shape == (*lead, bits)
        assert codebook.codes(packed, bits).shape == (*lead, 32)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_refine_lowers_hessian_error_across_widths(bits):
    from omlx_oqel import refine

    rng = np.random.default_rng(0)
    n, k = 16, 64
    w = mx.array((rng.normal(size=(n, k)) * 0.1).astype(np.float32))
    tensors = _build(rng, np.asarray(w), bits)
    gram = _gram(rng, k)
    before = _objective(
        codebook.decode(
            tensors["codes"],
            tensors["group_scales"],
            tensors["row_scales"],
            bits,
            codebook.DEFAULT,
        ),
        w,
        gram,
    )
    refined = refine.refine(
        w,
        tensors,
        mx.array(gram.astype(np.float32)),
        bits,
        codebook.DEFAULT.levels(bits),
    )
    assert refined is not None
    after = _objective(
        codebook.decode(
            refined["codes"],
            refined["group_scales"],
            refined["row_scales"],
            bits,
            codebook.DEFAULT,
        ),
        w,
        gram,
    )
    assert after < before
    q = np.asarray(codebook.codes(refined["codes"], bits))
    interior = (q > 0) & (q < (1 << bits) - 1)
    assert int(np.sum(interior)) > q.size // 4
    assert refined["codes"].shape == tensors["codes"].shape
    assert refined["codes"].dtype == mx.uint32
    assert mx.array_equal(refined["group_scales"], tensors["group_scales"])
    assert mx.array_equal(refined["row_scales"], tensors["row_scales"])


def test_refine_is_scale_invariant():
    from omlx_oqel import refine

    rng = np.random.default_rng(2)
    n, k = 8, 32
    w = mx.array((rng.normal(size=(n, k)) * 0.1).astype(np.float32))
    tensors = _build(rng, np.asarray(w), 4)
    assert tensors["row_scales"].dtype == mx.bfloat16
    gram = _gram(rng, k)
    small = dict(tensors)
    small["row_scales"] = (
        tensors["row_scales"].astype(mx.float32) * (2.0**-20)
    ).astype(mx.bfloat16)
    big = refine.refine(
        w,
        tensors,
        mx.array(gram.astype(np.float32)),
        4,
        codebook.DEFAULT.levels(4),
    )
    tiny = refine.refine(
        (w.astype(mx.float32) * (2.0**-20)).astype(mx.float32),
        small,
        mx.array(gram.astype(np.float32)),
        4,
        codebook.DEFAULT.levels(4),
    )
    assert big is not None and tiny is not None
    assert mx.array_equal(big["codes"], tiny["codes"])


def test_refine_skips_nonpositive_hessian_diagonal():
    from omlx_oqel import refine

    rng = np.random.default_rng(3)
    n, k = 4, 32
    w = mx.array((rng.normal(size=(n, k)) * 0.1).astype(np.float32))
    tensors = _build(rng, np.asarray(w), 4)
    gram = np.eye(k, dtype=np.float32)
    gram[0, 0] = -1.0
    gram[1, 1] = 0.0
    refined = refine.refine(w, tensors, mx.array(gram), 4, codebook.DEFAULT.levels(4))
    assert refined is not None
    old_codes = codebook.codes(tensors["codes"], 4)
    new_codes = codebook.codes(refined["codes"], 4)
    assert mx.array_equal(old_codes[:, :2], new_codes[:, :2])


def test_refine_oriented_and_zero_scales():
    from omlx_oqel import refine

    rng = np.random.default_rng(5)
    n, k = 8, 64
    w = mx.array((rng.normal(size=(n, k)) * 0.1).astype(np.float32))
    tensors = _build(rng, np.asarray(w), 4)
    scales = np.asarray(tensors["group_scales"]).copy()
    scales |= 0x80
    scales[0, 1] = 0
    tensors["group_scales"] = mx.array(scales)
    gram = _gram(rng, k)
    refined = refine.refine(
        w,
        tensors,
        mx.array(gram.astype(np.float32)),
        4,
        codebook.DEFAULT.levels(4),
    )
    assert refined is not None
    zero_codes = codebook.codes(tensors["codes"], 4)[0, 16:32]
    zero_new = codebook.codes(refined["codes"], 4)[0, 16:32]
    assert mx.array_equal(zero_codes, zero_new)
    before = _objective(
        codebook.decode(
            tensors["codes"],
            tensors["group_scales"],
            tensors["row_scales"],
            4,
            codebook.DEFAULT,
        ),
        w,
        gram,
    )
    after = _objective(
        codebook.decode(
            refined["codes"],
            refined["group_scales"],
            refined["row_scales"],
            4,
            codebook.DEFAULT,
        ),
        w,
        gram,
    )
    assert after < before


def test_refine_nonfinite_returns_none():
    from omlx_oqel import refine

    rng = np.random.default_rng(4)
    n, k = 4, 32
    tensors = _build(rng, np.zeros((n, k)), 4)
    w = mx.array((rng.normal(size=(n, k)) * 0.1).astype(np.float32))
    assert (
        refine.refine(w, tensors, mx.eye(k), 4, codebook.DEFAULT.levels(4)) is not None
    )
    w_nan = mx.array(w)
    w_nan[0, 0] = mx.array(np.nan, mx.float32)
    assert (
        refine.refine(w_nan, tensors, mx.eye(k), 4, codebook.DEFAULT.levels(4)) is None
    )
    w_inf = mx.array(w)
    w_inf[0, :] = mx.array(np.inf, mx.float32)
    pos_h = mx.array((np.eye(k) + 1e-3).astype(np.float32))
    assert refine.refine(w_inf, tensors, pos_h, 4, codebook.DEFAULT.levels(4)) is None
    if mx.metal.is_available():
        q_seven = mx.full((n, k), 7, dtype=mx.uint32)
        q_nan = refine._kernel_refine(
            w_nan,
            codebook.pack_codes(q_seven, 4),
            tensors["group_scales"],
            tensors["row_scales"],
            mx.eye(k),
            4,
            codebook.DEFAULT.levels(4),
        )
        mx.eval(q_nan)
        assert int(q_nan[0, 0].item()) == 7
        original_kernel = refine._kernel_refine
        try:
            refine._kernel_refine = lambda _w, codes, _s, _rs, _h, bits, _lvl: (
                (1 << bits) - 1
            ) - codebook.codes(codes, bits)
            assert (
                refine.refine(w, tensors, mx.eye(k), 4, codebook.DEFAULT.levels(4))
                is None
            )
        finally:
            refine._kernel_refine = original_kernel
    original = refine._nearest
    try:
        refine._nearest = lambda table, want: len(table) - 1 if want < 0 else 0
        assert (
            refine._refine_host(w, tensors, mx.eye(k), 4, codebook.DEFAULT.levels(4))
            is None
        )
    finally:
        refine._nearest = original


def test_refine_clamps_large_positive_want():
    from omlx_oqel import refine

    for bits in (2, 3, 4):
        levels = codebook.DEFAULT.levels(bits)
        count = 1 << bits
        w = mx.zeros((1, 32), mx.float32)
        w[0, 0] = mx.array(1.0, mx.float32)
        q = mx.ones((1, 32), mx.uint32)
        tensors = {
            "codes": codebook.pack_codes(q, bits),
            "group_scales": mx.ones((1, 2), mx.uint8),
            "row_scales": mx.array([2.0**-33], mx.float32).astype(mx.bfloat16),
        }
        out = refine.refine(w, tensors, mx.eye(32), bits, levels)
        assert out is not None, bits
        assert int(codebook.codes(out["codes"], bits)[0, 0]) == count - 1, bits
        host = refine._refine_host(w, tensors, mx.eye(32), bits, levels)
        assert host is not None, bits
        assert int(codebook.codes(host["codes"], bits)[0, 0]) == count - 1, bits
        assert refine._nearest(np.asarray(levels, np.float64), 1e20) == count - 1


def test_objective_mx_accumulates_multiple_chunks_and_catches_late_nonfinite():
    from omlx_oqel import refine

    rng = np.random.default_rng(10)
    n, k = 16, 32
    w = mx.array((rng.normal(size=(n, k)) * 0.1).astype(np.float32))
    codes = mx.array(rng.integers(0, 16, (n, k)).astype(np.uint32))
    tensors = {
        "codes": codebook.pack_codes(codes, 4),
        "group_scales": mx.array(rng.integers(1, 128, (n, k // 16)).astype(np.uint8)),
        "row_scales": mx.array(rng.uniform(3.0, 8.0, (n,)).astype(np.float32)).astype(
            mx.bfloat16
        ),
    }
    decoded = refine._decoded(
        tensors["codes"],
        tensors["group_scales"],
        tensors["row_scales"],
        4,
        codebook.DEFAULT.levels(4),
    )
    gram = mx.array(np.eye(k, dtype=np.float32))
    assert np.isclose(
        float(refine._objective_mx(decoded, w, gram, chunk_elems=128)),
        refine._objective(np.asarray(decoded), np.asarray(w), np.asarray(gram)),
    )
    late = mx.array(np.asarray(w).copy())
    late[-1, 0] = mx.array(np.nan, mx.float32)
    assert not math.isfinite(
        float(refine._objective_mx(decoded, late, gram, chunk_elems=128))
    )


def test_kernel_matches_the_host_descent():
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    from omlx_oqel import refine

    rng = np.random.default_rng(9)
    for bits in (2, 3, 4):
        for n, k in ((1, 32), (8, 64), (4, 96), (16, 320)):
            w = mx.array((rng.normal(size=(n, k)) * 0.1).astype(np.float32))
            tensors = _build(rng, np.asarray(w), bits)
            gram = _gram(rng, k)
            gram_mx = mx.array(gram.astype(np.float32))
            levels = codebook.DEFAULT.levels(bits)
            host = refine._refine_host(w, tensors, gram_mx, bits, levels)
            assert host is not None
            kernel = refine._kernel_refine(
                w,
                tensors["codes"],
                tensors["group_scales"],
                tensors["row_scales"],
                gram_mx,
                bits,
                levels,
            )
            mx.eval(kernel)
            assert mx.array_equal(kernel, codebook.codes(host["codes"], bits))
            got = refine.refine(w, tensors, gram_mx, bits, levels)
            assert got is not None
            assert mx.array_equal(got["codes"], host["codes"])


def test_kernel_is_deterministic_on_real_shape():
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    from omlx_oqel import refine

    rng = np.random.default_rng(0)
    for bits in (2, 3, 4):
        n, k = 8, 64
        w_s = mx.array((rng.normal(size=(n, k)) * 0.1).astype(np.float32))
        t_s = _build(rng, np.asarray(w_s), bits)
        g_s = mx.array(_gram(rng, k).astype(np.float32))
        lv = codebook.DEFAULT.levels(bits)
        q1 = refine._kernel_refine(
            w_s, t_s["codes"], t_s["group_scales"], t_s["row_scales"], g_s, bits, lv
        )
        mx.eval(q1)
        q2 = refine._kernel_refine(
            w_s, t_s["codes"], t_s["group_scales"], t_s["row_scales"], g_s, bits, lv
        )
        mx.eval(q2)
        assert mx.array_equal(q1, q2)

    n, k = 640, 2560
    w = mx.array((rng.normal(size=(n, k)) * 0.05).astype(np.float32))
    tensors = _build(rng, np.asarray(w), 4)
    a = rng.normal(size=(k, k)).astype(np.float32)
    gram_np = a.T @ a + 3 * np.diag(np.diag(a.T @ a))
    gram = mx.array(gram_np.astype(np.float32))
    levels = codebook.DEFAULT.levels(4)
    k1 = refine._kernel_refine(
        w,
        tensors["codes"],
        tensors["group_scales"],
        tensors["row_scales"],
        gram,
        4,
        levels,
    )
    mx.eval(k1)
    k2 = refine._kernel_refine(
        w,
        tensors["codes"],
        tensors["group_scales"],
        tensors["row_scales"],
        gram,
        4,
        levels,
    )
    mx.eval(k2)
    assert mx.array_equal(k1, k2)
    r1 = refine.refine(w, tensors, gram, 4, levels)
    r2 = refine.refine(w, tensors, gram, 4, levels)
    assert r1 is not None and r2 is not None
    assert mx.array_equal(r1["codes"], r2["codes"])
    assert mx.array_equal(codebook.codes(r1["codes"], 4), k1)
    before = _objective(
        codebook.decode(
            tensors["codes"],
            tensors["group_scales"],
            tensors["row_scales"],
            4,
            codebook.DEFAULT,
        ),
        w,
        gram_np,
    )
    after = _objective(
        codebook.decode(
            r1["codes"],
            r1["group_scales"],
            r1["row_scales"],
            4,
            codebook.DEFAULT,
        ),
        w,
        gram_np,
    )
    assert after < before


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_kernel_no_out_of_bounds_memory_access(bits):
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    import os
    import subprocess
    import sys

    script = (
        "import mlx.core as mx\n"
        "import numpy as np\n"
        "from omlx_oqel import codebook, refine\n"
        "rng = np.random.default_rng(11)\n"
        f"bits = {bits}\n"
        "levels = codebook.DEFAULT.levels(bits)\n"
        "for n, k in ((1, 32), (4, 96), (16, 320)):\n"
        "    w = mx.array((rng.normal(size=(n, k)) * 0.1).astype(np.float32))\n"
        "    c = mx.array(rng.integers(0, 1 << bits, size=(n, k)).astype(np.uint32))\n"
        "    p = codebook.pack_codes(c, bits)\n"
        "    s = mx.array(rng.integers(1, 128, size=(n, k // 16)).astype(np.uint8))\n"
        "    r = mx.array(rng.uniform(3.0, 8.0, size=(n,)).astype(np.float32))"
        ".astype(mx.bfloat16)\n"
        "    q = refine._kernel_refine(w, p, s, r, mx.eye(k), bits, levels)\n"
        "    mx.eval(q)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, "MTL_SHADER_VALIDATION": "1"},
    )
    assert done.returncode == 0, done.stderr[-2000:]


def test_refine_accepts_bfloat16_weights_and_runs_multiple_sweeps():
    from omlx_oqel import refine

    rng = np.random.default_rng(13)
    n, k = 16, 64
    w_f32 = mx.array((rng.normal(size=(n, k)) * 0.1).astype(np.float32))
    w_bf16 = w_f32.astype(mx.bfloat16)
    tensors = _build(rng, np.asarray(w_f32), 4)
    gram_np = _gram(rng, k)
    gram = mx.array(gram_np.astype(np.float32))
    levels = codebook.DEFAULT.levels(4)
    before = _objective(
        codebook.decode(
            tensors["codes"],
            tensors["group_scales"],
            tensors["row_scales"],
            4,
            codebook.DEFAULT,
        ),
        w_bf16,
        gram_np,
    )
    multi = refine.refine(w_bf16, tensors, gram, 4, levels)
    multi_host = refine._refine_host(w_bf16, tensors, gram, 4, levels)
    assert multi is not None and multi_host is not None
    assert mx.array_equal(multi["codes"], multi_host["codes"])
    after_multi = _objective(
        codebook.decode(
            multi["codes"],
            multi["group_scales"],
            multi["row_scales"],
            4,
            codebook.DEFAULT,
        ),
        w_bf16,
        gram_np,
    )
    assert after_multi < before
    orig_passes, orig_sweeps = refine.PASSES, refine.SWEEPS
    try:
        refine.PASSES, refine.SWEEPS = 1, 1
        one = refine.refine(w_bf16, tensors, gram, 4, levels)
        one_host = refine._refine_host(w_bf16, tensors, gram, 4, levels)
    finally:
        refine.PASSES, refine.SWEEPS = orig_passes, orig_sweeps
    assert one is not None and one_host is not None
    assert mx.array_equal(one["codes"], one_host["codes"])
    after_one = _objective(
        codebook.decode(
            one["codes"],
            one["group_scales"],
            one["row_scales"],
            4,
            codebook.DEFAULT,
        ),
        w_bf16,
        gram_np,
    )
    assert after_multi < after_one


def test_refine_empty_and_partial_nonfinite_stack():
    from omlx_oqel import refine

    rng = np.random.default_rng(14)
    empty_w = mx.zeros((0, 32), mx.float32)
    empty_tensors = {
        "codes": mx.zeros((0, 4), mx.uint32),
        "group_scales": mx.zeros((0, 2), mx.uint8),
        "row_scales": mx.zeros((0,), mx.bfloat16),
    }
    assert (
        refine.refine(empty_w, empty_tensors, mx.eye(32), 4, codebook.DEFAULT.levels(4))
        is None
    )
    w = mx.array((rng.normal(size=(2, 4, 32)) * 0.1).astype(np.float32))
    w[0, :, :] = mx.array(np.nan, mx.float32)
    codes = mx.array(rng.integers(0, 16, size=(2, 4, 32)).astype(np.uint32))
    tensors = {
        "codes": codebook.pack_codes(codes, 4),
        "group_scales": mx.array(rng.integers(1, 128, size=(2, 4, 2)).astype(np.uint8)),
        "row_scales": mx.array(
            rng.uniform(3.0, 8.0, size=(2, 4)).astype(np.float32)
        ).astype(mx.bfloat16),
    }
    assert refine.refine(w, tensors, mx.eye(32), 4, codebook.DEFAULT.levels(4)) is None


def test_refine_handles_3d_and_4d_stacks():
    from omlx_oqel import refine

    rng = np.random.default_rng(7)
    levels4 = codebook.DEFAULT.levels(4)
    w3 = mx.array((rng.normal(size=(3, 16, 64)) * 0.1).astype(np.float32))
    codes3 = mx.array(rng.integers(0, 16, size=(3, 16, 64)).astype(np.uint32))
    tensors3 = {
        "codes": codebook.pack_codes(codes3, 4),
        "group_scales": mx.array(
            rng.integers(1, 128, size=(3, 16, 4)).astype(np.uint8)
        ),
        "row_scales": mx.array(
            rng.uniform(3.0, 8.0, size=(3, 16)).astype(np.float32)
        ).astype(mx.bfloat16),
    }
    gram3 = np.stack([_gram(rng, 64) for _ in range(3)], axis=0)
    gram3_mx = mx.array(gram3.astype(np.float32))
    refined3 = refine.refine(w3, tensors3, gram3_mx, 4, levels4)
    assert refined3 is not None
    assert refined3["codes"].shape == tensors3["codes"].shape
    for e in range(3):
        t_e = {name: val[e] for name, val in tensors3.items()}
        r_e = {name: val[e] for name, val in refined3.items()}
        before_e = _objective(
            codebook.decode(
                t_e["codes"],
                t_e["group_scales"],
                t_e["row_scales"],
                4,
                codebook.DEFAULT,
            ),
            w3[e],
            gram3[e],
        )
        after_e = _objective(
            codebook.decode(
                r_e["codes"],
                r_e["group_scales"],
                r_e["row_scales"],
                4,
                codebook.DEFAULT,
            ),
            w3[e],
            gram3[e],
        )
        assert after_e < before_e
        single_e = refine.refine(w3[e], t_e, gram3_mx[e], 4, levels4)
        assert single_e is not None
        assert mx.array_equal(refined3["codes"][e], single_e["codes"])

    w4 = mx.array((rng.normal(size=(2, 2, 8, 32)) * 0.1).astype(np.float32))
    codes4 = mx.array(rng.integers(0, 16, size=(2, 2, 8, 32)).astype(np.uint32))
    tensors4 = {
        "codes": codebook.pack_codes(codes4, 4),
        "group_scales": mx.array(
            rng.integers(1, 128, size=(2, 2, 8, 2)).astype(np.uint8)
        ),
        "row_scales": mx.array(
            rng.uniform(3.0, 8.0, size=(2, 2, 8)).astype(np.float32)
        ).astype(mx.bfloat16),
    }
    gram2d = _gram(rng, 32)
    refined4_shared = refine.refine(
        w4, tensors4, mx.array(gram2d.astype(np.float32)), 4, levels4
    )
    assert refined4_shared is not None
    assert refined4_shared["codes"].shape == tensors4["codes"].shape
    before_shared = _objective(
        codebook.decode(
            tensors4["codes"],
            tensors4["group_scales"],
            tensors4["row_scales"],
            4,
            codebook.DEFAULT,
        ),
        w4,
        gram2d,
    )
    after_shared = _objective(
        codebook.decode(
            refined4_shared["codes"],
            refined4_shared["group_scales"],
            refined4_shared["row_scales"],
            4,
            codebook.DEFAULT,
        ),
        w4,
        gram2d,
    )
    assert after_shared < before_shared

    gram4 = np.stack([_gram(rng, 32) for _ in range(4)], axis=0).reshape(2, 2, 32, 32)
    gram4_mx = mx.array(gram4.astype(np.float32))
    refined4 = refine.refine(w4, tensors4, gram4_mx, 4, levels4)
    assert refined4 is not None
    assert refined4["codes"].shape == tensors4["codes"].shape
    before4 = _objective(
        codebook.decode(
            tensors4["codes"],
            tensors4["group_scales"],
            tensors4["row_scales"],
            4,
            codebook.DEFAULT,
        ),
        w4,
        gram4,
    )
    after4 = _objective(
        codebook.decode(
            refined4["codes"],
            refined4["group_scales"],
            refined4["row_scales"],
            4,
            codebook.DEFAULT,
        ),
        w4,
        gram4,
    )
    assert after4 < before4
    for i in range(2):
        for j in range(2):
            t_ij = {name: val[i, j] for name, val in tensors4.items()}
            single_ij = refine.refine(w4[i, j], t_ij, gram4_mx[i, j], 4, levels4)
            assert single_ij is not None
            assert mx.array_equal(refined4["codes"][i, j], single_ij["codes"])


def test_refine_handles_zero_hessian_and_threads():
    from concurrent.futures import ThreadPoolExecutor

    from omlx_oqel import refine

    rng = np.random.default_rng(1)
    n, k = 8, 32
    w = mx.array((rng.normal(size=(n, k)) * 0.1).astype(np.float32))
    tensors = _build(rng, np.asarray(w), 4)
    zero = mx.zeros((k, k), mx.float32)
    assert refine.refine(w, tensors, zero, 4, codebook.DEFAULT.levels(4)) is None

    def call():
        return refine.refine(
            w,
            tensors,
            (mx.eye(k) * 4).astype(mx.float32),
            4,
            codebook.DEFAULT.levels(4),
        )

    if mx.metal.is_available():
        refine._kernel.cache_clear()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: call(), range(4)))
    assert all(
        result is not None and mx.array_equal(result["codes"], results[0]["codes"])
        for result in results
    )


def test_oqel_format_refine_runs_and_uses_its_own_levels():
    from omlx.formats import EncodeContext

    from omlx_oqel import refine
    from omlx_oqel.format import FORMAT, OQeLFormat

    rng = np.random.default_rng(6)
    for bits in (2, 3, 4):
        w = mx.array((rng.normal(size=(16, 64)) * 0.1).astype(np.float32))
        enc = FORMAT.encode_layer(
            w,
            mx.ones((64,), mx.float32),
            EncodeContext(
                path="model.layers.0.mlp.gate_proj.weight",
                is_switch=False,
                bits=bits,
                group_size=64,
                config={},
            ),
        )
        gram_np = _gram(rng, 64)
        gram = mx.array(gram_np.astype(np.float32))
        refined = FORMAT.refine(w, enc, gram, bits, 64)
        assert refined is not None
        assert refined["codes"].shape == enc["codes"].shape
        assert _objective(FORMAT.decode(refined, bits, 64), w, gram_np) < _objective(
            FORMAT.decode(enc, bits, 64), w, gram_np
        )
    custom = OQeLFormat(codebook.Layout((codebook.Table((-60, -30, 0, 67)),)))
    w = mx.array((rng.normal(size=(16, 32)) * 0.1).astype(np.float32))
    enc = custom.encode_layer(
        w,
        mx.ones((32,), mx.float32),
        EncodeContext(
            path="model.layers.0.mlp.gate_proj.weight",
            is_switch=False,
            bits=2,
            group_size=64,
            config={},
        ),
    )
    gram_np = _gram(rng, 32)
    gram = mx.array(gram_np.astype(np.float32))
    got = custom.refine(w, enc, gram, 2, 64)
    want = refine.refine(w, enc, gram, 2, custom.spec.levels(2))
    default_ref = refine.refine(w, enc, gram, 2, codebook.DEFAULT.levels(2))
    assert got is not None and want is not None and default_ref is not None
    assert _objective(custom.decode(got, 2, 64), w, gram_np) < _objective(
        custom.decode(enc, 2, 64), w, gram_np
    )
    assert mx.array_equal(got["codes"], want["codes"])
    assert not mx.array_equal(got["codes"], default_ref["codes"])


def test_oqel_format_refine_handles_3d_stack():
    from omlx.formats import EncodeContext

    from omlx_oqel.format import FORMAT

    rng = np.random.default_rng(8)
    w3 = mx.array((rng.normal(size=(3, 16, 64)) * 0.1).astype(np.float32))
    enc3 = FORMAT.encode_layer(
        w3,
        mx.ones((64,), mx.float32),
        EncodeContext(
            path="model.layers.0.mlp.switch_mlp.gate_proj.weight",
            is_switch=True,
            bits=4,
            group_size=64,
            config={},
        ),
    )
    gram3 = np.stack([_gram(rng, 64) for _ in range(3)], axis=0)
    gram3_mx = mx.array(gram3.astype(np.float32))
    refined3 = FORMAT.refine(w3, enc3, gram3_mx, 4, 64)
    assert refined3 is not None
    assert refined3["codes"].shape == enc3["codes"].shape
    for e in range(3):
        enc_e = {name: val[e] for name, val in enc3.items()}
        ref_e = {name: val[e] for name, val in refined3.items()}
        assert _objective(FORMAT.decode(ref_e, 4, 64), w3[e], gram3[e]) < _objective(
            FORMAT.decode(enc_e, 4, 64), w3[e], gram3[e]
        )
        single_e = FORMAT.refine(w3[e], enc_e, gram3_mx[e], 4, 64)
        assert single_e is not None
        assert mx.array_equal(refined3["codes"][e], single_e["codes"])


def test_oqel_format_can_refine_and_declines_unsupported():
    from omlx_oqel.format import FORMAT, OQeLFormat

    for bits in (2, 3, 4):
        assert FORMAT.can_refine(64, 16, bits, 64) is True
        assert FORMAT.can_refine(48, 16, bits, 64) is False
        assert FORMAT.can_refine(0, 16, bits, 64) is False
        assert FORMAT.can_refine(64, 12, bits, 64) is False
        assert FORMAT.can_refine(64, 0, bits, 64) is False
    for bits in (5, 6, 8):
        assert FORMAT.can_refine(64, 16, bits, 64) is False
    custom = OQeLFormat(codebook.Layout((codebook.Table((-60, -30, 0, 67)),)))
    assert custom.can_refine(64, 16, 2, 64) is True
    assert custom.can_refine(64, 16, 4, 64) is False
    w = mx.zeros((16, 64), mx.float32)
    tensors = {
        "codes": mx.zeros((16, 16), mx.uint32),
        "group_scales": mx.ones((16, 4), mx.uint8),
        "row_scales": mx.ones((16,), mx.bfloat16),
    }
    assert FORMAT.refine(w, tensors, mx.eye(64), 5, 64) is None
    assert (
        FORMAT.refine(mx.zeros((12, 64), mx.float32), tensors, mx.eye(64), 4, 64)
        is None
    )
