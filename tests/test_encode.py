# SPDX-License-Identifier: Apache-2.0
"""The codec's fit: ``encode`` chooses each group's scale and codes for the
least importance-weighted error, and ``decode`` gives the weights back."""

import mlx.core as mx
import numpy as np
import pytest
from omlx.formats import EncodeContext
from support import (
    SAMPLE,
    importance,
    largest_for,
    sample,
    tailed,
    top_level,
    weighted_error,
    weights,
)

from omlx_oqel import FORMAT, OQeLFormat, codebook, encoder

BITS = (2, 3, 4)

# The importance-weighted error of the codec study's own reference search
# (docs/codec-study.md, section 2) on support.py's fixed sample: every
# scale the byte holds in the window, row scales with headroom 1.5, the
# default tables as signed bytes (docs/codec-study-128.md, section 7), the
# E2M5 byte, row scales rounded to bfloat16. Computed on an M3 Ultra with
# the study's reference implementation, which is not part of this package.
STUDY = {
    ("gaussian", 2): 0.07304540098975017,
    ("gaussian", 3): 0.016419234805730296,
    ("gaussian", 4): 0.00358978107785326,
    ("tailed", 2): 0.10103820123617507,
    ("tailed", 3): 0.019356746943389302,
    ("tailed", 4): 0.004985795674702165,
    ("stack", 2): 0.0717945622389823,
    ("stack", 3): 0.016104948328496908,
    ("stack", 4): 0.0034948545941350566,
}
# A ceiling on the squared error of a group kept under a scale of exponent
# 0, over its squared weights.
SMALL = {2: 0.3, 3: 0.1, 4: 0.05}


def _same(a, b):
    return a.keys() == b.keys() and all(
        (a[name].shape, a[name].dtype) == (b[name].shape, b[name].dtype)
        and mx.array_equal(a[name], b[name])
        for name in a
    )


def _encode(fmt, w, d, bits, group=64):
    return fmt.encode_layer(
        w,
        d,
        EncodeContext(
            path="model.layers.0.mlp.gate_proj.weight",
            is_switch=w.ndim == 3,
            bits=bits,
            group_size=group,
            config={},
        ),
    )


def _decoded(kept, bits):
    return FORMAT.decode(kept, bits, 64)


def test_the_format_writes_through_the_only_encode_layer_hook():
    """Rule 26: oQ calls encode_layer, and the plugin has no encode fallback."""
    w = weights(1, 8, 64)
    d = importance(4, 64)
    ctx = EncodeContext(
        path="model.layers.0.mlp.gate_proj.weight",
        is_switch=False,
        bits=4,
        group_size=64,
        config={},
    )
    kept = FORMAT.encode_layer(w, d, ctx)
    assert kept is not None
    assert set(kept) == {"codes", "group_scales", "row_scales"}
    assert "encode" not in OQeLFormat.__dict__
    assert not hasattr(FORMAT, "encode")


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("name", SAMPLE)
def test_encode_gives_the_tensors_the_layout_states(name, bits):
    w, d = sample(name)
    *stack, n, k = w.shape
    kept = _encode(FORMAT, w, d, bits, 64)
    assert {name: (t.shape, t.dtype) for name, t in kept.items()} == {
        name: ((*stack, *shape), dtype)
        for name, (shape, dtype) in FORMAT.layout(k, n, bits, 64).items()
    }


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("name", SAMPLE)
def test_the_error_is_the_study_s(name, bits):
    w, d = sample(name)
    fitted = weighted_error(w, _decoded(_encode(FORMAT, w, d, bits, 64), bits), d)
    assert fitted == pytest.approx(STUDY[name, bits], rel=0.0001)
    # The importance is what the fit minimizes: without it, the same
    # weights are kept worse where it counts.
    equal = _encode(FORMAT, w, mx.ones(d.shape), bits, 64)
    assert fitted < weighted_error(w, _decoded(equal, bits), d)


def _best_of_the_window(v, d, row_scale, bits):
    """The least error of a group's candidates, in float64: the zero scale,
    and each scale of the byte in the group's window in both orientations,
    each weight on its nearest level."""
    levels = np.array(FORMAT.spec.levels(bits))
    mids = (levels[1:] + levels[:-1]) / 2
    grid = np.array(codebook.MAGNITUDES)
    low, high = encoder.WINDOW[bits]
    base = np.abs(v).max() / (top_level(bits) * row_scale)
    inside = grid[(grid >= low * base) & (grid <= high * base)]
    errors = [(d * v**2).sum()]
    for scale in np.concatenate([inside, -inside]) * row_scale:
        kept = scale * levels[np.searchsorted(mids, v / scale)]
        errors.append((d * (v - kept) ** 2).sum())
    return min(errors)


@pytest.mark.parametrize("bits", BITS)
def test_a_group_s_scale_is_the_best_its_window_holds(bits):
    # The codec study's windows: each holds the best scale of every group of
    # its sample of Flash-Next's experts.
    assert encoder.WINDOW == {2: (0.3, 2.2), 3: (0.45, 2.5), 4: (0.65, 2.6)}
    w, d = tailed(19, 8, 128), importance(20, 128)
    kept = _encode(FORMAT, w, d, bits, 64)
    v = np.array(w, dtype=np.float64)
    dv = np.maximum(np.array(d, dtype=np.float64), 1e-8)
    back = np.array(_decoded(kept, bits), dtype=np.float64)
    row_scales = np.array(kept["row_scales"].astype(mx.float32), dtype=np.float64)
    group = codebook.GROUP
    for r in range(8):
        for at in range(0, 128, group):
            span = slice(at, at + group)
            ours = (dv[span] * (v[r, span] - back[r, span]) ** 2).sum()
            best = _best_of_the_window(v[r, span], dv[span], row_scales[r], bits)
            assert ours <= best * (1 + 1e-5), (r, at)


def test_more_bits_keep_the_weights_better():
    w, d = weights(3, 32, 256), importance(4, 256)
    errors = [
        weighted_error(w, _decoded(_encode(FORMAT, w, d, bits, 64), bits), d)
        for bits in BITS
    ]
    assert errors[0] > 3 * errors[1] > 9 * errors[2] > 0


@pytest.mark.parametrize("bits", BITS)
def test_a_stack_s_matrices_are_encoded_each_by_itself(bits):
    w, own = weights(5, 4, 8, 96), importance(6, 4, 96)
    kept = _encode(FORMAT, w, own, bits, 64)
    for e in range(4):
        alone = _encode(FORMAT, w[e], own[e], bits, 64)
        assert _same(alone, {name: tensor[e] for name, tensor in kept.items()})
    # One importance for all of a stack's matrices.
    shared = _encode(FORMAT, w, own[0], bits, 64)
    for e in range(4):
        alone = _encode(FORMAT, w[e], own[0], bits, 64)
        assert _same(alone, {name: tensor[e] for name, tensor in shared.items()})
    assert not _same(shared, kept)


@pytest.mark.parametrize("bits", BITS)
def test_a_row_is_encoded_the_same_in_any_launch(bits):
    # One Metal thread per group, 256 to a threadgroup. The reference is a
    # launch of whole threadgroups: 128 rows of 34 groups.
    w, d = weights(17, 128, 544), importance(18, 544)
    whole = _encode(FORMAT, w, d, bits, 64)
    # 8 of the rows are 272 groups: a threadgroup, and 16 threads of a
    # second one.
    some = _encode(FORMAT, w[:8], d, bits, 64)
    assert _same(some, {name: tensor[:8] for name, tensor in whole.items()})
    # Fewer than 8 rows, which the format does not lay out and the encoder
    # takes: MLX binds their row scales as constants, not as a buffer.
    few = encoder.encode(w[:5], d, bits, FORMAT.spec.levels(bits))
    assert _same(few, {name: tensor[:5] for name, tensor in whole.items()})


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_the_source_s_floats_are_read_as_they_are(dtype):
    w, d = weights(7, 16, 128).astype(dtype), importance(8, 128)
    kept = _encode(FORMAT, w, d, 4, 64)
    assert _same(kept, _encode(FORMAT, w.astype(mx.float32), d, 4, 64))


def test_the_encoder_makes_no_float32_copy_of_a_matrix():
    # A row's largest weight is found in the source's floats, then widened:
    # beside a bfloat16 matrix the encoder holds its absolute values (as
    # large) and its tensors (smaller), 1.28 times the matrix; with a float32
    # copy it held 2.28 times. Memory is counted once the GPU has finished.
    w = mx.random.normal((2048, 4096), key=mx.random.key(0)).astype(mx.bfloat16)
    d = mx.ones((4096,))
    mx.eval(w, d)
    mx.synchronize()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    mx.eval(_encode(FORMAT, w, d, 4, 64))
    mx.synchronize()
    assert mx.get_peak_memory() - before < 1.5 * w.nbytes


@pytest.mark.parametrize("bits", BITS)
def test_a_row_s_scale_leaves_headroom_above_its_largest_weight(bits):
    w, d = weights(9, 32, 256), importance(10, 256)
    kept = _encode(FORMAT, w, d, bits, 64)
    top = top_level(bits)
    largest = np.abs(np.array(w)).max(axis=-1)
    # The largest weight on the top level at 1 / 1.5 of the top scale,
    # 15.75 * 2^-15: the row's scale carries the 2^15.
    assert encoder.HEADROOM == 1.5
    row_scales = np.array(kept["row_scales"].astype(mx.float32))
    # Rounded to bfloat16: within half of its unit in the last place, 2^-8.
    assert kept["row_scales"].dtype == mx.bfloat16
    assert np.allclose(row_scales, 1.5 * largest / (top * 15.75) * 2**15, rtol=2**-8)
    # Every group's scale lies in its window.
    scales = np.array(kept["group_scales"])
    low, high = encoder.WINDOW[bits]
    amax = np.abs(np.array(w)).reshape(32, -1, codebook.GROUP).max(axis=-1)
    chosen = np.array(codebook.SCALES)[scales & 0x7F] * top / amax
    assert (chosen * row_scales[:, None] >= low * (1 - 1e-6)).all()
    assert (chosen * row_scales[:, None] <= high * (1 + 1e-6)).all()


# On a row of scale 2^5, a group's scale is a magnitude (from 1/16 to 15.75)
# times 2^-15 times 2^5: a level times a power of two times ROW is a weight,
# exact in float32.
ROW = 2.0**-10
ROW_SCALE = ROW * 2**15


def test_a_format_of_other_tables_encodes_on_its_own_levels():
    # Its codes are read best under its own table, not under the default's.
    other = OQeLFormat(codebook.Layout(tables=(codebook.Table((-60, -30, 0, 67)),)))
    w, d = weights(5, 16, 128), importance(6, 128)
    kept = _encode(other, w, d, 2, 64)
    own = weighted_error(w, other.decode(kept, 2, 64), d)
    assert own < 0.2 and own < weighted_error(w, FORMAT.decode(kept, 2, 64), d)


def test_the_top_level_is_the_table_s_largest_in_magnitude():
    # A table whose largest level in magnitude is its first, -70: the row
    # scales and the windows are taken from it.
    table = codebook.Table((-70, -10, 0, 10))
    assert table.levels == (-70.0, -10.0, 0.0, 10.0)
    other = OQeLFormat(codebook.Layout(tables=(table,)))
    w, d = weights(9, 32, 256), importance(10, 256)
    kept = _encode(other, w, d, 2, 64)
    largest = np.abs(np.array(w)).max(axis=-1)
    row_scales = np.array(kept["row_scales"].astype(mx.float32))
    assert np.allclose(row_scales, 1.5 * largest / (70 * 15.75) * 2**15, rtol=2**-8)
    scales = np.array(kept["group_scales"]) & 0x7F
    low, high = encoder.WINDOW[2]
    amax = np.abs(np.array(w)).reshape(32, -1, 16).max(axis=-1)
    chosen = np.array(codebook.SCALES)[scales] * 70 * row_scales[:, None] / amax
    tried = scales > 0
    assert tried.mean() > 0.9
    assert (chosen[tried] >= low * (1 - 1e-6)).all()
    assert (chosen[tried] <= high * (1 + 1e-6)).all()


@pytest.mark.parametrize("bits", BITS)
def test_a_group_whose_largest_weight_is_negative_takes_the_mirrored_table(bits):
    # A group of levels times the scale 2 and the row's: every code once
    # or more, the top level first. It is kept exactly under the scale 2,
    # and by no candidate tried before it: under a smaller scale the first
    # weight needs a level above the top one, and in the mirrored table every
    # level is smaller in magnitude than the top one. Its negation is kept
    # exactly by the mirrored table under the same scale, which is the
    # first candidate that keeps it exactly.
    levels = np.array(FORMAT.spec.levels(bits), dtype=np.float32)
    assert -levels[0] < levels[-1]
    two = codebook.MAGNITUDES.index(2.0**-14) + 1
    group = levels[[(len(levels) - 1 - i) % len(levels) for i in range(16)]]
    w = np.zeros((8, 64), dtype=np.float32)
    w[:, :16] = group * np.float32(2 * ROW)
    w[:, 16:32] = -w[:, :16]
    w[:, -1] = largest_for(ROW_SCALE, bits)
    kept = _encode(FORMAT, mx.array(w), mx.ones((64,)), bits, 64)
    assert (np.array(kept["row_scales"].astype(mx.float32)) == ROW_SCALE).all()
    scales = np.array(kept["group_scales"])
    assert (scales[:, 0] == two).all() and (scales[:, 1] == two | 0x80).all()
    codes = np.array(codebook.codes(kept["codes"], bits))
    assert np.array_equal(codes[:, :16], codes[:, 16:32])
    decoded = np.array(_decoded(kept, bits))
    assert np.array_equal(decoded[:, :32], w[:, :32])


@pytest.mark.parametrize("bits", BITS)
def test_of_candidates_with_the_same_error_the_first_tried_is_kept(bits):
    # Two weights a and -a alone in a group, under equal importance. Under a
    # scale s, a weighs on the error what -a weighs under -s, and the reverse:
    # the two orientations of every scale have the same error. In a row of
    # scale ROW_SCALE, with weights that are multiples of ROW / 16, every error is
    # exact, whatever the order of its sum: the orientations tie to the bit.
    # The one tried first is kept: the sign bit clear, wherever the two
    # weights are in the group.
    a = (35 * ROW * 2.0 ** np.arange(-3, 5)).astype(np.float32)
    w = np.zeros((8, 64), dtype=np.float32)
    w[:, 0], w[:, 1] = a, -a
    w[:, 17], w[:, 30] = -a, a
    w[:, -1] = largest_for(ROW_SCALE, bits)
    kept = _encode(FORMAT, mx.array(w), mx.ones((64,)), bits, 64)
    assert (np.array(kept["row_scales"].astype(mx.float32)) == ROW_SCALE).all()
    scales = np.array(kept["group_scales"])[:, :2]
    assert (scales & 0x7F).all() and not (scales & 0x80).any()
    # Both groups keep a as the same level, and -a as the same level.
    decoded = np.array(_decoded(kept, bits))
    assert np.array_equal(decoded[:, 0], decoded[:, 30])
    assert np.array_equal(decoded[:, 1], decoded[:, 17])


def _row_of(group):
    """8 rows of the 4-bit ``group`` (times ROW), then zeros, then the
    largest weight that gives the row the scale ROW_SCALE."""
    w = np.zeros((8, 64), dtype=np.float32)
    w[:, :16] = np.array(group, dtype=np.float32) * np.float32(ROW)
    w[:, -1] = largest_for(ROW_SCALE, 4)
    return w


def test_of_scales_with_the_same_error_the_lower_byte_is_kept():
    # At 4 bits, 11/16 (byte 0x0B) times level -84 is 14/16 (byte 0x0E)
    # times -66: two candidates keep this group exactly, and no other in its
    # window does (11/16 to 18/16). The lower byte is tried first.
    assert FORMAT.spec.levels(4)[1:3] == (-84.0, -66.0)
    assert (codebook.SCALES[0x0B], codebook.SCALES[0x0E]) == (
        11 / 16 * 2**-15,
        14 / 16 * 2**-15,
    )
    w = _row_of([-84 * 11 / 16] * 16)
    kept = _encode(FORMAT, mx.array(w), mx.ones((64,)), 4, 64)
    assert (np.array(kept["group_scales"])[:, 0] == 0x0B).all()
    assert (np.array(codebook.codes(kept["codes"], 4))[:, :16] == 1).all()
    assert np.array_equal(np.array(_decoded(kept, 4))[:, :16], w[:, :16])


def test_a_weight_halfway_between_two_levels_takes_the_lower():
    # Under the scale 1 (byte 0x10), a weight of importance 10^6 on the top
    # level, which no other scale keeps exactly, and the 15 midpoints of the
    # 4-bit table: each is as far from the level below as from the one
    # above, and takes the one below.
    levels = np.array(FORMAT.spec.levels(4))
    w = _row_of([levels[-1], *((levels[1:] + levels[:-1]) / 2)])
    d = np.ones(64, dtype=np.float32)
    d[0] = 1e6
    kept = _encode(FORMAT, mx.array(w), mx.array(d), 4, 64)
    assert (np.array(kept["group_scales"])[:, 0] == 0x10).all()
    codes = np.array(codebook.codes(kept["codes"], 4))
    assert (codes[:, 0] == 15).all()
    assert (codes[:, 1:16] == np.arange(15)).all()


@pytest.mark.parametrize("bits", BITS)
def test_zeros_are_kept_as_zeros(bits):
    w = np.array(weights(12, 8, 64))
    w[2] = 0.0
    w[5, 16:32] = 0.0
    kept = _encode(FORMAT, mx.array(w), importance(13, 64), bits, 64)
    decoded = np.array(_decoded(kept, bits))
    assert np.isfinite(decoded).all()
    assert not decoded[2].any() and not decoded[5, 16:32].any()
    assert decoded[5, :16].any() and decoded[3].any()
    # A row of zeros still has a scale above zero: nothing divides by it.
    assert (np.array(kept["row_scales"].astype(mx.float32)) > 0).all()


@pytest.mark.parametrize("bits", BITS)
def test_a_group_far_below_its_row_s_largest_weight(bits):
    # A row's scale is set by its largest weight, here 1000. A group some
    # 50 times smaller takes a scale of exponent 0 (the byte's sixteenths),
    # and one too small for the smallest of those is kept as zeros.
    rng = np.random.RandomState(bits)
    w = rng.standard_normal((8, 64)).astype(np.float32)
    w[:, 0] = 1000.0
    signs = rng.choice([-1.0, 1.0], (8, 16))
    w[:, 16:32] = 20 * rng.uniform(0.5, 1.0, (8, 16)) * signs
    w[:, 32:48] *= 1e-6
    kept = _encode(FORMAT, mx.array(w), mx.ones((64,)), bits, 64)
    scales = np.array(kept["group_scales"])
    codes = np.array(codebook.codes(kept["codes"], bits))
    decoded = np.array(_decoded(kept, bits))
    small = scales[:, 1] & 0x7F
    assert ((small >= 1) & (small < 0x20)).all()
    off = decoded[:, 16:32] - w[:, 16:32]
    assert (off**2).sum() < SMALL[bits] * (w[:, 16:32] ** 2).sum()
    # No scale, and no code either: the group is stored as zeros.
    assert not scales[:, 2].any() and not codes[:, 32:48].any()
    assert not decoded[:, 32:48].any()


def test_a_scale_in_the_top_tenth_of_a_group_s_window_is_tried():
    # A 4-bit table whose level 28 is 2.43 times below its top level, 68 (the
    # default tables have no such pair): 16 weights on it under the scale 2
    # are kept exactly by that scale, which lies in the top tenth of their
    # window (2.34 to 2.6 times their own), and by no smaller one.
    levels = (-59, -45, -35, -27, -20, -13, -7, -1, 5, 12, 19, 28, 35, 44, 54, 68)
    other = OQeLFormat(codebook.Layout(tables=(codebook.Table(levels),)))
    assert 0.9 * encoder.WINDOW[4][1] < 68 / 28 < encoder.WINDOW[4][1]
    w = np.zeros((8, 64), dtype=np.float32)
    w[:, :16] = 28 * 2 * ROW
    w[:, -1] = largest_for(ROW_SCALE, 4, other)
    kept = _encode(other, mx.array(w), mx.ones((64,)), 4, 64)
    assert (
        np.array(kept["group_scales"])[:, 0] == codebook.MAGNITUDES.index(2.0**-14) + 1
    ).all()
    assert np.array_equal(np.array(other.decode(kept, 4, 64))[:, :16], w[:, :16])


@pytest.mark.parametrize("bits", BITS)
def test_a_group_whose_window_lies_below_every_scale_takes_the_smallest(bits):
    # The group's scale over 3: its window (at most 2.6 times that) holds no
    # scale of the byte. The smallest scale is tried all the same, in either
    # orientation, and keeps the group better than zeros do.
    top = top_level(bits)
    w = np.zeros((8, 64), dtype=np.float32)
    w[:, :16] = codebook.MAGNITUDES[0] * top * ROW_SCALE / 3 * np.linspace(1.0, 0.5, 16)
    w[:, -1] = largest_for(ROW_SCALE, bits)
    kept = _encode(FORMAT, mx.array(w), mx.ones((64,)), bits, 64)
    assert (np.array(kept["group_scales"])[:, 0] & 0x7F == 1).all()


@pytest.mark.parametrize("bits", BITS)
def test_an_input_that_never_fired_still_gets_a_code(bits):
    # oQe measures no importance for an input the calibration never fired.
    w, ones = weights(14, 8, 64), mx.ones((64,))
    unfired = _decoded(_encode(FORMAT, w, mx.zeros((64,)), bits, 64), bits)
    equal = _decoded(_encode(FORMAT, w, ones, bits, 64), bits)
    # Every input then counts the same, as with an importance of ones.
    assert weighted_error(w, unfired, ones) == pytest.approx(
        weighted_error(w, equal, ones), rel=1e-3
    )


def test_encode_is_a_function_of_its_matrix():
    w, d = weights(15, 16, 128), importance(16, 128)
    assert _same(_encode(FORMAT, w, d, 3, 64), _encode(FORMAT, w, d, 3, 64))
    # oQ's group size is not the format's.
    assert _same(_encode(FORMAT, w, d, 3, 64), _encode(FORMAT, w, d, 3, 128))


@pytest.mark.parametrize(
    "levels",
    [
        (-1.0, 0.0, 1.0),
        (-1.0, 0.0, 1.0, 2.0, 3.0),
        (-1.0, 1.0, 0.0, 2.0),
        (0.0, 0.0, 1.0, 2.0),
    ],
)
def test_the_encoder_takes_one_increasing_level_for_each_code(levels):
    # Its search of the nearest level is a binary search of the midpoints.
    w, d = weights(0, 8, 64), mx.ones((64,))
    with pytest.raises(ValueError, match="oqel encoder: 2-bit codes take 4 increasing"):
        encoder.encode(w, d, 2, levels)


def test_the_encoder_s_metal_states_that_a_group_s_codes_are_whole_bytes(
    monkeypatch,
):
    # The encoder's Metal takes the group's size from the codebook, as the
    # faces do. A size that its packing does not hold is said so in words.
    encoder._kernel.cache_clear()
    monkeypatch.setattr(codebook, "GROUP", 4)
    try:
        kept = encoder.encode(
            weights(0, 8, 64), mx.ones((64,)), 3, FORMAT.spec.levels(3)
        )
        with pytest.raises(RuntimeError) as failure:
            mx.eval(kept)
    finally:
        encoder._kernel.cache_clear()
    said = "oqel encoder: a group's codes are whole bytes"
    assert said in " ".join(str(failure.value).split())


@pytest.mark.parametrize("bits", [1, 5, 6, 8])
def test_other_bits_are_left_to_oq(bits):
    assert _encode(FORMAT, weights(0, 8, 64), mx.ones((64,)), bits, 64) is None


def test_a_k_that_is_not_whole_words_of_codes_is_left_to_oq():
    assert _encode(FORMAT, weights(0, 8, 48), mx.ones((48,)), 4, 64) is None
    assert _encode(FORMAT, weights(0, 2, 8, 80), mx.ones((2, 80)), 4, 64) is None


def test_an_empty_matrix_or_stack_is_left_to_oq():
    assert _encode(FORMAT, mx.zeros((0, 64)), mx.ones((64,)), 4, 64) is None
    assert _encode(FORMAT, mx.zeros((3, 0, 64)), mx.ones((3, 64)), 4, 64) is None
    assert _encode(FORMAT, mx.zeros((0, 8, 64)), mx.ones((0, 64)), 4, 64) is None
    assert _encode(FORMAT, mx.zeros((0, 8, 64)), mx.ones((64,)), 4, 64) is None


def test_a_non_matrix_tensor_is_left_to_oq():
    assert _encode(FORMAT, mx.ones((64,)), mx.ones((64,)), 4, 64) is None
    assert _encode(FORMAT, mx.array(1.0), mx.ones((1,)), 4, 64) is None


def test_an_n_that_is_not_whole_tiles_of_8_outputs_is_left_to_oq():
    assert _encode(FORMAT, weights(0, 12, 64), mx.ones((64,)), 4, 64) is None
    assert _encode(FORMAT, weights(0, 2, 4, 64), mx.ones((2, 64)), 4, 64) is None
