# SPDX-License-Identifier: Apache-2.0
"""A level table fitted to the matrices it codes, then put on the grid."""

import mlx.core as mx
import pytest
from omlx.formats import EncodeContext
from support import FITTED, SAMPLE, cubic, largest_for, sample, weighted_error

from omlx_oqel import OQeLFormat, codebook, fit

BITS = (2, 3, 4)


def _encode(fmt, w, d, bits):
    return fmt.encode_layer(
        w,
        d,
        EncodeContext(
            path="fit", is_switch=w.ndim == 3, bits=bits, group_size=64, config={}
        ),
    )


# The codec study's fit (the weighted Lloyd loop of docs/codec-study.md,
# section 4, run by the study's reference implementation on an M3 Ultra,
# with row scales rounded to bfloat16) over support.py's sample, from the
# prototype's cubic levels, in 8 rounds: the levels, and the integers a
# layout holds of them.
STUDY = {
    2: (
        (
            -1.1248268765454215,
            -0.06823126682539506,
            0.7520574801831857,
            2.084022853549199,
        ),
        (-69, -4, 46, 127),
    ),
    3: (
        (
            -3.49734536098161,
            -1.9924113810649344,
            -0.8647592672338384,
            0.03866865148333413,
            0.8613101845845416,
            1.8736505887311719,
            3.2389570072653835,
            5.078399934715146,
        ),
        (-87, -50, -22, 1, 22, 47, 81, 127),
    ),
    4: (
        (
            -8.9296577032941,
            -6.954952163542258,
            -5.440598106197596,
            -4.069969312663922,
            -2.928035342432907,
            -1.8234572166231648,
            -0.7101930742588509,
            0.10969980263977203,
            0.9799313349828536,
            1.9399618273681027,
            3.066185107025235,
            4.280448123324257,
            5.6446725572739105,
            7.00240692249586,
            8.461008052227642,
            10.511743816000873,
        ),
        (-108, -84, -66, -49, -35, -22, -9, 1, 12, 23, 37, 52, 68, 85, 102, 127),
    ),
}


def _pairs():
    return [sample(name) for name in SAMPLE]


@pytest.mark.parametrize("bits", BITS)
def test_the_fit_is_the_study_s(bits):
    levels = fit.levels(_pairs(), bits, cubic(bits), rounds=8)
    table, integers = STUDY[bits]
    # What a layout holds: the study's levels as signed bytes.
    assert fit.on_grid(levels) == codebook.Table(integers)
    # Each round from the same table is the study's to float32's rounding
    # (2.5e-7). The first, from the cubic's integer levels, meets candidates of
    # exactly equal error, whose sums the two codecs round in their own order:
    # they keep other candidates for a few groups. At 4 bits the slow fit
    # carries that to 0.8% of a level by the eighth round (measured on
    # 2026-11-15 by comparing the two fits round by round).
    assert levels == pytest.approx(table, rel=1e-4 if bits < 4 else 1e-2)


def test_a_level_that_codes_no_weight_keeps_its_place():
    # Rows of one weight, which gives its row the scale 2^5 (exact in
    # bfloat16), kept on the top level of the 4-bit table under the scale
    # 10.5 (the row's own times 1.5 / 15.75 * 15.75 / 10.5): every other
    # level codes nothing.
    start = codebook.DEFAULT.levels(4)
    w = mx.full((8, 64), largest_for(2.0**5, 4))
    levels = fit.levels([(w, mx.ones((64,)))], 4, start, rounds=1)
    assert levels[:-1] == start[:-1]
    assert levels[-1] == pytest.approx(start[-1], rel=1e-5)


def test_inputs_that_never_fired_count_as_the_encoder_counts_them():
    # oQe has no importance for an input its calibration never fired: the
    # encoder floors it at 1e-8, and so does the fit. With none fired, every
    # input counts the same: the fit with equal importance.
    w, d = sample("gaussian")
    unfired = fit.levels([(w, mx.zeros(d.shape))], 2, cubic(2), rounds=2)
    equal = fit.levels([(w, mx.ones(d.shape))], 2, cubic(2), rounds=2)
    assert unfired == pytest.approx(equal, rel=1e-5) and unfired != cubic(2)


def test_a_matrix_of_zeros_counts_for_nothing():
    pairs = _pairs()
    zeros = (mx.zeros((8, 64)), mx.ones((64,)))
    assert fit.levels([*pairs, zeros], 3, cubic(3), rounds=2) == fit.levels(
        pairs, 3, cubic(3), rounds=2
    )


@pytest.mark.parametrize("bits", BITS)
def test_a_fitted_table_keeps_the_matrices_it_was_fitted_to_better(bits):
    pairs = _pairs()

    def error(table):
        tables = tuple(table if t.bits == bits else t for t in codebook.DEFAULT.tables)
        fmt = OQeLFormat(codebook.Layout(tables=tables))
        return sum(
            weighted_error(w, fmt.decode(_encode(fmt, w, d, bits), bits, 64), d)
            for w, d in pairs
        )

    fitted = error(fit.on_grid(fit.levels(pairs, bits, cubic(bits), rounds=8)))
    assert fitted < error(fit.on_grid(cubic(bits)))
    assert fitted < error(codebook.DEFAULT.tables[bits - 2])


def test_a_table_on_the_grid_has_127_for_its_largest_magnitude_and_keeps_zero():
    assert fit.on_grid((-1.0, 0.0, 1.0, 2.0)) == codebook.Table((-64, 0, 64, 127))
    assert fit.on_grid((-2.0, 0.0, 1.0, 1.5)) == codebook.Table((-127, 0, 64, 95))
    # The default tables are the codec study's fit, on the grid.
    for table in codebook.DEFAULT.tables:
        assert fit.on_grid(FITTED[table.bits]) == table


def test_refit_fits_one_width_and_keeps_the_others():
    pairs = _pairs()
    layout = codebook.DEFAULT
    for bits in BITS:
        expected = fit.on_grid(fit.levels(pairs, bits, layout.levels(bits)))
        assert expected.levels != layout.levels(bits)
        refitted = fit.refit(layout, pairs, bits)
        assert [table.bits for table in refitted.tables] == [2, 3, 4]
        assert refitted.tables == tuple(
            expected if table.bits == bits else table for table in layout.tables
        )
