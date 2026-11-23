# SPDX-License-Identifier: Apache-2.0
"""What a checkpoint keeps of a matrix (``layout``) and what it means
(``decode``)."""

import mlx.core as mx
import numpy as np
import pytest
from support import FITTED, reference, tensors

from omlx_oqel import FORMAT, OQeLFormat, codebook

BITS = (2, 3, 4)


@pytest.mark.parametrize("bits", BITS)
def test_the_default_tables_are_the_study_s_as_signed_bytes(bits):
    # Scaled so that the largest in magnitude is 127, zero kept, and rounded:
    # the signed integer tables of docs/codec-study-128.md, section 7.
    fitted = np.array(FITTED[bits])
    unit = 127 / np.abs(fitted).max()
    (table,) = (t for t in codebook.DEFAULT.tables if t.bits == bits)
    assert table.levels == tuple(int(u) for u in np.round(fitted * unit))
    assert (
        table.levels
        == {
            2: (-85, -16, 43, 127),
            3: (-91, -53, -27, -4, 20, 47, 82, 127),
            4: (
                -110,
                -84,
                -66,
                -50,
                -37,
                -25,
                -14,
                -3,
                9,
                21,
                35,
                49,
                65,
                82,
                101,
                127,
            ),
        }[bits]
    )
    assert FORMAT.spec == codebook.DEFAULT
    assert FORMAT.spec.levels(bits) == tuple(float(u) for u in table.levels)


@pytest.mark.parametrize("bits", BITS)
def test_a_level_times_a_scale_byte_is_exact_in_float32(bits):
    # Integers of 8 bits times magnitudes of 6 significant bits.
    levels = np.array(codebook.DEFAULT.levels(bits), dtype=np.float32)
    scales = np.array(codebook.SCALES, dtype=np.float32)
    product = np.multiply.outer(levels, scales)
    assert np.array_equal(
        product.astype(np.float64),
        np.multiply.outer(levels.astype(np.float64), scales.astype(np.float64)),
    )


@pytest.mark.parametrize(
    "levels",
    [
        (0, 1, 2),
        (0, 1, 2, 3, 4),
        (0, 1, 1, 2),
        (0, 2, 1, 3),
        (-129, 0, 1, 2),
        (0, 1, 2, 128),
        (0, 1.0, 2, 3),
        (0, True, 2, 3),
        [0, 1, 2, 3],
    ],
)
def test_a_table_is_4_8_or_16_integers_from_minus_128_to_127_increasing(levels):
    with pytest.raises(ValueError, match="oqel: a table is 4, 8 or 16 integers"):
        codebook.Table(levels)


def test_a_table_s_bits_and_levels():
    assert codebook.Table((-128, 0, 1, 127)).bits == 2
    assert codebook.Table((-2, 9, 60, 61, 62, 63, 64, 65)).bits == 3
    table = codebook.Table((-1, 0, 1, 126))
    assert codebook.Layout(tables=(table,)).levels(2) == (-1.0, 0.0, 1.0, 126.0)
    assert all(type(u) is float for u in codebook.Layout(tables=(table,)).levels(2))


def test_a_layout_has_a_table_for_each_of_its_bit_widths():
    two = codebook.Table((-85, -16, 43, 127))
    with pytest.raises(ValueError, match="oqel: a layout has one table for each"):
        codebook.Layout(tables=(two, two))
    layout = codebook.Layout(tables=(two,))
    assert layout.bits == {2} and codebook.DEFAULT.bits == {2, 3, 4}
    with pytest.raises(ValueError, match="oqel has no codebook of 3 bits"):
        layout.levels(3)


def test_a_format_of_other_tables_lays_out_and_reads_its_own():
    table = codebook.Table((-50, -10, 30, 77))
    other = OQeLFormat(codebook.Layout(tables=(table,)))
    assert other.layout(64, 8, 2, 64) == FORMAT.layout(64, 8, 2, 64)
    assert other.layout(64, 8, 4, 64) is None and FORMAT.layout(64, 8, 4, 64)
    kept = tensors(3, 8, 64, 2)
    assert np.array_equal(
        np.array(other.decode(kept, 2, 64)), reference(kept, 2, fmt=other)
    )
    assert not np.array_equal(
        np.array(other.decode(kept, 2, 64)), np.array(FORMAT.decode(kept, 2, 64))
    )


def test_a_scale_byte_is_an_orientation_and_an_e2m5_magnitude():
    scale = [value * 2**15 for value in codebook.SCALES]
    assert (scale[0x00], scale[0x20], scale[0x30], scale[0x7F]) == (
        0.0,
        2.0,
        3.0,
        15.75,
    )
    # Below 2, sixteenths.
    assert [scale[m] for m in range(32)] == [m / 16 for m in range(32)]
    # Above, 32 to an octave.
    for e in (1, 2, 3):
        octave = [scale[(e << 5) | m] for m in range(32)]
        assert octave == [(1 + m / 32) * 2.0**e for m in range(32)]
    # The orientation bit mirrors, and every byte is a number.
    assert all(scale[0x80 | byte] == -scale[byte] for byte in range(128))
    assert np.signbit(scale[0x80])
    assert all(np.float32(value) == value for value in scale)
    magnitudes = codebook.MAGNITUDES
    assert len(magnitudes) == 127 and list(magnitudes) == sorted(set(magnitudes))


def test_a_scale_byte_is_a_float16_s_sign_and_bits_5_to_11():
    # So a face reads a group's scale with no multiply: the 2^15 that puts
    # the magnitudes from 1/16 to 15.75 is in the row's scale.
    byte = np.arange(256, dtype=np.uint16)
    half = (((byte & 0x80) << 8) | ((byte & 0x7F) << 5)).view(np.float16)
    assert np.array_equal(
        np.array(codebook.SCALES, dtype=np.float64), half.astype(np.float64)
    )
    assert np.array_equal(np.signbit(np.array(codebook.SCALES)), np.signbit(half))


@pytest.mark.parametrize("bits", BITS)
def test_a_matrix_is_kept_as_codes_group_scales_and_row_scales(bits):
    n, k = 16, 96
    assert FORMAT.layout(k, n, bits, 64) == {
        "codes": ((n, k * bits // 32), mx.uint32),
        "group_scales": ((n, k // 16), mx.uint8),
        "row_scales": ((n,), mx.bfloat16),
    }
    # The format has groups of its own: oQ's group size changes nothing.
    assert FORMAT.layout(k, n, bits, 32) == FORMAT.layout(k, n, bits, 128)
    assert set(FORMAT.layout(k, n, bits, 64)) == {"codes", *FORMAT.tensors}


@pytest.mark.parametrize("bits", BITS)
def test_a_matrix_costs_half_a_bit_per_weight_and_16_bits_per_row(bits):
    n, k = 64, 1024
    kept = sum(
        int(np.prod(shape)) * dtype.size * 8
        for shape, dtype in FORMAT.layout(k, n, bits, 64).values()
    )
    assert kept / (n * k) == bits + 0.5 + 16 / k


@pytest.mark.parametrize("bits", [0, 1, 5, 6, 8])
def test_other_bits_are_not_laid_out(bits):
    assert FORMAT.layout(64, 16, bits, 64) is None


@pytest.mark.parametrize("k", [16, 40, 48, 100, 1000])
@pytest.mark.parametrize("bits", BITS)
def test_a_k_that_is_not_whole_words_of_codes_is_not_laid_out(bits, k):
    assert FORMAT.layout(k, 16, bits, 64) is None


@pytest.mark.parametrize("k, n", [(0, 8), (64, 0), (-32, 8), (64, -8), (0, 0)])
@pytest.mark.parametrize("bits", BITS)
def test_an_empty_matrix_is_not_laid_out(bits, k, n):
    assert FORMAT.layout(k, n, bits, 64) is None


@pytest.mark.parametrize("n", [1, 4, 7, 12, 20])
@pytest.mark.parametrize("bits", BITS)
def test_an_n_that_is_not_whole_tiles_of_8_outputs_is_not_laid_out(bits, n):
    # oMLX launches a matrix's rows in tiles of 8 outputs. Another N would
    # be decoded whole at every call: it is left to oQ.
    assert FORMAT.layout(64, n, bits, 64) is None
    assert FORMAT.layout(64, 8 * n, bits, 64) is not None


@pytest.mark.parametrize("k", [32, 96, 512])
@pytest.mark.parametrize("bits", BITS)
def test_decode_reads_each_code_scale_and_row(bits, k):
    kept = tensors(bits, 24, k, bits)
    decoded = FORMAT.decode(kept, bits, 64)
    assert decoded.shape == (24, k) and decoded.dtype == mx.float32
    want = reference(kept, bits)
    assert np.isfinite(want).all() and np.array_equal(np.array(decoded), want)
    # Every code and every scale byte were read.
    assert set(np.array(codebook.codes(kept["codes"], bits)).ravel()) == set(
        range(1 << bits)
    )
    if k >= 512:
        assert set(np.array(kept["group_scales"]).ravel()) == set(range(256))


@pytest.mark.parametrize("bits", BITS)
def test_a_weight_is_its_level_times_the_product_of_its_scales(bits):
    # In float32, the group's scale times the row's, then the level: each
    # product exact (6 significant bits times bfloat16's 8, times a level of
    # 8), so a weight is the three's product in any order.
    kept = tensors(bits, 24, 512, bits)
    level = np.array(FORMAT.spec.levels(bits), dtype=np.float32)[
        np.array(codebook.codes(kept["codes"], bits))
    ]
    group = np.repeat(
        np.array(codebook.SCALES, dtype=np.float32)[np.array(kept["group_scales"])],
        16,
        -1,
    )
    row = np.array(kept["row_scales"].astype(mx.float32))[:, None]
    decoded = np.array(FORMAT.decode(kept, bits, 64))
    exact = level.astype(np.float64) * group.astype(np.float64) * row
    assert np.array_equal(decoded, exact)


@pytest.mark.parametrize("bits", BITS)
def test_decode_takes_a_stack_and_the_matrices_gathered_from_one(bits):
    kept = tensors(7, 8, 64, bits, stack=(5,))
    decoded = FORMAT.decode(kept, bits, 64)
    assert decoded.shape == (5, 8, 64)
    assert np.array_equal(np.array(decoded), reference(kept, bits))
    # As a switch layer gathers them, tensor by tensor.
    indices = mx.array([[4, 0], [2, 4]])
    gathered = {name: tensor[indices] for name, tensor in kept.items()}
    some = FORMAT.decode(gathered, bits, 64)
    assert some.shape == (2, 2, 8, 64)
    assert mx.array_equal(some, decoded[indices])


def test_decode_refuses_bits_it_has_no_table_for():
    kept = tensors(0, 8, 64, 4)
    with pytest.raises(ValueError, match="oqel has no codebook of 5 bits"):
        FORMAT.decode(kept, 5, 64)
