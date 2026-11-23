# SPDX-License-Identifier: Apache-2.0
"""The dot faces, in oMLX's row skeleton (``omlx.formats.testing.dot_rows``),
against the format's own decode.

A row computed through a face and the same row through decode and a matmul
sum the same products in another order, so they agree bit for bit only where
every sum is exact. That is what the exact tests arrange: one input at a
time for every bit width, whole rows of integers at 2 bits. Rows of any
floats are held to the rounding of their sums, and must not change by a bit
with the rows a kernel computes together.
"""

import re
from dataclasses import replace
from fractions import Fraction

import mlx.core as mx
import numpy as np
import pytest
from omlx import formats
from omlx.formats import Dot, EncodeContext, Table, testing
from omlx.formats.linear import FormatLinear, FormatSwitchLinear
from support import bits as float_bits
from support import decoded, face_rows, importance, tensors, weights

import omlx_oqel.face
from omlx_oqel import FORMAT, OQeLFormat, codebook

BITS = (2, 3, 4)

# A lane reads 16 inputs per block of 512 when K is a multiple of 512, else
# 8 per block of 256: each K, and what it has a face walk.
WIDTHS = {
    32: "4 lanes of a last, partial block and nothing else",
    96: "12 lanes of a partial block",
    256: "one whole block, lanes of 8",
    288: "a block, then 4 lanes",
    512: "one whole block, lanes of 16",
    640: "two blocks, then 16 lanes",
    768: "three whole blocks, lanes of 8",
    1024: "two whole blocks, lanes of 16",
}

# The rows a simdgroup computes together, as the skeleton's two packs.
PACKS = [(1, 0), (1, 1), (4, 0), (2, 2), (1, 3), (0, 4), (8, 0)]

# How far a float32 row may be from the exact products of the decoded
# weights, in units of 2^-24 of the sum of the products' magnitudes. The
# roundings of a lane's chain (16), of its blocks, of the lanes' sum (31)
# and of the scales could add up to some 56; the furthest row met is at 1.9
# (M3 Ultra, K from 32 to 4096).
ROUNDINGS = 8


def _encode(fmt, w, d, bits, group=64):
    return fmt.encode_layer(
        w,
        d,
        EncodeContext(
            path="test", is_switch=w.ndim == 3, bits=bits, group_size=group, config={}
        ),
    )


def _layer(bits, n, k, seed=0, stack=(), powers=False):
    """A layer of any codes and scale bytes; its row scales powers of two
    with ``powers``, else of bfloat16's 8 significant bits."""
    kept = tensors(seed, n, k, bits, stack)
    if powers:
        exponents = np.random.RandomState(seed).randint(-6, 7, (*stack, n)) + 15
        kept["row_scales"] = mx.array(2.0**exponents, dtype=mx.bfloat16)
    cls = FormatSwitchLinear if stack else FormatLinear
    return cls("oqel", bits, 64, k, kept)


def _one_input_at_a_time(layer, rows, k):
    """The rows' products with each input alone, a power of two: (rows, k),
    and the powers."""
    powers = mx.array([2.0 ** (j % 7 - 3) for j in range(k)])
    inputs = mx.diag(powers)
    columns = [face_rows(layer, inputs[j], rows) for j in range(k)]
    return mx.stack(columns, axis=1), powers


@pytest.mark.parametrize("bits", BITS)
def test_a_layer_gets_the_face_of_its_bits(bits):
    layer = _layer(bits, 8, 64)
    face = FORMAT.dot(layer, 64, 8)
    expected_key = "oqel_b4p" if bits == 4 else f"oqel_b{bits}"
    expected_tables = (Table("levels", mx.float16, tuple(FORMAT.spec.levels(bits))),)
    assert face == Dot(
        key=expected_key,
        source=face.source,
        type=f"omlx_{expected_key}::Dot",
        tensors=FORMAT.tensors,
        tables=expected_tables,
        vpt=8,
        reads=omlx_oqel.face._READS,
    )
    assert f"namespace omlx_{expected_key} {{" in face.source
    # Exact for any activations: the face computes in float32.
    assert face.dtypes == () and face.exact_for(mx.bfloat16)
    # The face is shared by layers with the same lane width.
    assert FORMAT.dot(_layer(bits, 16, 640, seed=1), 640, 16) is face
    wide = FORMAT.dot(_layer(bits, 16, 1024), 1024, 16)
    assert wide.vpt == 16 and wide is FORMAT.dot(_layer(bits, 8, 512), 512, 8)
    assert FORMAT.dot(_layer(bits, 8, 64, stack=(3,)), 64, 8) is face
    # As a kernel asks for it.
    assert formats.dot(layer, 64, 8) is face
    assert len({FORMAT.dot(_layer(b, 8, 64), 64, 8).source for b in BITS}) == 3


@pytest.mark.parametrize("k", [640, 1024])
@pytest.mark.parametrize("bits", BITS)
def test_staged_inputs_have_the_device_inputs_bits(bits, k):
    layer = _layer(bits, 8, k, seed=bits + k)
    face = FORMAT.dot(layer, k, 8)
    operands = [layer[name] for name in ("codes", *face.tensors)]
    for dtype in (mx.float32, mx.float16, mx.bfloat16):
        x = (weights(k, 1, k)[0] / 256).astype(dtype)
        device = testing.dot_rows(face, operands, x, 8)
        staged = testing.dot_rows(face, operands, x, 8, staged=True)
        assert mx.array_equal(float_bits(staged), float_bits(device))


@pytest.mark.parametrize("k", [640, 1024])
@pytest.mark.parametrize("bits", BITS)
def test_a_decoded_block_applied_to_several_inputs_has_madds_bits(bits, k):
    layer = _layer(bits, 8, k, seed=bits + k)
    face = FORMAT.dot(layer, k, 8)
    operands = [layer[name] for name in ("codes", *face.tensors)]
    for dtype in (mx.float32, mx.float16, mx.bfloat16):
        xs = (weights(k, 3, k) / 256).astype(dtype)
        # Seven outputs exercise the last partial pack; each input is different.
        serial = mx.stack([testing.dot_rows(face, operands, x, 7, (1, 0)) for x in xs])
        assert mx.isfinite(serial).all() and mx.abs(serial).max() > 0
        for unrolled in (False, True):
            shared = testing.shared_rows(
                face, operands, xs, 7, rps=2, unrolled=unrolled
            )
            assert mx.array_equal(float_bits(shared), float_bits(serial))


@pytest.mark.parametrize("bits", BITS)
def test_a_width_s_metal_is_its_own_lines_of_the_source(bits):
    source = FORMAT.dot(_layer(bits, 8, 512), 512, 8).source
    # No comment, no line of another width and no indentation: MLX hashes
    # the source at every launch.
    assert "//" not in source and "\n " not in source
    assert ("units(" in source) == (bits != 3)
    assert ("<< 16" in source) == (bits == 3)
    # Line for line the source as it is written, unindented, or an empty
    # line: a compiler message cites the written lines.
    written, lines = omlx_oqel.face._SOURCE.split("\n"), source.split("\n")
    assert len(lines) == len(written)
    for line, there in zip(lines, written, strict=True):
        filled = ".*".join(map(re.escape, re.split("__[A-Z]+__", there.strip())))
        assert not line or re.fullmatch(filled, line), (line, there)
    assert sum(map(bool, lines)) > 90
    if bits == 4:
        psource = FORMAT.dot(_layer(4, 8, 64), 64, 8).source
        assert "//" not in psource and "\n " not in psource
        assert len(psource.split("\n")) == len(omlx_oqel.face._VPT8_SOURCE.split("\n"))


def test_a_layout_the_faces_do_not_cover_has_none():
    kept = tensors(0, 8, 64, 4)
    assert FORMAT.dot(FormatLinear("oqel", 4, 64, 64, kept), 64, 8) is not None

    def face(bits, k, n, kept):
        layer = FormatLinear("oqel", bits, 64, k, kept)
        assert formats.dot(layer, k, n) is None
        return FORMAT.dot(layer, k, n)

    # Bits without a table, and tensors that are not the layer's bits'.
    assert face(5, 64, 8, kept) is None
    assert face(3, 64, 8, kept) is None
    # A K that is not whole words of codes.
    assert face(4, 48, 8, tensors(0, 8, 48, 4)) is None
    # Another matrix than the one asked for.
    assert face(4, 64, 16, kept) is None and face(4, 128, 8, kept) is None
    # Tensors of other types.
    signed = {**kept, "group_scales": kept["group_scales"].astype(mx.int8)}
    assert face(4, 64, 8, signed) is None
    for dtype in (mx.float16, mx.float32):
        other = {**kept, "row_scales": kept["row_scales"].astype(dtype)}
        assert face(4, 64, 8, other) is None
    # An N that is not whole tiles of 8 outputs, which no launch takes.
    # Under 8 rows, MLX would bind the row scales as constants.
    assert face(4, 32, 4, tensors(0, 4, 32, 4)) is None
    assert face(2, 32, 2, tensors(0, 2, 32, 2)) is None
    assert face(4, 64, 7, tensors(0, 7, 64, 4)) is None
    assert face(4, 64, 12, tensors(0, 12, 64, 4)) is None
    eight = FormatLinear("oqel", 4, 64, 64, tensors(0, 8, 64, 4))
    assert FORMAT.dot(eight, 64, 8) is not None
    # A stack of no matrices: its tensors are empty, and MLX would bind them
    # as constants.
    none = {name: tensor[:0] for name, tensor in tensors(0, 8, 64, 4, (1,)).items()}
    stack = FormatSwitchLinear("oqel", 4, 64, 64, none)
    assert formats.dot(stack, 64, 8) is None and FORMAT.dot(stack, 64, 8) is None


@pytest.mark.parametrize("k", WIDTHS)
@pytest.mark.parametrize("bits", BITS)
def test_each_weight_is_read_where_decode_reads_it(bits, k):
    # A row of one input, a power of two, is one weight scaled: the face's
    # weight is the level times the group's scale, exact, times the row's
    # scale, rounded once; decode's is the level times the product of the two
    # scales. On row scales that are powers of two both are exact: bit for
    # bit the same.
    n = 8
    layer = _layer(bits, n, k, seed=bits * k, powers=True)
    got, powers = _one_input_at_a_time(layer, n, k)
    want = decoded(layer) * powers
    assert mx.isfinite(want).all() and mx.array_equal(got, want)


@pytest.mark.parametrize("k", [96, 640, 1024])
@pytest.mark.parametrize("bits", BITS)
def test_on_any_row_scale_a_weight_is_decode_s_to_two_roundings(bits, k):
    # On row scales of 24 significant bits the face's weight is the exact
    # product rounded once, and decode's is within two roundings of it (the
    # scales' product, then the level times it): they differ by less than
    # 4 * 2^-24 of the weight. A row scale dropped or doubled, or another
    # group scale, is far outside that.
    n = 8
    layer = _layer(bits, n, k, seed=bits * k)
    got, powers = _one_input_at_a_time(layer, n, k)
    want = np.array(decoded(layer) * powers, dtype=np.float64)
    got = np.array(got, dtype=np.float64)
    assert np.isfinite(want).all() and np.count_nonzero(want) > want.size // 2
    assert (np.abs(got - want) <= 2.0**-22 * np.abs(want)).all()


@pytest.mark.parametrize("bits", BITS)
def test_a_stack_s_rows_follow_one_another(bits):
    experts, n, k = 3, 8, 96
    layer = _layer(bits, n, k, seed=bits, stack=(experts,), powers=True)
    rows = experts * n
    got, powers = _one_input_at_a_time(layer, rows, k)
    assert mx.array_equal(got, decoded(layer).reshape(rows, k) * powers)


@pytest.mark.parametrize("k", WIDTHS)
@pytest.mark.parametrize("bits", BITS)
def test_rows_are_decode_s_products_whatever_rows_they_are_computed_with(bits, k):
    n = 16
    layer = _layer(bits, n, k, seed=bits + k)
    x = mx.array(np.random.RandomState(k).standard_normal(k).astype(np.float32))
    rows = [np.array(face_rows(layer, x, packs=packs)) for packs in PACKS]
    # A row is a function of the row and the input: not of the launch.
    for other in rows[1:]:
        assert np.array_equal(other.view(np.uint32), rows[0].view(np.uint32))
    w, xs = np.array(decoded(layer), dtype=np.float64), np.array(x, dtype=np.float64)
    off = np.abs(rows[0] - w @ xs) / (np.abs(w) @ np.abs(xs))
    assert off.max() <= ROUNDINGS * 2.0**-24


def _float32(q):
    """The fraction ``q`` rounded to the nearest float32, ties to even."""
    if q == 0:
        return q
    size = abs(q)
    exponent = size.numerator.bit_length() - size.denominator.bit_length() - 24
    while size >= Fraction(2) ** (exponent + 24):
        exponent += 1
    while size < Fraction(2) ** (exponent + 23):
        exponent -= 1
    rounded = round(size / Fraction(2) ** exponent) * Fraction(2) ** exponent
    return rounded if q > 0 else -rounded


def _fma(a, b, c):
    return _float32(a * b + c)


@pytest.mark.parametrize(
    "k, lane",
    [(512, 1), (1024, 31), (640, 1), (640, 15), (640, 17), (768, 17), (96, 11)],
)
@pytest.mark.parametrize("bits", BITS)
def test_a_lane_s_arithmetic_is_the_stated_one(bits, k, lane):
    # Inputs in one lane alone, in each of its blocks: the other lanes add
    # zeros, so the row is that lane's arithmetic, whatever the order in
    # which a GPU sums its lanes. A lane is 16 inputs of each block of 512
    # when K is a multiple of 512, and 8 of each block of 256 otherwise.
    n = 8
    per_lane = 16 if k % 512 == 0 else 8
    starts = range(lane * per_lane, k, 32 * per_lane)
    layer = _layer(bits, n, k, seed=bits + k + lane)
    x = np.zeros(k, dtype=np.float32)
    rng = np.random.RandomState(lane)
    for start in starts:
        x[start : start + per_lane] = rng.standard_normal(per_lane)
    got = face_rows(layer, mx.array(x))

    codes = np.array(codebook.codes(layer["codes"], bits))
    scales, row_scales = np.array(layer["group_scales"]), np.array(
        layer["row_scales"].astype(mx.float32)
    )
    level = [Fraction(value) for value in FORMAT.spec.levels(bits)]
    want = []
    for row in range(n):
        acc = Fraction(0)
        for start in starts:
            # The codes against the inputs, in code order: one fma chain.
            dot = Fraction(0)
            for i in range(start, start + per_lane):
                dot = _fma(Fraction(float(x[i])), level[codes[row, i]], dot)
            # Then the group's scale, into the lane's sum over its blocks.
            scale = Fraction(codebook.SCALES[scales[row, start // 16]])
            acc = _fma(scale, dot, acc)
        want.append(float(_float32(acc * Fraction(float(row_scales[row])))))
    assert np.array_equal(np.array(got), np.array(want, dtype=np.float32))
    assert np.count_nonzero(want) >= n - 1


def test_the_3_bit_chain_masks_no_bit_it_does_not_read():
    # The chain reads 24 bits of a word of 8 codes: nothing masks the rest.
    source = FORMAT.dot(_layer(3, 8, 512), 512, 8).source
    assert "a | (b << 16)" in source and "0xFFu" not in source


@pytest.mark.parametrize("bits", BITS)
def test_a_face_declares_its_layout_s_table_and_checks_nothing_of_it(bits):
    # A table is checked once, where the layout is made (codebook.Table), and
    # declared as data: oMLX stages it, and the Metal reads its member, so
    # the face's source carries no level values.
    face = FORMAT.dot(_layer(bits, 8, 512), 512, 8)
    levels = tuple(FORMAT.spec.levels(bits))
    want = [("levels", mx.float16, levels)]
    assert [(t.name, t.dtype, tuple(t.values)) for t in face.tables] == want
    assert f"omlx_table<half, {len(levels)}> levels;" in face.source
    assert "LEVELS" not in face.source
    if bits == 4:
        pface = FORMAT.dot(_layer(4, 8, 256), 256, 8)
        assert [(t.name, t.dtype, tuple(t.values)) for t in pface.tables] == want
        assert "omlx_table<half, 16> levels;" in pface.source
        assert "LEVELS" not in pface.source


@pytest.mark.parametrize(
    "broken, said",
    [
        (
            ("constant constexpr int BITS = 4;", "constant constexpr int BITS = 5;"),
            "oqel: codes are 2, 3 or 4 bits",
        ),
        (
            ("K % 512 == 0 ? 16 : 8;", "K % 512 == 0 ? 32 : 8;"),
            "oqel dot face: a lane reads 8 or 16 inputs per block",
        ),
        (
            (
                "constant constexpr int GROUP = 16;",
                "constant constexpr int GROUP = 24;",
            ),
            "oqel dot face: a lane's inputs of a block lie in one group, under one "
            "scale",
        ),
    ],
    ids=["bits", "lane", "group"],
)
def test_the_metal_states_its_own_rules_in_words(broken, said):
    layer = _layer(4, 8, 512)
    face = FORMAT.dot(layer, 512, 8)
    old, new = broken
    assert face.source.count(old) == 1
    other = replace(
        face, key=f"oqel_b4_{len(said)}", source=face.source.replace(old, new)
    )
    operands = [layer[name] for name in ("codes", *face.tensors)]
    with pytest.raises(RuntimeError) as failure:
        mx.eval(testing.dot_rows(other, operands, mx.ones((512,)), 8))
    assert said in " ".join(str(failure.value).split())


def _exact(bits, k, n=16):
    """A layer whose rows against ``_inputs(k)`` have exact sums: levels
    that are integers of 7 bits, scales of 1/2, 1 and 2, row scales of 1/2,
    1 and 2. With inputs of -2 to 2 every partial sum is a multiple of 1/4
    under 2^20, exact in float32 in any order."""
    rng = np.random.RandomState(k)
    kept = tensors(k, n, k, bits)
    powers = rng.choice([0x08, 0x10, 0x20], kept["group_scales"].shape)
    signs = rng.randint(0, 2, kept["group_scales"].shape) << 7
    kept["group_scales"] = mx.array((powers | signs).astype(np.uint8))
    kept["row_scales"] = mx.array(
        2.0 ** (rng.randint(-1, 2, n) + 15), dtype=mx.bfloat16
    )
    return FormatLinear("oqel", bits, 64, k, kept)


def _inputs(k):
    return mx.array(np.random.RandomState(k + 1).randint(-2, 3, k).astype(np.float32))


@pytest.mark.parametrize("k", [96, 640, 1024])
@pytest.mark.parametrize("bits", BITS)
def test_rows_of_exact_sums_are_decode_then_matmul(bits, k):
    layer, x = _exact(bits, k), _inputs(k)
    want = decoded(layer) @ x
    assert mx.abs(want).max() > 0
    for packs in PACKS:
        assert mx.array_equal(face_rows(layer, x, packs=packs), want)


def test_a_format_of_other_tables_has_faces_of_its_own_levels():
    # Its face is keyed by its tables and computes with them; the default
    # format's face, compiled first, is another.
    table = codebook.Table((-50, -10, 30, 77))
    other = OQeLFormat(codebook.Layout(tables=(table,)))
    layer, x = _exact(2, 640), _inputs(640)
    default = face_rows(layer, x)
    face = other.dot(layer, 640, 16)
    assert re.fullmatch("oqel_b2t[0-9a-f]{8}", face.key) and face != FORMAT.dot(
        layer, 640, 16
    )
    (declared,) = face.tables
    assert tuple(declared.values) == (-50.0, -10.0, 30.0, 77.0)
    assert "omlx_table<half, 4> levels;" in face.source
    want = decoded(layer, fmt=other) @ x
    for packs in PACKS:
        rows = face_rows(layer, x, packs=packs, fmt=other)
        assert mx.array_equal(rows, want) and not mx.array_equal(rows, default)


def test_a_format_of_other_4bit_table_has_vpt8_face_of_its_own_levels():
    # Its 4-bit vpt=8 face is keyed by its table and stages its own 16 half levels.
    table = codebook.Table(
        (
            -120,
            -104,
            -88,
            -72,
            -56,
            -40,
            -24,
            -8,
            8,
            24,
            40,
            56,
            72,
            88,
            104,
            120,
        )
    )
    other = OQeLFormat(codebook.Layout(tables=(table,)))
    layer, x = _exact(4, 640), _inputs(640)
    default = face_rows(layer, x)
    face = other.dot(layer, 640, 16)
    assert re.fullmatch("oqel_b4pt[0-9a-f]{8}", face.key)
    assert face != FORMAT.dot(layer, 640, 16)
    (declared,) = face.tables
    assert declared == Table("levels", mx.float16, tuple(other.spec.levels(4)))
    assert "omlx_table<half, 16> levels;" in face.source
    want = decoded(layer, fmt=other) @ x
    for packs in PACKS:
        rows = face_rows(layer, x, packs=packs, fmt=other)
        assert mx.array_equal(rows, want) and not mx.array_equal(rows, default)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("k", [96, 640, 1024])
@pytest.mark.parametrize("bits", BITS)
def test_rows_of_other_activations_are_the_float32_rows_rounded(bits, k, dtype):
    n = 16
    kept = _encode(FORMAT, weights(k, n, k), importance(bits, k), bits, 64)
    layer = FormatLinear("oqel", bits, 64, k, kept)
    x = np.random.RandomState(bits).standard_normal(k).astype(np.float32)
    x = mx.array(x).astype(dtype)
    got = face_rows(layer, x, packs=(2, 2))
    exact = face_rows(layer, x.astype(mx.float32), packs=(2, 2))
    assert got.dtype == dtype and mx.isfinite(exact).all()
    assert mx.array_equal(got.view(mx.uint16), exact.astype(dtype).view(mx.uint16))


def test_a_k_the_face_does_not_cover_fails_to_compile_in_words():
    for k, template in (
        (512, omlx_oqel.face._SOURCE),
        (64, omlx_oqel.face._VPT8_SOURCE),
    ):
        face = FORMAT.dot(_layer(4, 8, k), k, 8)
        kept = tensors(0, 8, 48, 4)
        operands = [kept[name] for name in ("codes", *face.tensors)]
        with pytest.raises(RuntimeError) as failure:
            mx.eval(testing.dot_rows(face, operands, mx.ones((48,)), 8))
        message = " ".join(str(failure.value).split())
        assert (
            "oqel dot face: K must be whole 32-bit words of codes; OQeLFormat.dot "
            "gives a K its face"
        ) in message
        # The line it cites is the rule's, as face.py has it.
        cited = int(re.search(rf"<quant format {face.key}>:(\d+):", message).group(1))
        assert template.split("\n")[cited - 1 :][:2] == [
            "    static_assert(",
            "        K % 32 == 0,",
        ]


@pytest.mark.parametrize("bits", [3, 4])
def test_the_metal_states_the_revision_it_is_written_for(bits):
    layer = _layer(bits, 8, 64)
    face = FORMAT.dot(layer, 64, 8)
    stated = "static constant constexpr int CONTRACT = 1;"
    assert face.source.count(stated) == 1 and FORMAT.contract == 1
    # The Metal of revision 1 under another number says so.
    later = replace(
        face,
        key=f"oqel_b{bits}_later",
        source=face.source.replace(stated, stated.replace("1", "2")),
    )
    operands = [layer[name] for name in ("codes", *face.tensors)]
    with pytest.raises(RuntimeError) as failure:
        mx.eval(testing.dot_rows(later, operands, mx.ones((64,)), 8))
    message = " ".join(str(failure.value).split())
    assert (
        "oqel dot face: this Metal is written for revision 1 of oMLX's format "
        "contract"
    ) in message


@pytest.mark.parametrize(("bits", "k"), [(2, 64), (3, 64), (4, 64), (4, 512)])
def test_zero_and_negative_row_scales_match_decode(bits, k):
    """A row scale of zero or below rounds and signs like decode's: the row
    vanishes or flips; nothing takes its magnitude."""
    base = _exact(bits, k, n=8)
    kept = {name: base[name] for name in ("codes", *FORMAT.tensors)}
    values = (0.0, -0.0, -0.5, -1.0, -2.0, 0.5, 1.0, 2.0)
    kept["row_scales"] = mx.array(
        [value * 2.0**15 for value in values], dtype=mx.bfloat16
    )
    layer = FormatLinear("oqel", bits, 64, k, kept)
    x = _inputs(k)
    rows = face_rows(layer, x)
    want = decoded(layer) @ x
    assert mx.array_equal(rows, want)
    assert rows[0].item() == 0.0
    assert mx.array_equal(mx.sign(rows[2:5]), mx.sign(want[2:5]))


def test_vpt8_face_reads_table_through_operator_brackets():
    """The 4-bit vpt=8 face reads its 16-entry half table through operator[]
    and unpacks all eight codes from one aligned uint32_t word."""
    pface = FORMAT.dot(_layer(4, 8, 64), 64, 8)
    assert ".at" not in pface.source
    assert "omlx_table<half, 16> levels;" in pface.source
    assert "const device uint32_t* q;" in pface.source


def test_vpt8_face_refuses_k_multiple_of_512():
    """The 4-bit vpt=8 face serves widths with K % 512 != 0: a multiple of 512
    would size the lane's buffers for 16 inputs and read past them."""
    pface = FORMAT.dot(_layer(4, 8, 64), 64, 8)
    kept = tensors(0, 8, 512, 4)
    operands = [kept[name] for name in ("codes", *pface.tensors)]
    with pytest.raises(RuntimeError) as failure:
        mx.eval(testing.dot_rows(pface, operands, mx.ones((512,)), 8))
    assert "vpt=8 face serves vpt=8 widths" in str(failure.value)


def test_half_level_tables_are_bit_exact_on_all_geometries():
    """Level tables are staged in float16 (exact for all [-128, 127] codebook
    levels) across every bit width and lane geometry, including 4-bit vpt=8
    (32 bytes instead of the replaced 1024-byte pair table)."""
    for bits in (2, 3, 4):
        f8 = FORMAT.dot(_layer(bits, 8, 64), 64, 8)
        f16 = FORMAT.dot(_layer(bits, 8, 512), 512, 8)
        want = (Table("levels", mx.float16, tuple(FORMAT.spec.levels(bits))),)
        assert f8.tables == want
        assert f16.tables == want
    # All 256 byte pairs in one matrix of powers of two, row scales 2^15: every
    # nibble pair decoded from the 32-bit word is decode's product.
    codes = mx.array(np.arange(256, dtype=np.uint8).view(np.uint32).reshape(8, 8))
    kept = tensors(0, 8, 64, 4)
    kept["codes"] = codes
    kept["row_scales"] = mx.full((8,), 2.0**15, dtype=mx.bfloat16)
    layer = FormatLinear("oqel", 4, 64, 64, kept)
    got, powers = _one_input_at_a_time(layer, 8, 64)
    assert mx.array_equal(float_bits(got), float_bits(decoded(layer) * powers))
    # Decoded-block shared path matches madd bit for bit on both 4-bit geometries.
    for k in (640, 1024):
        layer = _layer(4, 8, k, seed=77 + k)
        face = FORMAT.dot(layer, k, 8)
        operands = [layer[name] for name in ("codes", *face.tensors)]
        xs = (weights(k, 3, k) / 256).astype(mx.bfloat16)
        serial = mx.stack([testing.dot_rows(face, operands, x, 8, (1, 0)) for x in xs])
        shared = testing.shared_rows(face, operands, xs, 8, rps=2, unrolled=True)
        assert mx.array_equal(float_bits(shared), float_bits(serial))


def test_4bit_vpt8_uses_16_entry_half_table_and_u32_load():
    """4-bit vpt=8 faces (e.g. down_proj K=640) stage the 32 B 16-entry half
    level table instead of the 1024 B 256-entry pair table and read packed
    codes as 32-bit words without byte-pointer loads."""
    from omlx.formats import kernels

    face = FORMAT.dot(_layer(4, 8, 640), 640, 8)
    levels4 = tuple(FORMAT.spec.levels(4))
    assert face.tables == (Table("levels", mx.float16, levels4),)
    assert kernels.table_bytes(face) == 32
    assert "omlx_table<half, 16> levels;" in face.source
    assert "half w[VPT];" in face.source
    assert "omlx_table<uint32_t, 256>" not in face.source
    assert "(const device uint8_t*)r.q" not in face.source
    assert not hasattr(omlx_oqel.face, "_pair_values")


def test_vpt8_metal_states_group_rule_in_words():
    """The 4-bit vpt=8 Metal face rejects GROUP not divisible by VPT."""
    layer = _layer(4, 8, 64)
    face = FORMAT.dot(layer, 64, 8)
    old = "constant constexpr int GROUP = 16;"
    new = "constant constexpr int GROUP = 12;"
    assert face.source.count(old) == 1
    other = replace(
        face, key="oqel_b4p_bad_group", source=face.source.replace(old, new)
    )
    operands = [layer[name] for name in ("codes", *face.tensors)]
    with pytest.raises(RuntimeError) as failure:
        mx.eval(testing.dot_rows(other, operands, mx.ones((64,)), 8))
    said = "oqel dot face: a lane's inputs of a block lie in one group, under one scale"
    assert said in " ".join(str(failure.value).split())


@pytest.mark.parametrize("k", [32, 64, 96, 256, 288, 320, 640, 768])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_4bit_vpt8_c2_fp32_ref_all_widths_and_dtypes(k, dtype):
    """Every 4-bit vpt=8 width and activation dtype satisfies C2 against the
    float32 decoded reference, matches shared_rows bit for bit, and stages
    the 32 B 16-entry half table."""
    from omlx.formats import kernels

    n = 16
    layer = _layer(4, n, k, seed=200 + k)
    face = FORMAT.dot(layer, k, n)
    assert kernels.table_bytes(face) == 32
    operands = [layer[name] for name in ("codes", *face.tensors)]
    rng = np.random.RandomState(300 + k)
    x = mx.array((rng.standard_normal(k) / 256.0).astype(np.float32)).astype(dtype)
    w_dec = decoded(layer).astype(mx.float32)
    ref_f32 = (w_dec @ x.astype(mx.float32)).astype(mx.float32)
    ref_cast = ref_f32.astype(dtype).astype(mx.float32)
    got = testing.dot_rows(face, operands, x, n, (4, 0))
    # Bitwise parity against the generic _SOURCE code-order fma chain (identical
    # arithmetic to the replaced pair face) across float32, bfloat16, float16.
    generic_ref = Dot(
        key="oqel_b4_generic_vpt8_ref",
        source=omlx_oqel.face._lines(4)
        .replace("__KEY__", "oqel_b4_generic_vpt8_ref")
        .replace("__BITS__", "4")
        .replace("__GROUP__", str(codebook.GROUP))
        .replace("__COUNT__", "16")
        .replace("__CONTRACT__", str(omlx_oqel.face.CONTRACT)),
        type="omlx_oqel_b4_generic_vpt8_ref::Dot",
        tensors=FORMAT.tensors,
        tables=face.tables,
        vpt=8,
        reads=omlx_oqel.face._READS,
    )
    ref_face = testing.dot_rows(generic_ref, operands, x, n, (4, 0))
    mx.eval(ref_f32, ref_cast, got, ref_face)
    assert mx.isfinite(ref_cast).all() and mx.isfinite(got).all()
    assert mx.array_equal(float_bits(got), float_bits(ref_face))
    ref_np = np.array(ref_f32, dtype=np.float64)
    cast_np = np.array(ref_cast, dtype=np.float64)
    got_np = np.array(got.astype(mx.float32), dtype=np.float64)
    denom = max(float(np.linalg.norm(ref_np)), 1e-30)
    rl2_got = float(np.linalg.norm(got_np - ref_np) / denom)
    rl2_cast = float(np.linalg.norm(cast_np - ref_np) / denom)
    assert np.isfinite(rl2_got) and np.isfinite(rl2_cast)
    assert rl2_got <= 1.05 * rl2_cast + 1e-6
    xs = mx.array((rng.standard_normal((3, k)) / 256.0).astype(np.float32)).astype(
        dtype
    )
    serial = mx.stack(
        [testing.dot_rows(face, operands, xs[i], n, (1, 0)) for i in range(3)]
    )
    shared = testing.shared_rows(face, operands, xs, n, rps=2, unrolled=True)
    mx.eval(serial, shared)
    assert mx.isfinite(serial).all()
    assert mx.array_equal(float_bits(shared), float_bits(serial))
