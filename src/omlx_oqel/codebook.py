# SPDX-License-Identifier: Apache-2.0
"""The oQeL codebook: what a matrix's three tensors mean.

    w[r, k] = levels[code[r, k]] * (scale(scales[r, k // 16]) * row_scales[r])

in float32: the product of the two scales first, then the level.

A weight is a 2-, 3- or 4-bit code into a table of levels. Each group of 16
weights has a scale byte: an orientation bit, which picks the mirrored table
for a group whose largest weight is negative, and an E2M5 magnitude, a
float16's bits. Each row has a bfloat16 scale, which places the group scales
of the row in the magnitudes' range.

A table is fitted by weighted Lloyd to the matrices it codes, then held as
integers of the signed byte's range, -128 to 127, one per code, increasing:
scaled so that its largest level in magnitude is 127, zero kept, and
rounded (the scales take the unit). A checkpoint has a table for each bit
width: its layout's. The default layout's are the codec study's, fitted
to Qwen3.8 Flash-Next's routed experts (docs/codec-study.md, sections 4 and
9; docs/codec-study-128.md, section 7).

Tensors of one (n, k) matrix:

    weight      uint32  (n, k * bits / 32)  each row's codes, a little-endian
                                            bitstream
    scales      uint8   (n, k / 16)         a scale byte per group
    row_scales  bfloat16 (n,)               a scale per row

That is bits + 0.5 + 16 / k bits per weight: 16 bits per row more than MLX's
affine quantization at the same bits in groups of 64.
"""

import hashlib
from dataclasses import dataclass

import mlx.core as mx

GROUP = 16
# The revision of the layout this package reads and writes: what the
# tensors, the scale byte and a table mean. A checkpoint's record holds it.
REVISION = 1
# What a scale byte is (``_scale``), as a record states it.
SCALE = "float16(((byte & 0x80) << 8) | ((byte & 0x7F) << 5))"


@dataclass(frozen=True)
class Table:
    """The levels of one bit width, in code order: ``levels[q]`` for the
    code q."""

    levels: tuple[int, ...]

    def __post_init__(self):
        v = self.levels
        if (
            type(v) is not tuple
            or len(v) not in (4, 8, 16)
            or not all(type(u) is int and -128 <= u <= 127 for u in v)
            or any(b <= a for a, b in zip(v, v[1:], strict=False))
        ):
            raise ValueError(
                "oqel: a table is 4, 8 or 16 integers from -128 to 127, "
                f"increasing, not {v!r}"
            )

    @property
    def bits(self) -> int:
        return len(self.levels).bit_length() - 1

    @property
    def name(self) -> str:
        """Its name in a record: a layout has one table for each bit width."""
        return f"{self.bits}-bit"

    def record(self) -> dict:
        return {"bits": self.bits, "levels": list(self.levels)}

    @classmethod
    def read(cls, record) -> "Table":
        levels = record["levels"]
        if not isinstance(levels, list) or not all(type(u) is int for u in levels):
            raise ValueError(f"oqel: a table's levels are integers, not {levels!r}")
        return cls(tuple(levels))


# The codec study's tables (docs/codec-study.md, section 4): weighted Lloyd
# over Qwen3.8 Flash-Next's routed experts, with the E2M5 byte, scaled so
# that the top level is 127 and rounded (docs/codec-study-128.md, section 7).
FLASH_NEXT = (
    Table((-85, -16, 43, 127)),
    Table((-91, -53, -27, -4, 20, 47, 82, 127)),
    Table((-110, -84, -66, -50, -37, -25, -14, -3, 9, 21, 35, 49, 65, 82, 101, 127)),
)


@dataclass(frozen=True)
class Layout:
    """What a checkpoint's tensors mean beyond their bits: a level table for
    each bit width. A checkpoint is written and read in one layout: the one
    the format object that writes or reads it carries (``OQeLFormat.spec``)."""

    tables: tuple[Table, ...] = FLASH_NEXT

    def __post_init__(self):
        if len({table.bits for table in self.tables}) != len(self.tables):
            raise ValueError("oqel: a layout has one table for each bit width")

    @property
    def bits(self) -> frozenset[int]:
        """The bit widths it has a table for."""
        return frozenset(table.bits for table in self.tables)

    def levels(self, bits: int) -> tuple[float, ...]:
        """The levels of ``bits``-bit codes, in code order."""
        for table in self.tables:
            if table.bits == bits:
                return tuple(float(u) for u in table.levels)
        raise ValueError(f"oqel has no codebook of {bits} bits")

    def record(self) -> dict:
        """The layout as a checkpoint's record keeps it, in JSON's types
        only: its revision, its group size and scale byte, its tables by
        name, and the table each bit width takes by default (in revision 1,
        every matrix of a width takes it)."""
        return {
            "revision": REVISION,
            "group_size": GROUP,
            "scale": SCALE,
            "tables": {table.name: table.record() for table in self.tables},
            "default": {str(table.bits): table.name for table in self.tables},
        }

    @classmethod
    def read(cls, record) -> "Layout":
        """The layout a checkpoint's ``record`` holds; a ValueError, in words,
        for a record of another revision, or that is not one, or that this
        package would not write itself."""
        if not isinstance(record, dict) or not record:
            raise ValueError(
                "oqel: this checkpoint keeps no record of its layout (written "
                "before oqel kept one): quantize it again"
            )
        revision = record.get("revision")
        if type(revision) is not int or revision != REVISION:
            raise ValueError(
                f"oqel: this checkpoint is written in layout revision "
                f"{revision!r}; this omlx-oqel reads revision {REVISION}"
            )
        if record.get("group_size") != GROUP or record.get("scale") != SCALE:
            raise ValueError(
                f"oqel: this checkpoint's groups are of {record.get('group_size')!r} "
                f"weights under the scale byte {record.get('scale')!r}; revision "
                f"{REVISION}'s are of {GROUP} under {SCALE!r}"
            )
        try:
            tables = sorted(
                (Table.read(table) for table in record["tables"].values()),
                key=lambda table: table.bits,
            )
            layout = cls(tables=tuple(tables))
        except (KeyError, TypeError, AttributeError, IndexError) as error:
            raise ValueError(f"oqel: a layout record is malformed: {error!r}") from None
        if layout.record() != record:
            raise ValueError(
                "oqel: a layout record is malformed: it differs from the record "
                "of the layout it holds"
            )
        return layout

    @property
    def tag(self) -> str:
        """What a face's key adds for this layout: nothing for the default,
        else a digest of its tables."""
        if self.tables == FLASH_NEXT:
            return ""
        return "t" + hashlib.sha1(repr(self.tables).encode()).hexdigest()[:8]


DEFAULT = Layout()


def _scale(byte: int) -> float:
    """A scale byte's value: the float16 whose sign is bit 7 (the
    orientation) and whose bits 5 to 11 are bits 0 to 6, the others clear.
    Bits 5 and 6 are an exponent e and bits 0 to 4 a mantissa m: the
    magnitude is m / 16 when e is 0, else (1 + m / 32) * 2^e, times 2^-15
    (float16's subnormals and its three lowest octaves). Of the 127
    magnitudes, from 2^-19 to 15.75 * 2^-15, the three upper octaves have 32
    each; below them they are evenly spaced. Byte 0 is the zero scale. The
    2^-15 is the row scale's to carry: a face reads the byte as a float16
    and multiplies by nothing more."""
    sign = -1.0 if byte & 0x80 else 1.0
    exponent, mantissa = (byte >> 5) & 0x3, byte & 0x1F
    if exponent == 0:
        return sign * mantissa / 16 * 2.0**-15
    return sign * (1 + mantissa / 32) * 2.0 ** (exponent - 15)


SCALES = tuple(_scale(byte) for byte in range(256))
# The scales a byte can give a group, in byte order from byte 1 (byte 0 is
# the zero scale): increasing.
MAGNITUDES = SCALES[1:0x80]


def codes(weight: mx.array, bits: int) -> mx.array:
    """The codes of ``weight``'s bitstreams, (..., k * bits / 32) uint32, as
    (..., k) uint32."""
    stream = weight.view(mx.uint8).astype(mx.uint32)
    last = stream.shape[-1] - 1
    offset = mx.arange(stream.shape[-1] * 8 // bits, dtype=mx.uint32) * bits
    low = mx.take(stream, offset // 8, axis=-1)
    high = mx.take(stream, mx.minimum(offset // 8 + 1, last), axis=-1)
    return ((low | (high << 8)) >> (offset % 8)) & ((1 << bits) - 1)


def pack_codes(codes: mx.array, bits: int) -> mx.array:
    """The little-endian uint32 bitstream of (..., k) uint32 codes.

    The inverse of :func:`codes`; ``k`` is a positive multiple of 32 (so
    ``k * bits`` is a whole number of 32-bit words for every width), matching
    the encoder's byte stream (the codes of a group are packed in order, low
    bits first)."""
    if bits not in (2, 3, 4):
        raise ValueError(f"pack_codes: {bits} bits has no packing")
    k = int(codes.shape[-1])
    if k <= 0 or k % 32:
        raise ValueError(f"pack_codes: {k} codes of {bits} bits are not whole words")
    if codes.size == 0:
        return mx.zeros((*codes.shape[:-1], k * bits // 32), dtype=mx.uint32)
    stream = k * bits // 8
    out = mx.zeros((*codes.shape[:-1], stream), dtype=mx.uint32)
    offset = mx.arange(k, dtype=mx.uint32) * bits
    byte = offset // 8
    shift = offset % 8
    out = out.at[..., byte].add((codes << shift) & 0xFF)
    if bits == 3:
        carry = shift + bits > 8
        high = mx.where(carry, codes >> (8 - shift), mx.zeros_like(codes))
        target = mx.where(carry, byte + mx.array(1, mx.uint32), mx.zeros_like(byte))
        out = out.at[..., target].add(high)
    return out.astype(mx.uint8).view(mx.uint32)


def decode(
    weight: mx.array,
    scales: mx.array,
    row_scales: mx.array,
    bits: int,
    layout: Layout,
) -> mx.array:
    """The float32 weights, (..., n, k), of the tensors of one matrix or of
    several, in ``layout``: the level times the product of the group's scale
    and the row's."""
    level = mx.array(layout.levels(bits), dtype=mx.float32)[codes(weight, bits)]
    group = mx.array(SCALES, dtype=mx.float32)[scales]
    scale = mx.repeat(group, GROUP, axis=-1) * mx.expand_dims(row_scales, -1)
    return level * scale
