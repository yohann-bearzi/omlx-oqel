# SPDX-License-Identifier: Apache-2.0
"""The oQeL dot face for each layout, bit width and lane geometry (revision 1
of oMLX's format contract).

A row's product with the inputs x, in every kernel:

    lane l, block b:  dot  = the fma chain of x[i] * level(code[i]), in code
                             order, over the lane's VPT inputs of the block
                      acc  = fma(scale(group's byte), dot, acc)
    row:              simd_sum(acc) * row_scale

A lane reads 16 inputs per block (one group) when K is a multiple of 512,
and 8 (half a group) otherwise: the walk of MLX's own quantized mat-vec,
whose last, partial block then has lanes of 8.
"""

from functools import cache

import mlx.core as mx
from omlx.formats import (
    ApplyRead,
    AuxType,
    Dot,
    DotReads,
    LoadRead,
    MaddRead,
    Table,
    Tile,
    TileReads,
    TypeParam,
    WeightRead,
)

from . import codebook

# The read members the face declares: oMLX emits these signatures into the
# ``__OMLX_READ_<SLOT>__`` slots in the Metal below.
_READS = DotReads(
    load=LoadRead(input=TypeParam("XP"), returns=AuxType("Aux"), params=("x", "xt")),
    madd=MaddRead(aux=AuxType("Aux"), params=("acc", "r", "xt", "")),
    apply=ApplyRead(
        aux=AuxType("Aux"),
        params=("acc", "d", "xt", ""),
        wrap=True,
        wrap_indent="",
    ),
)
_TILE_READS = TileReads(weight=WeightRead(params=("p", "codes", "i")))

# The revision of oMLX's format contract that the Metal below is written
# for. OQeLFormat states the same one.
CONTRACT = 1

# The Metal of every bit width. The lines from "//? <widths>" to the next
# "//?" are those widths' alone.
_SOURCE = r"""
namespace omlx___KEY__ {
using namespace metal;

constant constexpr int BITS = __BITS__;
constant constexpr int GROUP = __GROUP__;
static_assert(BITS == 2 || BITS == 3 || BITS == 4, "oqel: codes are 2, 3 or 4 bits");

// A group's scale is a half: the byte's orientation bit is its sign, and
// its 2 bits of exponent and 5 of mantissa are the low bits of half's
// exponent and the top of its mantissa. Adding 7 times the orientation bit
// carries it from bit 7 to bit 10, which the shift puts on half's sign
// (measured faster than masking the two parts apart).
METAL_FUNC float group_scale(uint byte) {
  return float(as_type<half>(ushort((byte + (byte & 0x80u) * 7u) << 5)));
}

// Emit levels in code order. The one-row path accumulates each level
// immediately; shared rows keep the levels for all of their inputs.
template <int START, typename Tab, typename W, typename Out, int... I>
METAL_FUNC void unpack(Tab levels, omlx_ints<I...>, W word, thread Out& out) {
  (out.template level<START + I>(
       levels[(word >> (BITS * I)) & W((1u << BITS) - 1u)]),
   ...);
}

// A lane's run of N codes is BITS * N / 8 bytes. Four-bit runs read 16-bit
// halves so the nibble shifts stay in 16-bit ALU; two-bit runs read 32-bit
// words (16 codes) or 16-bit halves (8 codes); three-bit runs read 16-bit
// halves (16 codes) or bytes (8 codes).
template <int N>
struct Run {
  static_assert(
      N == 8 || N == 16,
      "oqel dot face: a lane reads 8 or 16 inputs per block");
  static_assert(
      GROUP % N == 0,
      "oqel dot face: a lane's inputs of a block lie in one group, under one scale");
  static constant constexpr int BYTES = BITS * N / 8;
  using unit = metal::conditional_t<
      BITS == 4,
      uint16_t,
      metal::conditional_t<
          BYTES % 4 == 0,
          uint32_t,
          metal::conditional_t<BYTES % 2 == 0, uint16_t, uint8_t>>>;
  static constant constexpr int UNITS = BYTES / int(sizeof(unit));
//? 2 4
  // A unit is whole codes.
  static constant constexpr int PER = N / UNITS;

  template <typename Tab, typename Out, int... U>
  static METAL_FUNC void units(
      Tab levels, omlx_ints<U...>, const device unit* p, thread Out& out) {
    (unpack<PER * U>(levels, omlx_iota<PER>(), p[U], out), ...);
  }
//?

  template <typename Tab, typename Out>
  static METAL_FUNC void read(Tab levels, const device unit* p, thread Out& out) {
//? 3
    if constexpr (N == 16) {
      // Three halves are two words of 8 codes.
      const uint a = p[0], b = p[1], c = p[2];
      // Each unpack reads the low 24 bits: eight codes of three bits.
      unpack<0>(levels, omlx_iota<8>(), a | (b << 16), out);
      unpack<8>(levels, omlx_iota<8>(), (b >> 8) | (c << 8), out);
    } else {
      const uint word = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
      unpack<0>(levels, omlx_iota<8>(), word, out);
    }
//? 2 4
    units(levels, omlx_iota<UNITS>(), p, out);
//?
  }
};

struct Dot {
  static constant constexpr int CONTRACT = __CONTRACT__;
  static_assert(
      CONTRACT == 1,
      "oqel dot face: this Metal is written for revision 1 of oMLX's format contract");
  const device uint8_t* codes;
  const device uint8_t* group_scales;
  const device bfloat16_t* row_scales;
  omlx_table<half, __COUNT__> levels;

  template <int K>
  struct Lanes {
    static_assert(
        K % 32 == 0,
        "oqel dot face: K must be whole 32-bit words of codes; OQeLFormat.dot gives "
        "a K its face");
    static constant constexpr int VPT = K % 512 == 0 ? 16 : 8;
    static constant constexpr int BLOCK = 32 * VPT;
    using U = typename Run<VPT>::unit;
    static constant constexpr int ROW_UNITS = K * BITS / 8 / int(sizeof(U));
    static constant constexpr int ROW_GROUPS = K / GROUP;

    const device U* q;
    const device uint8_t* s;
    const device bfloat16_t* rs;
    omlx_table<half, __COUNT__> lv;

    Lanes(Dot m, size_t row, uint lane)
        : q((const device U*)m.codes + row * ROW_UNITS + lane * Run<VPT>::UNITS),
          s(m.group_scales + row * ROW_GROUPS + lane * VPT / GROUP),
          rs(m.row_scales + row),
          lv(m.levels) {}

    struct Row {
      const device U* q;
      const device uint8_t* s;
      omlx_table<half, __COUNT__> lv;
    };
    Row row(int r) const {
      return {q + r * ROW_UNITS, s + r * ROW_GROUPS, lv};
    }
    void step() {
      q += 32 * Run<VPT>::UNITS;
      s += BLOCK / GROUP;
    }

    template <typename XP, int... I>
    static METAL_FUNC void copy(omlx_ints<I...>, XP x, thread float* xt) {
      ((xt[I] = float(x[I])), ...);
    }

    struct Aux {};
    __OMLX_READ_LOAD__ {
      copy(omlx_iota<VPT>(), x, xt);
      return {};
    }

    struct Decoded {
      half w[VPT];
      float scale;

      template <int I>
      METAL_FUNC void level(half value) { w[I] = value; }
    };
    static Decoded decode(Row r) {
      Decoded d;
      Run<VPT>::read(r.lv, r.q, d);
      d.scale = group_scale(*r.s);
      return d;
    }
    template <int... I>
    static METAL_FUNC float dot(omlx_ints<I...>, thread const Decoded& d,
                                thread const float* xt) {
      float sum = 0.0f;
      ((sum = metal::fma(xt[I], float(d.w[I]), sum)), ...);
      return sum;
    }
    __OMLX_READ_APPLY__ {
      return metal::fma(d.scale, dot(omlx_iota<VPT>(), d, xt), acc);
    }
    struct Chain {
      thread const float* xt;
      float sum;

      template <int I>
      METAL_FUNC void level(half value) { sum = metal::fma(xt[I], float(value), sum); }
    };
    __OMLX_READ_MADD__ {
      const float scale = group_scale(*r.s);
      Chain chain{xt, 0.0f};
      Run<VPT>::read(r.lv, r.q, chain);
      return metal::fma(scale, chain.sum, acc);
    }
    float finish(int r, float sum) const { return sum * float(rs[r]); }
  };
};
}
"""

# Four-bit vpt=8 face (e.g., down_proj K=640): stages the 16-entry float16
# level table (32 bytes, avoiding the 1024-byte 256-entry pair table's
# threadgroup bank contention across 11 simdgroups in window_down) and reads
# all eight 4-bit codes in one aligned 32-bit word while preserving the exact
# code-order float32 fma chain (bitwise identical to the replaced pair face).
_VPT8_SOURCE = r"""
namespace omlx___KEY__ {
using namespace metal;

constant constexpr int GROUP = __GROUP__;

METAL_FUNC float group_scale(uint byte) {
  return float(as_type<half>(ushort((byte + (byte & 0x80u) * 7u) << 5)));
}

struct Dot {
  static constant constexpr int CONTRACT = __CONTRACT__;
  static_assert(
      CONTRACT == 1,
      "oqel dot face: this Metal is written for revision 1 of oMLX's format contract");
  const device uint8_t* codes;
  const device uint8_t* group_scales;
  const device bfloat16_t* row_scales;
  omlx_table<half, 16> levels;

  template <int K>
  struct Lanes {
    static_assert(
        K % 32 == 0,
        "oqel dot face: K must be whole 32-bit words of codes; OQeLFormat.dot gives "
        "a K its face");
    static_assert(
        K % 512 != 0,
        "oqel dot face: vpt=8 face serves vpt=8 widths (K not a multiple of 512)");
    static constant constexpr int VPT = 8;
    static_assert(
        GROUP % VPT == 0,
        "oqel dot face: a lane's inputs of a block lie in one group, under one scale");
    static constant constexpr int BLOCK = 32 * VPT;
    static constant constexpr int UNITS = 1;
    static constant constexpr int ROW_UNITS = K / 8;
    static constant constexpr int ROW_GROUPS = K / GROUP;

    const device uint32_t* q;
    const device uint8_t* s;
    const device bfloat16_t* rs;
    omlx_table<half, 16> lv;

    Lanes(Dot m, size_t row, uint lane)
        : q((const device uint32_t*)m.codes + row * ROW_UNITS + lane * UNITS),
          s(m.group_scales + row * ROW_GROUPS + lane * VPT / GROUP),
          rs(m.row_scales + row),
          lv(m.levels) {}

    struct Row {
      const device uint32_t* q;
      const device uint8_t* s;
      omlx_table<half, 16> lv;
    };
    Row row(int r) const {
      return {q + r * ROW_UNITS, s + r * ROW_GROUPS, lv};
    }
    void step() {
      q += 32 * UNITS;
      s += BLOCK / GROUP;
    }

    template <typename XP, int... I>
    static METAL_FUNC void copy(omlx_ints<I...>, XP x, thread float* xt) {
      ((xt[I] = float(x[I])), ...);
    }

    struct Aux {};
    __OMLX_READ_LOAD__ {
      copy(omlx_iota<VPT>(), x, xt);
      return {};
    }

    struct Decoded {
      half w[VPT];
      float scale;
    };
    template <int... I>
    static METAL_FUNC void decode_word(
        omlx_ints<I...>, omlx_table<half, 16> lv, uint w, thread Decoded& d) {
      ((d.w[I] = lv[(w >> (4 * I)) & 15u]), ...);
    }
    static Decoded decode(Row r) {
      Decoded d;
      decode_word(omlx_iota<VPT>(), r.lv, *r.q, d);
      d.scale = group_scale(*r.s);
      return d;
    }
    template <int... I>
    static METAL_FUNC float dot_levels(
        omlx_ints<I...>, thread const Decoded& d, thread const float* xt) {
      float sum = 0.0f;
      ((sum = metal::fma(xt[I], float(d.w[I]), sum)), ...);
      return sum;
    }
    __OMLX_READ_APPLY__ {
      return metal::fma(d.scale, dot_levels(omlx_iota<VPT>(), d, xt), acc);
    }
    template <int... I>
    static METAL_FUNC float madd_word(
        omlx_ints<I...>, omlx_table<half, 16> lv, uint w, thread const float* xt) {
      float sum = 0.0f;
      ((sum = metal::fma(xt[I], float(lv[(w >> (4 * I)) & 15u]), sum)), ...);
      return sum;
    }
    __OMLX_READ_MADD__ {
      const float scale = group_scale(*r.s);
      return metal::fma(scale, madd_word(omlx_iota<VPT>(), r.lv, *r.q, xt), acc);
    }
    float finish(int r, float sum) const { return sum * float(rs[r]); }
  };
};
}
"""


def _compact(source: str) -> str:
    return "\n".join(
        "" if line.lstrip().startswith("//") else line.strip()
        for line in source.split("\n")
    )


def _lines(bits: int) -> str:
    """``_SOURCE`` as one bit width compiles it: without the lines of other
    widths and without the comments, each left as an empty line, and without
    indentation. MLX hashes a kernel's source at every launch, and a
    compiler message cites the lines of ``_SOURCE``."""
    lines, ours = [], True
    for line in _SOURCE.split("\n"):
        text = line.strip()
        if text.startswith("//?"):
            widths = text[3:].split()
            ours = not widths or str(bits) in widths
        lines.append(text if ours and not text.startswith("//") else "")
    return "\n".join(lines)


@cache
def dot(bits: int, layout: codebook.Layout, vpt: int) -> Dot:
    """The dot face of ``bits``-bit codes in ``layout``, in its own
    namespace: its levels are a float16 table (exact for all [-128, 127]
    codebook integers) that the format declares and oMLX stages; 4-bit vpt=8
    faces read all eight 4-bit codes in one aligned 32-bit word against the
    same 16-entry float16 table (32 bytes). It is exact for activations of any
    float type: it computes in float32 and reads no tensor of theirs."""
    values = tuple(layout.levels(bits))
    if bits == 4 and vpt == 8:
        key = f"oqel_b4p{layout.tag}"
        return Dot(
            key=key,
            source=_compact(_VPT8_SOURCE)
            .replace("__KEY__", key)
            .replace("__GROUP__", str(codebook.GROUP))
            .replace("__CONTRACT__", str(CONTRACT)),
            type=f"omlx_{key}::Dot",
            tensors=("group_scales", "row_scales"),
            tables=(Table("levels", mx.float16, values),),
            vpt=vpt,
            reads=_READS,
        )
    key = f"oqel_b{bits}{layout.tag}"
    return Dot(
        key=key,
        source=_lines(bits)
        .replace("__KEY__", key)
        .replace("__BITS__", str(bits))
        .replace("__GROUP__", str(codebook.GROUP))
        .replace("__COUNT__", str(len(values)))
        .replace("__CONTRACT__", str(CONTRACT)),
        type=f"omlx_{key}::Dot",
        tensors=("group_scales", "row_scales"),
        tables=(Table("levels", mx.float16, values),),
        vpt=vpt,
        reads=_READS,
    )


_TILE_SOURCE = r"""
namespace omlx___KEY__ {
using namespace metal;
constant constexpr int BITS = __BITS__;
using Levels = omlx_table<float, 1 << BITS>;

struct Tile {
  static constant constexpr int CONTRACT = __CONTRACT__;
  const device uint8_t* codes;
  const device uint8_t* group_scales;
  const device bfloat16_t* row_scales;
  Levels levels;

  template <int K>
  struct Runs {
    static constant constexpr int RUN = 8;
    static constant constexpr int GROUP = __GROUP__;
    static_assert(K % 32 == 0, "oqel: each row contains whole words of codes");
    using Codes = uint;
    struct P { float scale; Levels levels; };

    const device uint8_t* codes;
    const device uint8_t* scales;
    const device bfloat16_t* row_scales;
    Levels levels;
    Runs(Tile m, size_t row)
        : codes(m.codes + row * (K / RUN * BITS)),
          scales(m.group_scales + row * (K / GROUP)),
          row_scales(m.row_scales + row), levels(m.levels) {}

    P params(int group) const {
      const uint b = scales[group];
      const ushort raw = ushort(((b & 0x80u) << 8) | ((b & 0x7fu) << 5));
      return {float(as_type<half>(raw)) * float(row_scales[0]), levels};
    }
    Codes fetch(int run) const {
      const device uint8_t* p = codes + run * BITS;
      if constexpr (BITS == 2) return uint(*((const device ushort*)p));
      if constexpr (BITS == 4) return *((const device uint*)p);
      return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
    }
    __OMLX_READ_WEIGHT__ {
      const uint code = (codes >> (i * BITS)) & ((1u << BITS) - 1u);
      return p.levels[code] * p.scale;
    }
  };
};
}
"""


@cache
def tile(bits: int, layout: codebook.Layout) -> Tile:
    """Read eight packed codes per run and one scale byte per group of 16."""
    key = f"oqel_tile_b{bits}{layout.tag}"
    source = (
        _TILE_SOURCE.replace("__KEY__", key)
        .replace("__BITS__", str(bits))
        .replace("__GROUP__", str(codebook.GROUP))
        .replace("__CONTRACT__", str(CONTRACT))
    )
    return Tile(
        key=key,
        source=source,
        type=f"omlx_{key}::Tile",
        tensors=("group_scales", "row_scales"),
        tables=(Table("levels", mx.float32, layout.levels(bits)),),
        reads=_TILE_READS,
    )
