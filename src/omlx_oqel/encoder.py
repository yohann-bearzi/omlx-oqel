# SPDX-License-Identifier: Apache-2.0
"""The oQeL encoder: the tensors that keep a matrix with the least
importance-weighted error.

Per row, ``row_scale = HEADROOM * max|w| / (top level * top scale)``, the
top level being the table's largest in magnitude: the largest weight of the
row sits on the top level at 1 / HEADROOM of the scale byte's range, so a
group scale may also be set above it. Per group of weights, one Metal
thread tries every scale the byte holds between
``WINDOW[bits]`` times ``max|w_group| / (top level * row_scale)``, with both
signs (both orientations of the table), and the zero scale before them. It
gives every weight its nearest level, and keeps the candidate with the least
squared error, each weight's weighed by the importance of its input: oQe's
measure, the "e" of oQeL. Of candidates with the same error the first tried
is kept: the zero scale, then the lower byte, the sign bit clear first.

The window and the headroom are the codec study's (docs/codec-study.md,
sections 4 and 9): the window
holds the best scale of every group of its sample of Qwen3.8 Flash-Next's
experts, and a wider one changes nothing.
"""

import math
from functools import cache

import mlx.core as mx

from . import codebook

# The scales tried for a group, as factors of its largest weight over the
# top level, per bit width.
WINDOW = {2: (0.3, 2.2), 3: (0.45, 2.5), 4: (0.65, 2.6)}
# How far above a row's largest weight its group scales reach.
HEADROOM = 1.5

# One thread per group of weights. dims is (groups in a row, rows that share
# a row of the importance).
_SOURCE = """
    const uint gid = thread_position_in_grid.x;
    const uint groups_per_row = uint(dims[0]);
    const uint row = gid / groups_per_row;
    const uint g = gid % groups_per_row;
    const uint k = groups_per_row * GROUP;
    const uint weighed = row / uint(dims[1]);
    const float o = float(row_scales[row]);
    float v[GROUP];
    float d[GROUP];
    float amax = 0.0f;
    // The zero scale keeps every weight as zero.
    float best_err = 0.0f;
    for (uint i = 0u; i < GROUP; ++i) {
        v[i] = float(w[size_t(row) * k + g * GROUP + i]);
        d[i] = max(float(importance[size_t(weighed) * k + g * GROUP + i]), 1e-8f);
        amax = max(amax, fabs(v[i]));
        best_err += d[i] * v[i] * v[i];
    }
    // The scales of the window: from the first at or above LO times the
    // group's own, to the last at or below HI times it; at least one. The
    // row's scale puts every group's own at most at the top scale over
    // HEADROOM, which is more than LO: the first is a scale of the byte.
    const float base = amax / (TOP * o);
    int a = 0, b = NS;
    while (a < b) {
        const int m = (a + b) / 2;
        if (GRID[m] < LO * base) {
            a = m + 1;
        } else {
            b = m;
        }
    }
    const int first = a;
    b = NS;
    while (a < b) {
        const int m = (a + b) / 2;
        if (GRID[m] <= HI * base) {
            a = m + 1;
        } else {
            b = m;
        }
    }
    const int last = max(a - 1, first);
    uint best_byte = 0u;
    for (int c = first; c <= last; ++c) {
        for (uint sign = 0u; sign < 2u; ++sign) {
            const float scale = (sign ? -GRID[c] : GRID[c]) * o;
            float err = 0.0f;
            for (uint i = 0u; i < GROUP; ++i) {
                const float diff = v[i] - scale * LEVEL[nearest_level(v[i] / scale)];
                err += d[i] * diff * diff;
                // The error only grows: a candidate already as bad as the
                // best is dropped.
                if ((i & 7u) == 7u && err >= best_err) {
                    break;
                }
            }
            if (err < best_err) {
                best_err = err;
                best_byte = uint(c + 1) | (sign << 7);
            }
        }
    }
    // The codes of the scale kept, a little-endian bitstream of whole bytes.
    const float m = best_byte ? GRID[(best_byte & 0x7Fu) - 1u] : 0.0f;
    const float scale = (best_byte & 0x80u ? -m : m) * o;
    ulong bits = 0ul;
    uint filled = 0u;
    size_t out = size_t(gid) * BYTES;
    for (uint i = 0u; i < GROUP; ++i) {
        bits |= ulong(best_byte ? nearest_level(v[i] / scale) : 0u) << filled;
        for (filled += BITS; filled >= 8u; filled -= 8u) {
            packed[out++] = uint8_t(bits & 0xFFul);
            bits >>= 8u;
        }
    }
    scales[gid] = uint8_t(best_byte);
"""


# The sizes and tables the Metal above is compiled with.
_HEADER = """
constant constexpr uint BITS = __BITS__;
constant constexpr uint GROUP = __GROUP__;
constant constexpr uint BYTES = GROUP * BITS / 8u;
static_assert(
    GROUP * BITS % 8u == 0u, "oqel encoder: a group's codes are whole bytes");
constant constexpr uint NL = 1u << BITS;
constant constexpr float LEVEL[] = __LEVELS__;
constant constexpr float MID[] = __MIDS__;
constant constexpr int NS = __NS__;
constant constexpr float GRID[] = __GRID__;
constant constexpr float TOP = __TOP__;
constant constexpr float LO = __LO__;
constant constexpr float HI = __HI__;

// The nearest level to x: a binary search of the midpoints.
inline uint nearest_level(float x) {
    uint q = 0u;
    for (uint step = NL / 2u; step >= 1u; step /= 2u) {
        q += (x > MID[q + step - 1u]) ? step : 0u;
    }
    return q;
}
"""


def _floats(values) -> str:
    return "{" + ", ".join(f"{float(value)!r}f" for value in values) + "}"


@cache
def _kernel(bits: int, levels: tuple[float, ...]):
    mids = [(low + high) / 2 for low, high in zip(levels, levels[1:], strict=False)]
    low, high = WINDOW[bits]
    header = (
        _HEADER.replace("__BITS__", str(bits))
        .replace("__GROUP__", str(codebook.GROUP))
        .replace("__LEVELS__", _floats(levels))
        .replace("__MIDS__", _floats(mids))
        .replace("__NS__", str(len(codebook.MAGNITUDES)))
        .replace("__GRID__", _floats(codebook.MAGNITUDES))
        .replace("__TOP__", f"{max(map(abs, levels))!r}f")
        .replace("__LO__", f"{low!r}f")
        .replace("__HI__", f"{high!r}f")
    )
    return mx.fast.metal_kernel(
        name=f"omlx_oqel_b{bits}_encode",
        input_names=["w", "importance", "row_scales", "dims"],
        output_names=["packed", "scales"],
        header=header,
        source=_SOURCE,
    )


def encode(
    w: mx.array, importance: mx.array, bits: int, levels: tuple[float, ...]
) -> dict[str, mx.array]:
    """The tensors of ``w``, a matrix (n, k) or matrices (e, n, k), as
    ``codebook`` lays them out, on the increasing ``levels`` of ``bits``-bit
    codes. ``importance`` weighs each of the k inputs: (k,), or (e, k) when
    each matrix has its own. Each matrix is encoded by itself."""
    if len(levels) != 1 << bits or any(
        high <= low for low, high in zip(levels, levels[1:], strict=False)
    ):
        raise ValueError(
            f"oqel encoder: {bits}-bit codes take {1 << bits} increasing levels, "
            f"not {tuple(levels)}"
        )
    lead, k = w.shape[:-1], w.shape[-1]
    rows = math.prod(lead)
    flat = w.reshape(rows, k)
    weighed = importance.reshape(-1, k).astype(mx.float32)
    top = max(map(abs, levels)) * codebook.MAGNITUDES[-1]
    # The row's largest weight in the source's floats, exact in float32:
    # no float32 copy of the matrix.
    largest = mx.max(mx.abs(flat), axis=-1).astype(mx.float32)
    # Rounded to bfloat16, as the layout keeps it: the groups are fitted
    # under the row scale a face reads.
    row_scales = mx.maximum(largest * (HEADROOM / top), 1e-30).astype(mx.bfloat16)
    groups_per_row = k // codebook.GROUP
    groups = rows * groups_per_row
    dims = mx.array([groups_per_row, rows // weighed.shape[0]], dtype=mx.int32)
    packed, scales = _kernel(bits, tuple(levels))(
        inputs=[flat, weighed, row_scales, dims],
        grid=(groups, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(groups * codebook.GROUP * bits // 8,), (groups,)],
        output_dtypes=[mx.uint8, mx.uint8],
    )
    return {
        "codes": packed.view(mx.uint32).reshape(*lead, k * bits // 32),
        "group_scales": scales.reshape(*lead, groups_per_row),
        "row_scales": row_scales.reshape(lead),
    }
