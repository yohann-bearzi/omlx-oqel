# SPDX-License-Identifier: Apache-2.0
"""The Hessian coordinate descent over an oQeL matrix's codes.

``w[r, j] = levels[q[r, j]] * (SCALES[group_scales[r, j // GROUP]] * row_scales[r])``:
the group scale and the row scale are fixed, so refining a code moves the
weight by ``dw = scale * (level' - level)``. Minimising
``tr((W^- - W) H (W^- - W)^T)`` for the shrunk Gram ``H`` is one exact
nearest-level step per coordinate, repeated over a few sweeps (the oQeL
rounding-refinement of upstream #5292)."""

from __future__ import annotations

import math
from functools import cache

import mlx.core as mx
import numpy as np

from . import codebook

PASSES = 2
SWEEPS = 4
_OBJECTIVE_CHUNK_ELEMS = 1 << 24

_KERNEL_SOURCE = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint tg_size = threads_per_threadgroup.x;
    const uint tg_y = threadgroup_position_in_grid.y;
    threadgroup float tg_levels[16];
    threadgroup float tg_dw[2];
    const int n_rows = int(rows);
    const int width = int(k);
    const int nbits = int(bits);
    const int sweeps_n = int(sweeps);
    const uint mask = (1u << nbits) - 1u;
    const int words = width * nbits / 32;
    const int groups = width >> 4;
    const int count = 1 << nbits;
    for (int i = int(tid); i < count; i += int(tg_size)) {
        tg_levels[i] = levels[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int row = int(tg_y);
    if (row >= n_rows) return;
    const size_t row_off = size_t(row) * size_t(width);
    const size_t c_off = size_t(row) * size_t(words);
    const size_t sc_off = size_t(row) * size_t(groups);
    device uint* q = q_out + row_off;
    device float* gr = g + row_off;
    device float* ge = g_lo + row_off;
    device float* er = err_buf + row_off;
    const float rs = row_scales[row];
    for (int j = int(tid); j < width; j += int(tg_size)) {
        const int word = (j * nbits) / 32;
        const int shift = (j * nbits) % 32;
        uint v = codes[c_off + size_t(word)] >> shift;
        if (shift + nbits > 32) {
            v |= codes[c_off + size_t(word + 1)] << (32 - shift);
        }
        const uint code = v & mask;
        q[j] = code;
        const uint sb = uint(group_scales[sc_off + size_t(j >> 4)]);
        const uint bits16 = ((sb & 0x80u) << 8) | ((sb & 0x7Fu) << 5);
        const float mag = float(as_type<half>(ushort(bits16)));
        const float dec = tg_levels[code] * (mag * rs);
        er[j] = dec - w[row_off + size_t(j)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (int j = int(tid); j < width; j += int(tg_size)) {
        float hi = 0.0f;
        float lo = 0.0f;
        for (int l = 0; l < width; ++l) {
            const float x = er[l];
            const float y = h[size_t(l) * size_t(width) + size_t(j)];
            const float p = x * y;
            const float pe = fma(x, y, -p);
            const float s = hi + p;
            const float bb = s - hi;
            const float se = (hi - (s - bb)) + (p - bb);
            const float lo2 = lo + (se + pe);
            const float hi2 = s + lo2;
            lo = lo2 - (hi2 - s);
            hi = hi2;
        }
        gr[j] = hi;
        ge[j] = lo;
    }
    uint step = 0u;
    for (int sweep = 0; sweep < sweeps_n; ++sweep) {
        bool sweep_moved = false;
        for (int j = 0; j < width; ++j) {
            const uint owner = uint(j) % tg_size;
            if (tid == owner) {
                const uint sb = uint(group_scales[sc_off + size_t(j >> 4)]);
                const uint bits16 = ((sb & 0x80u) << 8) | ((sb & 0x7Fu) << 5);
                const float mag = float(as_type<half>(ushort(bits16)));
                const float a = mag * rs;
                const float h_jj = h[size_t(j) * size_t(width) + size_t(j)];
                float dw_out = 0.0f;
                if (a != 0.0f && h_jj > 0.0f) {
                    const float den = a * h_jj;
                    const uint qj = q[j];
                    const float cur_l = tg_levels[qj];
                    const float want = cur_l - (gr[j] + ge[j]) / den;
                    if (isfinite(want)) {
                        const float want_c = fmin(
                            fmax(want, tg_levels[0]), tg_levels[count - 1]);
                        int best = 0;
                        float bestd = fabs(tg_levels[0] - want_c);
                        for (int t = 1; t < count; ++t) {
                            const float d = fabs(tg_levels[t] - want_c);
                            if (d < bestd) {
                                bestd = d;
                                best = t;
                            }
                        }
                        if (best != int(qj)) {
                            const float delta = a * (tg_levels[best] - cur_l);
                            if (delta != 0.0f) {
                                dw_out = delta;
                                q[j] = uint(best);
                            }
                        }
                    }
                }
                tg_dw[step & 1u] = dw_out;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float dw = tg_dw[step & 1u];
            ++step;
            if (dw != 0.0f) {
                sweep_moved = true;
                const size_t hj_off = size_t(j) * size_t(width);
                for (int i = int(tid); i < width; i += int(tg_size)) {
                    const float y = h[hj_off + size_t(i)];
                    const float p = dw * y;
                    const float pe = fma(dw, y, -p);
                    const float hi = gr[i];
                    const float s = hi + p;
                    const float bb = s - hi;
                    const float se = (hi - (s - bb)) + (p - bb);
                    const float lo2 = ge[i] + (se + pe);
                    const float hi2 = s + lo2;
                    gr[i] = hi2;
                    ge[i] = lo2 - (hi2 - s);
                }
            }
        }
        if (!sweep_moved) break;
    }
"""


@cache
def _kernel():
    """The Metal descent: one threadgroup per row, double-single gradient."""
    return mx.fast.metal_kernel(
        name="omlx_oqel_refine",
        input_names=[
            "codes",
            "group_scales",
            "row_scales",
            "w",
            "h",
            "levels",
            "rows",
            "k",
            "bits",
            "sweeps",
        ],
        output_names=["q_out", "g", "g_lo", "err_buf"],
        source=_KERNEL_SOURCE,
        compile_options={"math_mode": "safe"},
    )


def _kernel_refine(w, codes, group_scales, row_scales, hessian, bits, levels):
    """The GPU descent on one matrix's codes; checked against the host oracle."""
    n, k = int(w.shape[-2]), int(w.shape[-1])
    if n == 0 or k == 0:
        return mx.zeros((n, k), dtype=mx.uint32)
    q, _, _, _ = _kernel()(
        inputs=[
            codes.reshape(n, k * bits // 32),
            group_scales.reshape(n, k // codebook.GROUP),
            row_scales.reshape(n).astype(mx.float32),
            w.reshape(n, k).astype(mx.float32),
            hessian.reshape(k, k).astype(mx.float32),
            mx.array(levels, dtype=mx.float32),
            mx.array(n, dtype=mx.int32),
            mx.array(k, dtype=mx.int32),
            mx.array(bits, dtype=mx.int32),
            mx.array(PASSES * SWEEPS, dtype=mx.int32),
        ],
        grid=(256, n, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n, k)] * 4,
        output_dtypes=[mx.uint32, mx.float32, mx.float32, mx.float32],
    )
    return q


def _nearest(table: np.ndarray, want: float) -> int:
    clamped = min(max(want, float(table.min())), float(table.max()))
    distances = np.abs(table - clamped)
    return int(np.argmin(distances))


def _descent(w2, c2, s2, rs2, hf, table, magnitudes):
    """The host float64 loop: the CPU fallback and oracle for the Metal kernel."""
    n, k = int(w2.shape[-2]), int(w2.shape[-1])
    out = c2.copy()
    changed = False
    for e in range(w2.shape[0]):
        target = w2[e]
        q = out[e]
        alpha = np.repeat(magnitudes[s2[e]] * rs2[e][:, None], codebook.GROUP, axis=-1)
        level = table[q]
        decoded = alpha * level
        h_e = hf[e]
        grad = (decoded - target) @ h_e
        for _ in range(PASSES * SWEEPS):
            moved = 0.0
            for r in range(n):
                a_row = alpha[r]
                q_row = q[r]
                l_row = level[r]
                g_row = grad[r]
                for j in range(k):
                    a = a_row[j]
                    h_jj = h_e[j, j]
                    if a == 0.0 or not (h_jj > 0.0):
                        continue
                    den = a * h_jj
                    want = l_row[j] - g_row[j] / den
                    if not math.isfinite(want):
                        continue
                    new = _nearest(table, want)
                    if new == q_row[j]:
                        continue
                    dw = a * (table[new] - l_row[j])
                    q_row[j] = new
                    l_row[j] = table[new]
                    g_row += dw * h_e[j, :]
                    moved = max(moved, abs(dw))
                    changed = True
            if moved == 0.0:
                break
    return out, changed


def _refine_host(
    w: mx.array, tensors: dict, hessian: mx.array, bits: int, levels
) -> dict | None:
    """The float64 host refinement path (CPU fallback and test oracle)."""
    if w.size == 0:
        return None
    table = np.asarray(levels, dtype=np.float64)
    wf = np.asarray(w.astype(mx.float32), dtype=np.float64)
    hf = np.asarray(hessian.astype(mx.float32), dtype=np.float64)
    packed = tensors["codes"]
    codes = np.asarray(codebook.codes(packed, bits))
    scales = np.asarray(tensors["group_scales"])
    row_scales = np.asarray(tensors["row_scales"].astype(mx.float32), dtype=np.float64)
    magnitudes = np.asarray(codebook.SCALES, dtype=np.float64)
    n, k = wf.shape[-2], wf.shape[-1]
    w2 = wf.reshape(-1, n, k)
    c2 = codes.reshape(-1, n, k)
    s2 = scales.reshape(-1, n, k // codebook.GROUP)
    rs2 = row_scales.reshape(-1, n)
    if hf.ndim == 2:
        hf = np.broadcast_to(hf, (w2.shape[0], k, k))
    else:
        hf = hf.reshape(w2.shape[0], k, k)
    out, changed = _descent(w2, c2, s2, rs2, hf, table, magnitudes)
    if not changed:
        return None
    decoded_before = np.asarray(
        _decoded(packed, tensors["group_scales"], tensors["row_scales"], bits, levels)
    ).reshape(*w2.shape)
    before = _objective(decoded_before, w2, hf)
    refined = codebook.pack_codes(mx.array(out.reshape(codes.shape)), bits)
    decoded_after = np.asarray(
        _decoded(refined, tensors["group_scales"], tensors["row_scales"], bits, levels)
    ).reshape(*w2.shape)
    after = _objective(decoded_after, w2, hf)
    if not (math.isfinite(before) and math.isfinite(after) and after <= before):
        return None
    return {**tensors, "codes": refined}


def _refine_metal(
    w: mx.array, tensors: dict, hessian: mx.array, bits: int, levels
) -> dict | None:
    """The Metal refinement path, keeping all tensors and objective checks on GPU."""
    n, k = int(w.shape[-2]), int(w.shape[-1])
    w2 = w.reshape(-1, n, k)
    count = int(w2.shape[0])
    packed = tensors["codes"]
    packed2 = packed.reshape(count, n, k * bits // 32)
    scales2 = tensors["group_scales"].reshape(count, n, k // codebook.GROUP)
    rs2 = tensors["row_scales"].reshape(count, n)
    if hessian.ndim == 2:
        h2 = None
        h_shared = hessian.astype(mx.float32)
    else:
        h2 = hessian.reshape(count, k, k)
        h_shared = None
    levels_arr = mx.array(levels, dtype=mx.float32)
    scales_lut = mx.array(codebook.SCALES, dtype=mx.float32)
    refined_slices = []
    changed_flags = []
    for e in range(count):
        h_e = h_shared if h2 is None else h2[e].astype(mx.float32)
        w_e = w2[e].astype(mx.float32)
        p_e = packed2[e]
        q_new = _kernel_refine(w_e, p_e, scales2[e], rs2[e], h_e, bits, levels)
        p_new = codebook.pack_codes(q_new, bits)
        slice_changed = mx.any(p_new != p_e)
        mx.eval(p_new, slice_changed)
        moved = bool(slice_changed.item())
        changed_flags.append(moved)
        refined_slices.append(p_new if moved else p_e)
    if not any(changed_flags):
        return None
    before = 0.0
    after = 0.0
    for e in range(count):
        h_e = h_shared if h2 is None else h2[e].astype(mx.float32)
        w_e = w2[e].astype(mx.float32)
        s_e = scales2[e]
        rs_e = rs2[e]
        b_e = _objective_mx(
            _decoded_mx(packed2[e], s_e, rs_e, bits, levels_arr, scales_lut),
            w_e,
            h_e,
        )
        a_e = (
            _objective_mx(
                _decoded_mx(refined_slices[e], s_e, rs_e, bits, levels_arr, scales_lut),
                w_e,
                h_e,
            )
            if changed_flags[e]
            else b_e
        )
        if not (math.isfinite(b_e) and math.isfinite(a_e)):
            return None
        before += b_e
        after += a_e
    if not (math.isfinite(before) and math.isfinite(after) and after <= before):
        return None
    refined = (
        refined_slices[0].reshape(packed.shape)
        if count == 1
        else mx.stack(refined_slices, axis=0).reshape(packed.shape)
    )
    return {**tensors, "codes": refined}


def refine(
    w: mx.array, tensors: dict, hessian: mx.array, bits: int, levels
) -> dict | None:
    """The tensors with refined codes, or None when no code moves, the
    objective regresses, or it is not finite."""
    if w.size == 0:
        return None
    if mx.metal.is_available():
        return _refine_metal(w, tensors, hessian, bits, levels)
    return _refine_host(w, tensors, hessian, bits, levels)


def _decoded_mx(
    codes, group_scales, row_scales, bits, levels_arr, scales_lut
) -> mx.array:
    level = levels_arr[codebook.codes(codes, bits)]
    group = scales_lut[group_scales]
    scale = mx.repeat(group, codebook.GROUP, axis=-1) * mx.expand_dims(
        row_scales.astype(mx.float32), -1
    )
    return level * scale


def _objective_mx(
    decoded: mx.array, w: mx.array, h: mx.array, *, chunk_elems: int | None = None
) -> float:
    d = decoded - w
    n, k = int(d.shape[0]), int(d.shape[1])
    chunk = _OBJECTIVE_CHUNK_ELEMS if chunk_elems is None else chunk_elems
    step = max(1, chunk // max(k, 1))
    total = 0.0
    for r0 in range(0, n, step):
        dc = d[r0 : r0 + step]
        chunk = mx.sum((dc @ h) * dc)
        mx.eval(chunk)
        val = float(chunk.item())
        if not math.isfinite(val):
            return val
        total += val
    return total


def _decoded(codes, group_scales, row_scales, bits, levels) -> mx.array:
    return _decoded_mx(
        codes,
        group_scales,
        row_scales,
        bits,
        mx.array(levels, dtype=mx.float32),
        mx.array(codebook.SCALES, dtype=mx.float32),
    )


def _objective(decoded, w, h):
    d = np.asarray(decoded, dtype=np.float64) - w
    return float(np.sum((d @ h) * d))
