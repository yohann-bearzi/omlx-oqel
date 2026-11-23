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

import mlx.core as mx
import numpy as np

from . import codebook

PASSES = 2
SWEEPS = 4


def _nearest(table: np.ndarray, want: float) -> int:
    distances = np.abs(table - want)
    return int(np.argmin(distances))


def refine(
    w: mx.array, tensors: dict, hessian: mx.array, bits: int, levels
) -> dict | None:
    """The tensors with refined codes, or None when no code moves, the
    objective regresses, or it is not finite."""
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


def _decoded(codes, group_scales, row_scales, bits, levels) -> mx.array:
    level = mx.array(levels, dtype=mx.float32)[codebook.codes(codes, bits)]
    group = mx.array(codebook.SCALES, dtype=mx.float32)[group_scales]
    scale = mx.repeat(group, codebook.GROUP, axis=-1) * mx.expand_dims(
        row_scales.astype(mx.float32), -1
    )
    return level * scale


def _objective(decoded, w, h):
    d = np.asarray(decoded, dtype=np.float64) - w
    return float(np.sum((d @ h) * d))
