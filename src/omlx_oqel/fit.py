# SPDX-License-Identifier: Apache-2.0
"""Level tables fitted to the matrices they code.

``levels`` runs weighted Lloyd as the codec study fitted the default tables
(docs/codec-study.md, section 4): each round encodes every
matrix of a sample with the levels so far, then moves each level to the
weighted centroid of the weights coded to it, a weight counting by its
input's importance and its scale squared, and a matrix by its error
relative to its importance-weighted size (a matrix of zeros counts for
nothing). The centroids of ordered cells are ordered, and a level that codes
no weight keeps its place: the table stays increasing, as the encoder asks.
``on_grid`` puts a fitted table on the integers a layout holds, and
``refit`` fits a layout's table of one bit width to a sample.
"""

import mlx.core as mx

from . import codebook, encoder


def levels(sample, bits, start, rounds=30) -> tuple[float, ...]:
    """The levels of ``bits``-bit codes that ``rounds`` rounds of weighted
    Lloyd fit to ``sample``, from the increasing levels ``start``.
    ``sample`` holds pairs of a matrix (n, k) or a stack (e, n, k) and the
    importance of its inputs, as ``encoder.encode`` takes them."""
    table = tuple(float(level) for level in start)
    scales = mx.array(codebook.SCALES, dtype=mx.float32)
    for _ in range(rounds):
        sums = [[0.0, 0.0] for _ in table]
        for w, importance in sample:
            k = w.shape[-1]
            kept = encoder.encode(w, importance, bits, table)
            rows = kept["row_scales"].size
            v = w.reshape(rows, k).astype(mx.float32)
            d = mx.maximum(importance.reshape(-1, k).astype(mx.float32), 1e-8)
            d = mx.repeat(d, rows // d.shape[0], axis=0)
            scale = scales[kept["group_scales"].reshape(rows, -1)]
            scale = scale * kept["row_scales"].reshape(rows, 1)
            scale = mx.repeat(scale, codebook.GROUP, axis=-1)
            code = codebook.codes(kept["codes"], bits).reshape(rows, k)
            a, b = d * scale * v, d * scale * scale
            totals = [mx.sum(d * v * v)]
            for j in range(len(table)):
                totals += [mx.sum(mx.where(code == j, a, 0.0))]
                totals += [mx.sum(mx.where(code == j, b, 0.0))]
            energy, *each = mx.stack(totals).tolist()
            if energy == 0:
                continue
            for j, pair in enumerate(sums):
                pair[0] += each[2 * j] / energy
                pair[1] += each[2 * j + 1] / energy
        table = tuple(
            num / den if den > 0 else level
            for (num, den), level in zip(sums, table, strict=True)
        )
    return table


def on_grid(levels) -> codebook.Table:
    """``levels`` as a layout holds them: scaled so that the largest in
    magnitude is 127, zero kept, and each rounded to an integer."""
    unit = 127 / max(abs(level) for level in levels)
    return codebook.Table(tuple(round(level * unit) for level in levels))


def refit(layout, sample, bits) -> codebook.Layout:
    """``layout`` with its ``bits``-bit table fitted to ``sample`` (as
    ``levels`` takes it) from the levels it has, on the grid; its other
    tables as they are."""
    fitted = on_grid(levels(sample, bits, layout.levels(bits)))
    return codebook.Layout(
        tuple(fitted if table.bits == bits else table for table in layout.tables)
    )
