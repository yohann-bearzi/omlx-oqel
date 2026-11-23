# SPDX-License-Identifier: Apache-2.0
"""One row through an oQeL layer, next to MLX's affine layer of the same
shape and bits: what a decode step pays for a linear in each format.

    python bench/one_row.py [pairs] [--burst N]

Paired and interleaved, in one process: a pair times a sample of each
layer, in alternating order, and the figure is the median over the pairs of
ours over MLX's. A sample is N calls under one evaluation, and its time is
divided by N, in two ways: a fan, N calls on the same input, which the GPU
overlaps (a measure of what each call costs the host); and a chain, each
call on the previous call's output (cut or tiled to the input's width),
which is what a model's forward does with its layers and the measure to
judge by. A call timed alone (``--burst 1``) is mostly the wait for its
evaluation, which is the same for both layers and noisier than what
separates them. Each shape is first timed as two MLX layers of the same
weights against each other, and as two oQeL layers of the same tensors
(A/A): what those ratios are off 1 by is what the others can be trusted
to.

Both layers are made from the same dense weights and take bfloat16
activations: MLX's ``nn.QuantizedLinear`` in groups of 64, and oMLX's
``FormatLinear`` over the tensors this package encodes, whose rows run
through the format's dot face. Where oMLX has an affine face (4 bits here),
the affine tensors are also timed in a ``FormatLinear``: the same launch as
ours, so what is left between the two is the faces' arithmetic.
"""

import argparse
import statistics
import time

import mlx.core as mx
import mlx.nn as nn
from omlx import formats
from omlx.formats import EncodeContext, testing
from omlx.formats.linear import FormatLinear

from omlx_oqel import FORMAT

# K, N: square hiddens, an expert's down projection, and a K that is not
# whole blocks of 512 (lanes of 8, with a last, partial block).
SHAPES = ((2048, 2048), (4096, 4096), (1024, 4096), (1280, 2048))
BITS = (2, 3, 4)
# Samples of each layer ahead of the timed pairs.
WARM = 100


def sample(build, burst):
    """Seconds per call: the ``burst`` calls ``build`` makes, under one
    evaluation."""
    start = time.perf_counter()
    mx.eval(build(burst))
    return (time.perf_counter() - start) / burst


def paired(theirs, ours, pairs, burst):
    """Median microseconds per call of each, and the median of ours /
    theirs over the pairs. ``theirs`` and ``ours`` build a sample's calls."""
    for _ in range(WARM):
        sample(theirs, burst)
        sample(ours, burst)
    a, b = [], []
    for i in range(pairs):
        times = {}
        for build in (theirs, ours) if i % 2 == 0 else (ours, theirs):
            times[build] = sample(build, burst)
        a.append(times[theirs])
        b.append(times[ours])
    ratio = statistics.median(y / x for x, y in zip(a, b, strict=True))
    return statistics.median(a) * 1e6, statistics.median(b) * 1e6, ratio


def fan(layer, x):
    """Calls of ``layer`` on ``x``, each by itself."""
    return lambda burst: [layer(x) for _ in range(burst)]


def chain(layer, x):
    """Calls of ``layer``, the first on ``x`` and each other on the output
    of the one before, cut or tiled to the width of ``x``."""
    k = x.shape[-1]

    def build(burst):
        y = x
        for _ in range(burst):
            y = layer(y)
            n = y.shape[-1]
            if n != k:
                y = y[..., :k] if n > k else mx.concatenate([y] * (k // n), axis=-1)
        return y

    return build


def _count(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value} is not a count of 1 or more")
    return value


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pairs", nargs="?", type=_count, default=1200)
    parser.add_argument(
        "--burst",
        type=_count,
        default=16,
        help="calls under one timed evaluation (default: 16)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = arguments(argv)
    pairs, burst = args.pairs, args.burst
    mx.set_cache_limit(1 << 30)
    mx.random.seed(0)
    print(
        f"one row, bfloat16 activations, {pairs} pairs, {burst} calls under "
        "each timed evaluation; microseconds per call"
    )
    print(
        "    K     N  bits  mode    affine    oQeL  oQeL/affine  (A/A affine/affine)"
        "  (A/A oQeL/oQeL)  oQeL/affine in a FormatLinear"
    )
    for k, n in SHAPES:
        dense = nn.Linear(k, n, bias=False)
        dense.set_dtype(mx.bfloat16)
        x = mx.random.normal((1, k)).astype(mx.bfloat16)
        for bits in BITS:
            affine = dense.to_quantized(group_size=64, bits=bits)
            twin = dense.to_quantized(group_size=64, bits=bits)
            kept = FORMAT.encode_layer(
                dense.weight,
                mx.ones((k,)),
                EncodeContext(
                    path="bench", is_switch=False, bits=bits, group_size=64, config={}
                ),
            )
            ours = FormatLinear("oqel", bits, 64, k, kept)
            copy = FormatLinear("oqel", bits, 64, k, kept)
            mx.eval(x, affine.parameters(), twin.parameters(), ours.parameters())
            # The layer's own kernel runs, not its decode: the row has the
            # bits of the face in oMLX's row skeleton.
            face = FORMAT.dot(ours, k, n)
            operands = [ours[name] for name in (FORMAT.codes_name, *face.tensors)]
            alone = testing.dot_rows(face, operands, x[0], n, packs=(4, 0))
            if not mx.array_equal(ours(x)[0].view(mx.uint16), alone.view(mx.uint16)):
                raise SystemExit(f"K={k} N={n} bits={bits}: the layer did not launch")
            faced = FormatLinear("affine", bits, 64, k, dict(affine.parameters()))
            if formats.dot(faced, k, n) is None:
                faced = None
            elif not mx.array_equal(
                faced(x).view(mx.uint16), affine(x).view(mx.uint16)
            ):
                raise SystemExit(f"K={k} N={n}: the affine face is not MLX's")
            for mode in (fan, chain):
                reference, mine = mode(affine, x), mode(ours, x)
                _, _, same = paired(reference, mode(twin, x), pairs, burst)
                _, _, self_same = paired(mine, mode(copy, x), pairs, burst)
                theirs, took, ratio = paired(reference, mine, pairs, burst)
                line = (
                    f"{k:5d} {n:5d}  {bits:4d}  {mode.__name__:5s}  {theirs:7.2f}"
                    f" {took:7.2f}   x{ratio:.4f}       (x{same:.4f})"
                    f"       (x{self_same:.4f})"
                )
                if faced is not None:
                    _, _, faces = paired(mode(faced, x), mine, pairs, burst)
                    line += f"          x{faces:.4f}"
                print(line)
            mx.clear_cache()


if __name__ == "__main__":
    main()
