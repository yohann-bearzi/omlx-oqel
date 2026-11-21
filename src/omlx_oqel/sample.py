# SPDX-License-Identifier: Apache-2.0
"""The matrices a checkpoint's level table is fitted to: some of those oQ
offers the format at the table's bits (in Qwen3.8 Flash-Next, its routed
experts), as oQ reads them from the source, with oQe's importance of their
inputs.

As the codec study fitted the default tables (docs/codec-study.md,
section 2):
three layers of the model's stack (its first, a quarter and three quarters
of the way down); of a stack of experts, four by usage (the most used, the
median, the one at nine tenths of the ranking, one drawn); and of each such
matrix 256 rows drawn: the same draws in every run. A matrix that the
format would not lay out is left out.

The offers are ``oq.iter_format_offers``'s; the usage, the counts of oQe's
calibration (``oq.calibrate_oq_streaming``).
"""

import random
import re

import mlx.core as mx

from .format import FORMAT

ROWS = 256
EXPERTS = 4
SEED = 20261115
_LAYER = re.compile(r"^(?P<stack>.*\.layers\.)(?P<layer>\d+)\.")


def layers(names) -> list[str]:
    """The prefixes of the layers sampled among ``names``: in the stack of
    the most layers, its first, a quarter and three quarters of the way."""
    stacks = {}
    for name in names:
        match = _LAYER.match(name)
        if match:
            stacks.setdefault(match["stack"], set()).add(int(match["layer"]))
    if not stacks:
        return []
    stack = max(sorted(stacks), key=lambda prefix: len(stacks[prefix]))
    index = sorted(stacks[stack])
    count = len(index)
    chosen = sorted({index[0], index[count // 4], index[3 * count // 4]})
    return [f"{stack}{layer}." for layer in chosen]


def experts(counts, draw) -> list[int]:
    """Four experts by usage (``counts``, an expert's inputs): the most
    used, the median, the one at nine tenths of the ranking and one drawn
    from the others by ``draw``; every expert when there are four or fewer."""
    total = len(counts)
    if total <= EXPERTS:
        return list(range(total))
    ranked = sorted(range(total), key=lambda e: (-counts[e], e))
    chosen = {ranked[0], ranked[total // 2], ranked[(total - 1) * 9 // 10]}
    chosen.add(draw.choice([e for e in ranked if e not in chosen]))
    return sorted(chosen)


def matrices(offers, counts, bits) -> list[tuple[mx.array, mx.array]]:
    """The sample, as pairs of a matrix and its inputs' importance, as
    ``fit.levels`` takes it: of ``offers`` (``oq.FormatOffer``s), those of
    ``bits`` bits; ``counts`` gives each stack's inputs counted per expert,
    by module name. A ValueError, in words, when no offer is there to fit
    to."""
    draw = random.Random(SEED)
    offered = [offer for offer in offers if offer.bits == bits]
    pairs = []
    for layer in layers([offer.name for offer in offered]):
        for offer in (o for o in offered if o.name.startswith(layer)):
            n, k = offer.shape[-2:]
            if FORMAT.layout(k, n, bits, None) is None:
                continue
            w, d = offer.load(), offer.importance
            # Taken rows are a copy: the source's tensor is let go.
            rows = mx.array(sorted(draw.sample(range(n), min(n, ROWS))))
            if w.ndim == 2:
                chosen = [(w[rows], d)]
            elif d.ndim == 2:
                usage = counts[offer.name.removesuffix(".weight")].tolist()
                chosen = [(w[e][rows], d[e]) for e in experts(usage, draw)]
            else:
                # One importance for every expert: their usage is not known.
                usage = [0] * w.shape[0]
                chosen = [(w[e][rows], d) for e in experts(usage, draw)]
            mx.eval(chosen)
            pairs += chosen
            del w
    if not pairs:
        raise ValueError(
            f"oqel: oQ offers the format no matrix of {bits} bits that oQeL "
            "lays out: there is nothing to fit a table to"
        )
    return pairs
