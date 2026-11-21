# SPDX-License-Identifier: Apache-2.0
"""The matrices a table is fitted to: some of those oQ offers the format."""

import random

import mlx.core as mx
import pytest
from omlx import oq

from omlx_oqel import sample


def test_the_layers_are_the_first_a_quarter_and_three_quarters_of_the_stack():
    names = [f"lm.model.layers.{i}.mlp.switch_mlp.up_proj" for i in range(48)]
    other = ["lm.mtp.layers.0.mlp.switch_mlp.up_proj", "lm.model.embed_tokens"]
    expected = ["lm.model.layers.0.", "lm.model.layers.12.", "lm.model.layers.36."]
    assert sample.layers(other + names[::-1]) == expected
    assert sample.layers(other + names[:2]) == [
        "lm.model.layers.0.",
        "lm.model.layers.1.",
    ]
    assert sample.layers(other[1:]) == []


def test_four_experts_by_usage_and_one_of_them_drawn():
    counts = [5, 90, 0, 40, 41, 7, 60, 3, 22, 11]
    # By usage: 1, 6, 4, 3, 8, 9, 5, 0, 7, 2. The most used is 1, the
    # median 9, the one at nine tenths 7.
    chosen = sample.experts(counts, random.Random(0))
    assert len(chosen) == 4 and chosen == sorted(chosen)
    assert {1, 9, 7} < set(chosen)
    draws = {
        (set(sample.experts(counts, random.Random(seed))) - {1, 9, 7}).pop()
        for seed in range(40)
    }
    assert draws == {6, 4, 3, 8, 5, 0, 2}
    assert sample.experts([3, 1, 2], random.Random(0)) == [0, 1, 2]
    assert sample.experts([3, 1, 2, 0], random.Random(0)) == [0, 1, 2, 3]


def _stack(e, n, k):
    """A stack whose weight (e, r, c) tells its expert and row: e + r / 1024."""
    rows = mx.arange(n, dtype=mx.float32)[None, :, None] / 1024
    experts = mx.arange(e, dtype=mx.float32)[:, None, None]
    return mx.broadcast_to(experts + rows, (e, n, k))


def _offer(name, w, importance, bits=4):
    """An offer as oq.iter_format_offers gives it; ``load`` counts its reads."""
    reads = []

    def load():
        reads.append(name)
        return w

    offer = oq.FormatOffer(name, tuple(w.shape), load, importance, bits, 64)
    return offer, reads


def test_the_sample_is_rows_of_the_offers_of_its_bits():
    counts = mx.array([90, 10, 80, 20, 70, 30, 60, 40])
    stacks = {"gate_proj": (8, 320, 512), "down_proj": (8, 128, 320)}
    offers, reads, found = [], [], {}
    for layer in range(4):
        for module, (e, n, k) in stacks.items():
            name = f"lm.layers.{layer}.mlp.switch_mlp.{module}"
            # Layer 3's down projection has a K the format does not lay out.
            k = 48 if (layer, module) == (3, "down_proj") else k
            d = mx.arange(e * k, dtype=mx.float32).reshape(e, k) + layer
            offer, read = _offer(f"{name}.weight", _stack(e, n, k), d)
            offers.append(offer)
            reads.append(read)
            found[name] = counts
        # A plain matrix, and a stack of the other bits: the first sampled
        # as itself, the second not read.
        plain = _stack(1, 64, 512)[0]
        offer, read = _offer(
            f"lm.layers.{layer}.attn.o_proj.weight", plain, mx.ones(512)
        )
        offers.append(offer)
        reads.append(read)
        offer, read = _offer(
            f"lm.layers.{layer}.mlp.switch_mlp.up_proj.weight",
            _stack(8, 320, 512),
            mx.ones((8, 512)),
            bits=3,
        )
        found[offer.name.removesuffix(".weight")] = counts
        offers.append(offer)
        reads.append(read)
    pairs = sample.matrices(offers, found, 4)
    # Layers 0, 1 and 3: the first, a quarter and three quarters of four.
    read = [name for names in reads for name in names]
    assert read == [
        f"lm.layers.{layer}.{module}.weight"
        for layer in (0, 1, 3)
        for module in (
            "mlp.switch_mlp.gate_proj",
            "mlp.switch_mlp.down_proj",
            "attn.o_proj",
        )
        if (layer, module) != (3, "mlp.switch_mlp.down_proj")
    ]
    by_name = {offer.name: offer for offer in offers}
    at = 0
    for name in read:
        offer = by_name[name]
        n, k = offer.shape[-2:]
        if len(offer.shape) == 2:
            matrix, d = pairs[at]
            assert mx.array_equal(matrix, offer.load()[mx.array(sorted(set(range(n))))])
            assert d is offer.importance
            at += 1
            continue
        experts = []
        for matrix, d in pairs[at : at + 4]:
            expert = int(matrix[0, 0].item())
            rows = [round((v - expert) * 1024) for v in matrix[:, 0].tolist()]
            assert len(rows) == min(n, sample.ROWS) == len(set(rows))
            assert rows == sorted(rows)
            assert mx.array_equal(matrix, _stack(8, n, k)[expert][mx.array(rows)])
            assert mx.array_equal(d, offer.importance[expert])
            experts.append(expert)
        # The most used (0), the median (7), the one at nine tenths (3).
        assert {0, 7, 3} < set(experts) and experts == sorted(set(experts))
        at += 4
    assert at == len(pairs) == 3 * 4 * 2 - 4 + 3
    # The same draws in every run.
    again = sample.matrices(offers, found, 4)
    assert all(
        mx.array_equal(a, b) and mx.array_equal(c, d)
        for (a, c), (b, d) in zip(pairs, again, strict=True)
    )


def test_a_stack_of_one_importance_takes_experts_spread_over_it():
    # oQ gives a stack one importance for all its experts when its
    # calibration measured the inputs once: their usage is not known, so
    # the experts are taken evenly (0, the middle, nine tenths, one drawn).
    w = _stack(8, 64, 512)
    offer, _ = _offer("lm.layers.0.mlp.switch_mlp.up_proj.weight", w, mx.ones(512))
    pairs = sample.matrices([offer], {}, 4)
    experts = [int(matrix[0, 0].item()) for matrix, _ in pairs]
    assert {0, 4, 6} < set(experts) and len(experts) == 4
    assert all(d is offer.importance for _, d in pairs)


def test_no_offer_of_its_bits_is_refused_in_words():
    offer, read = _offer(
        "lm.layers.0.mlp.switch_mlp.up_proj.weight",
        _stack(8, 64, 512),
        mx.ones((8, 512)),
        bits=3,
    )
    with pytest.raises(ValueError, match="no matrix of 4 bits that oQeL lays out"):
        sample.matrices([offer], {}, 4)
    assert read == []
