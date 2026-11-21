# SPDX-License-Identifier: Apache-2.0
"""The bench's timing: what a sample is. Its figures are not tested."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest


@pytest.fixture(scope="module")
def bench():
    path = Path(__file__).parents[1] / "bench" / "one_row.py"
    spec = importlib.util.spec_from_file_location("one_row", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_sample_is_its_calls_under_one_evaluation(bench, monkeypatch):
    asked = []
    evaluated = []
    # A clock that an evaluation of theirs moves by 4 seconds, and one of
    # ours by 6.
    clock = SimpleNamespace(now=0.0, perf_counter=lambda: clock.now)

    def build(name):
        def calls(burst):
            asked.append((name, burst))
            return [name] * burst

        return calls

    def evaluate(calls):
        evaluated.append(calls)
        clock.now += 4.0 if calls[0] == "theirs" else 6.0

    monkeypatch.setattr(bench, "mx", SimpleNamespace(eval=evaluate))
    monkeypatch.setattr(bench, "time", clock)
    theirs, ours, ratio = bench.paired(build("theirs"), build("ours"), 6, 4)
    # Each sample makes 4 calls and evaluates them together, once: 100 of
    # each layer to warm up, then the pairs.
    samples = 100 + 6
    assert sorted(asked) == sorted([("theirs", 4), ("ours", 4)] * samples)
    assert len(evaluated) == 2 * samples and all(len(c) == 4 for c in evaluated)
    # The pairs alternate which layer goes first.
    timed = [name for name, _ in asked[2 * 100 :]]
    assert timed == ["theirs", "ours", "ours", "theirs"] * 3
    # Microseconds of one call: the sample's time over its 4 calls.
    assert (theirs, ours, ratio) == (1e6, 1.5e6, 1.5)


def test_a_fan_calls_on_one_input_and_a_chain_on_the_last_output(bench):
    seen = []

    def layer(x):
        # 4 inputs to 8 outputs, each the inputs' sum plus one.
        seen.append(x)
        return mx.full((1, 8), mx.sum(x).item() + 1.0)

    x = mx.zeros((1, 4))
    assert len(bench.fan(layer, x)(3)) == 3
    # Three calls, each on x.
    assert len(seen) == 3 and all(given is x for given in seen)
    seen.clear()
    out = bench.chain(layer, x)(3)
    # Each call on the one before's output, cut to 4 inputs.
    assert [given.shape for given in seen] == [(1, 4)] * 3
    assert [given[0, 0].item() for given in seen] == [0.0, 1.0, 5.0]
    assert out.shape == (1, 4) and out[0, 0].item() == 21.0


def test_the_bench_times_bursts_of_16_unless_told(bench):
    args = bench.arguments([])
    assert (args.pairs, args.burst) == (1200, 16)
    args = bench.arguments(["200", "--burst", "1"])
    assert (args.pairs, args.burst) == (200, 1)


@pytest.mark.parametrize(
    "argv", [["0"], ["-3"], ["--burst", "0"], ["5", "--burst", "-1"]]
)
def test_the_bench_refuses_no_pairs_and_no_calls(bench, argv, capsys):
    with pytest.raises(SystemExit):
        bench.arguments(argv)
    assert "is not a count of 1 or more" in capsys.readouterr().err


def test_the_bench_runs_a_shape_in_both_modes(bench, monkeypatch, capsys):
    monkeypatch.setattr(bench, "SHAPES", ((256, 512),))
    monkeypatch.setattr(bench, "BITS", (4,))
    monkeypatch.setattr(bench, "WARM", 2)
    paired, bursts = bench.paired, []

    def counted(theirs, ours, pairs, burst):
        bursts.append((pairs, burst))
        return paired(theirs, ours, pairs, burst)

    monkeypatch.setattr(bench, "paired", counted)
    bench.main(["3", "--burst", "2"])
    # Each mode: the two A/A, oQeL / affine, oQeL / the affine face.
    assert bursts == [(3, 2)] * 8
    lines = capsys.readouterr().out.splitlines()
    rows = [line.split() for line in lines[2:]]
    assert [row[:4] for row in rows] == [
        ["256", "512", "4", "fan"],
        ["256", "512", "4", "chain"],
    ]
    # oQeL / affine, the two A/A, and oQeL / the affine face.
    assert all(len(row) == 10 for row in rows)
    assert all(row[6].startswith("x") and row[9].startswith("x") for row in rows)
