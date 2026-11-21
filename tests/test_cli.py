# SPDX-License-Identifier: Apache-2.0
"""The command line: oQe at a level, in the format."""

import json
import logging
from importlib.metadata import entry_points

import pytest
from omlx import oq

from omlx_oqel import FORMAT, OQeLFormat, cli, codebook, fit, sample


def test_the_package_installs_the_command():
    (entry,) = (
        entry
        for entry in entry_points(group="console_scripts")
        if entry.name == "omlx-oqel"
    )
    assert entry.load() is cli.main


def _calls(monkeypatch):
    calls = []
    monkeypatch.setattr(
        oq,
        "quantize_oq_streaming",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    return calls


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_a_level_is_oqe_in_the_format_with_the_tables_kept(monkeypatch, bits):
    calls = _calls(monkeypatch)
    cli.main(["models/source", "models/out", "--bits", str(bits)])
    assert calls == [
        (
            ("models/source", "models/out", bits),
            {"enhanced": True, "quant_format": FORMAT, "preserve_ngram_table": True},
        )
    ]


def test_the_options_are_oq_s(monkeypatch):
    calls = _calls(monkeypatch)
    cli.main(["source", "out"])
    assert calls[0][0] == ("source", "out", 4)
    options = [
        "--samples=32",
        "--seq-length=256",
        "--imatrix-cache=cache.npz",
        "--preserve-mtp",
        "--text-only",
    ]
    cli.main(["source", "out", "--bits=3", *options])
    assert calls[1] == (
        ("source", "out", 3),
        {
            "enhanced": True,
            "quant_format": FORMAT,
            "preserve_ngram_table": True,
            "imatrix_num_samples": 32,
            "imatrix_seq_length": 256,
            "imatrix_cache_path": "cache.npz",
            "preserve_mtp": True,
            "text_only": True,
        },
    )


def test_an_option_given_as_zero_is_passed_on(monkeypatch):
    calls = _calls(monkeypatch)
    cli.main(["source", "out", "--samples", "0", "--seq-length=0"])
    assert calls[0][1] == {
        "enhanced": True,
        "quant_format": FORMAT,
        "preserve_ngram_table": True,
        "imatrix_num_samples": 0,
        "imatrix_seq_length": 0,
    }


@pytest.mark.parametrize("bits", ["1", "5", "2.5", "eight"])
def test_other_levels_are_refused(monkeypatch, capsys, bits):
    calls = _calls(monkeypatch)
    with pytest.raises(SystemExit):
        cli.main(["source", "out", "--bits", bits])
    assert not calls and "--bits" in capsys.readouterr().err


def test_the_command_quantizes_a_tiny_checkpoint(source, tmp_path):
    output = tmp_path / "tiny-oQ3eL"
    arguments = ["--bits", "3", "--samples", "4", "--seq-length", "16"]
    cli.main([str(source), str(output), *arguments])
    config = json.loads((output / "config.json").read_text())
    assert list(config["omlx_quant_formats"]) == ["oqel"]
    modes = [
        entry["mode"]
        for entry in config["quantization"].values()
        if isinstance(entry, dict)
    ]
    assert modes.count("oqel") >= 7


@pytest.mark.parametrize(
    ("options", "cache"),
    [
        (
            ["--samples", "4", "--seq-length", "16"],
            "{root}/.oqe_imatrix/m-oQe-s4-l16.npz",
        ),
        ([], "{root}/.oqe_imatrix/m-oQe-s128-l512.npz"),
        (["--imatrix-cache", "{root}/c.npz"], "{root}/c.npz"),
    ],
)
def test_fit_calibrates_into_oq_s_cache_then_reads_oq_s_offers(
    monkeypatch, tmp_path, options, cache
):
    # The cache is the one the options name, else oQ's own beside the output
    # under oQ's own defaults (quantize_oq_streaming is not replaced: the
    # fit stops first); the calibration and the offers get the run's
    # settings and the same cache, in that order.
    calls = []

    def calibrate(*args, **kwargs):
        calls.append(("calibrate", args, kwargs))
        return oq.OQImatrixData(entries={}, metadata={}, path=args[1])

    def offers(*args, **kwargs):
        calls.append(("offers", args, kwargs))
        return iter(())

    monkeypatch.setattr(oq, "calibrate_oq_streaming", calibrate)
    monkeypatch.setattr(oq, "iter_format_offers", offers)
    options = [option.format(root=tmp_path) for option in options]
    model = str(tmp_path / "m")
    with pytest.raises(ValueError, match="no matrix of 3 bits that oQeL lays out"):
        cli.main([model, str(tmp_path / "out"), "--bits", "3", "--fit", *options])
    settings = (
        {"imatrix_num_samples": 4, "imatrix_seq_length": 16}
        if options[:1] == ["--samples"]
        else {}
    )
    cache = cache.format(root=tmp_path)
    assert calls == [
        ("calibrate", (model, cache, 3), {"preserve_ngram_table": True, **settings}),
        (
            "offers",
            (model, 3, FORMAT),
            {"preserve_ngram_table": True, **settings, "imatrix_cache_path": cache},
        ),
    ]
    assert calls[1][1][2] is FORMAT
    assert not (tmp_path / "out").exists()


def test_the_sample_takes_the_calibration_s_counts_and_oq_s_offers(
    monkeypatch, tmp_path
):
    # The usage that picks a stack's experts is the count of inputs oQe's
    # calibration measured for each, not its sums of squares.
    import numpy as np

    entry = oq.OQImatrixEntry(
        in_sum2=np.ones((8, 64), np.float32), counts=np.arange(8, dtype=np.int64)
    )
    calibration = oq.OQImatrixData(entries={"m.up": entry}, metadata={}, path="c")
    offered = [object()]
    monkeypatch.setattr(oq, "calibrate_oq_streaming", lambda *a, **k: calibration)
    monkeypatch.setattr(oq, "iter_format_offers", lambda *a, **k: iter(offered))
    taken = []

    def matrices(offers, counts, bits):
        taken.append((offers, counts, bits))
        raise ValueError("stop")

    monkeypatch.setattr(sample, "matrices", matrices)
    cache = str(tmp_path / "c.npz")
    with pytest.raises(ValueError, match="stop"):
        cli.main(["m", str(tmp_path / "out"), "--fit", "--imatrix-cache", cache])
    ((offers, counts, bits),) = taken
    assert offers == offered and bits == 4
    assert list(counts) == ["m.up"] and counts["m.up"] is entry.counts


def test_oq_is_handed_the_format_object(monkeypatch):
    calls = _calls(monkeypatch)
    tables = (codebook.Table((-50, -10, 27, 77)), *FORMAT.spec.tables[1:])
    fitted = OQeLFormat(codebook.Layout(tables))
    cli._quantize("source", "out", 2, fitted, {"imatrix_num_samples": 8})
    assert calls == [
        (
            ("source", "out", 2),
            {
                "enhanced": True,
                "quant_format": fitted,
                "preserve_ngram_table": True,
                "imatrix_num_samples": 8,
            },
        )
    ]
    assert calls[0][1]["quant_format"] is fitted


def test_fit_quantizes_in_the_table_it_fitted(source, tmp_path, caplog):
    options = ["--bits", "3", "--samples", "4", "--seq-length", "16"]
    output = tmp_path / "tiny-oQ3eL"
    with caplog.at_level(logging.INFO):
        cli.main([str(source), str(output), *options, "--fit"])
    cache = tmp_path / ".oqe_imatrix" / f"{source.name}-oQe-s4-l16.npz"
    # One calibration: the offers and the quantization reused it.
    said = [
        m.split(" from ")[0] for m in caplog.messages if m.startswith("oQe imatrix: ")
    ]
    assert sum(m.startswith("oQe imatrix: collecting") for m in said) == 1
    assert sum(m.startswith("oQe imatrix: using cache") for m in said) == 2
    settings = {"imatrix_num_samples": 4, "imatrix_seq_length": 16}
    calibration = oq.calibrate_oq_streaming(str(source), str(cache), 3, **settings)
    counts = {name: e.counts for name, e in calibration.entries.items()}
    offers = oq.iter_format_offers(
        str(source), 3, FORMAT, imatrix_cache_path=str(cache), **settings
    )
    offers = list(offers)
    # The offers are the matrices the run then wrote in the format, in its
    # order: those the layout takes, the others written as oQe writes them.
    config = json.loads((output / "config.json").read_text())
    written = [
        name
        for name, entry in config["quantization"].items()
        if isinstance(entry, dict) and entry.get("mode") == FORMAT.mode
    ]
    laid = [
        offer.name.removesuffix(".weight")
        for offer in offers
        if FORMAT.layout(offer.shape[-1], offer.shape[-2], offer.bits, None)
    ]
    assert written == laid
    offers = [offer for offer in offers if offer.bits == 3]
    pairs = sample.matrices(offers, counts, 3)
    # Both layers of the tiny model: four experts of each of its three
    # stacks, and each plain matrix oQ offers at 3 bits.
    plain = sum(len(offer.shape) == 2 for offer in offers)
    assert plain and len(pairs) == 2 * 3 * 4 + plain
    fitted = fit.refit(FORMAT.spec, pairs, 3)
    assert fitted != FORMAT.spec
    table = json.dumps(OQeLFormat(fitted).record()["tables"]["3-bit"])
    said = f"oqel: the 3-bit table fitted to {len(pairs)} matrices: {table}"
    assert said in caplog.messages
    # The checkpoint's record keeps the fitted layout, and reads back to it.
    record = config["omlx_quant_formats"]["oqel"]["record"]
    assert record == OQeLFormat(fitted).record()
    assert FORMAT.accept(record).spec == fitted
