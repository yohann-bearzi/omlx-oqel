# SPDX-License-Identifier: Apache-2.0
"""README.md states what the code does: the lines it quotes are the code's."""

import json
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from textwrap import indent

import mlx.core as mx
import mlx.nn as nn
import pytest
from omlx import oq

from omlx_oqel import FORMAT, cli, codebook

README = (Path(__file__).parents[1] / "README.md").read_text()
PLUGIN = f"omlx-oqel {version('omlx-oqel')}"


def _blocks(language):
    return re.findall(rf"```{language}\n(.*?)```", README, flags=re.DOTALL)


def test_the_python_it_gives_is_what_the_command_runs(monkeypatch):
    calls = []
    monkeypatch.setattr(
        oq,
        "quantize_oq_streaming",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    (snippet,) = (text for text in _blocks("python") if "quant_format" in text)
    exec(snippet, {"source": "source", "output": "output"})
    cli.main(["source", "output", "--bits", "4"])
    assert len(calls) == 2 and calls[0] == calls[1]


def test_the_python_it_gives_loads_a_checkpoint(source, tmp_path, verified):
    output = tmp_path / "tiny-oQ4eL"
    cli.main([str(source), str(output), "--samples", "4", "--seq-length", "16"])
    (snippet,) = (text for text in _blocks("python") if "load_model" in text)
    # The folder it names is the one its command writes.
    written = "/path/to/model-oQ4eL"
    assert f"omlx-oqel /path/to/source-model {written} --bits 4" in README
    assert snippet.count(f'"{written}"') == 1
    # A fresh reader process needs its own admission for the synthetic family.
    check = (
        "from omlx.formats.linear import FormatLinear, FormatSwitchLinear\n"
        "layers = [layer for _, layer in model.named_modules()"
        " if isinstance(layer, FormatLinear | FormatSwitchLinear)]\n"
        "print(len(layers), sorted({layer.mode for layer in layers}),"
        " list(config['omlx_quant_formats']))\n"
    )
    script = snippet.replace(f'"{written}"', repr(str(output))) + check
    script = (
        "from omlx.formats import testing\n"
        f"with testing.verified(*{verified!r}):\n" + indent(script, "    ")
    )
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    count, rest = done.stdout.strip().splitlines()[-1].split(" ", 1)
    assert int(count) >= 7 and rest == f"{[FORMAT.mode]} {[FORMAT.mode]}"


def test_the_shell_it_gives_has_no_placeholder_that_a_shell_redirects():
    for block in _blocks("sh"):
        assert "<" not in block and ">" not in block, block
    assert "python -m pip install .\n" in "".join(_blocks("sh"))


def test_the_tables_it_names_are_the_ones_the_command_keeps(capsys):
    # oQ refuses a quant format for DeepSeek V4.1, whose tables are the
    # Engram ones: the package never meets them.
    assert "Engram" not in README and "Engram" not in cli.__doc__
    assert "`preserve_ngram_table=True`" in README
    # What oMLX does with Flash-Next's FP8 PLE table today: it reads it as
    # BF16 and writes it so.
    assert "today oMLX writes it in BF16" in README
    assert "in twice the bytes of its FP8" in README
    assert "in BF16, the source's\nFP8 values in twice the bytes" in cli.__doc__
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    usage = " ".join(capsys.readouterr().out.split())
    assert "oMLX reads its FP8 shards as BF16 and writes them so" in usage
    assert "kept as the source has it" not in cli.__doc__
    assert "stays as its lab ships it" not in README


def test_it_does_not_call_the_codec_a_port_of_the_prototype():
    assert "ported bit for bit" not in README
    assert "The codec is the one the codec study chose" in README


def test_it_names_oq_s_own_conditions_for_the_format():
    assert "a multiple of oQ's group size for it (64 or 128) and of 32" in README
    assert "no larger than what oQ quantizes in one piece" in README
    assert "(MXFP4, MXFP8) is passed through as it is" in README


def test_the_record_and_the_log_line_are_this_version_s():
    stated = json.dumps({"oqel": {"plugin": PLUGIN, "contract": FORMAT.contract}})
    record = f'"record": {{"revision": {FORMAT.record()["revision"]}, ...}}'
    assert f'"omlx_quant_formats": {stated[:-2]}, {record}}}}}' in README
    assert f"quant format plugin oqel ({PLUGIN}) registered oqel" in README
    assert '{"bits": 4, "group_size": 64, "mode": "oqel"}' in README


def test_the_format_it_describes_is_the_codebook_s():
    stated = "; ".join(
        f"{', '.join(map(str, table.levels))} at {table.bits}"
        + (" bits" if table.bits == 2 else "")
        for table in FORMAT.spec.tables
    )
    assert f"Flash-Next's routed experts: {stated}." in README
    assert codebook.GROUP == 16
    for tensor in (FORMAT.codes_name, *FORMAT.tensors):
        assert f"| `{tensor}` |" in README
    layout = FORMAT.layout(64, 8, 4, 64)
    assert [str(dtype).removeprefix("mlx.core.") for _, dtype in layout.values()] == [
        row.split("|")[2].strip()
        for row in README.splitlines()
        if row.startswith(("| `codes`", "| `group_scales`", "| `row_scales`"))
    ]


def _bits_per_weight(tensors, n, k):
    return sum(tensor.size * tensor.dtype.size * 8 for tensor in tensors) / (n * k)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_the_size_it_states_is_the_layout_s_and_mlx_s(bits):
    assert "That is bits + 0.5 + 16 / K bits per weight" in README
    assert "(0.00625 bit per weight at K = 2560, 0.025 at K = 640)" in README
    for n, k, more in ((640, 2560, 0.00625), (2560, 640, 0.025)):
        kept = [
            mx.zeros(shape, dtype)
            for shape, dtype in FORMAT.layout(k, n, bits, 64).values()
        ]
        assert _bits_per_weight(kept, n, k) == pytest.approx(
            bits + 0.5 + more, rel=1e-12
        )
    # What MLX keeps of a bfloat16 matrix, as oQe writes it.
    assert "bits + 0.5 in groups of 64 and bits + 0.25 in groups of 128" in README
    dense = nn.Linear(640, 64, bias=False)
    dense.set_dtype(mx.bfloat16)
    for group_size, side in ((64, 0.5), (128, 0.25)):
        affine = dense.to_quantized(group_size=group_size, bits=bits)
        kept = [affine.weight, affine.scales, affine.biases]
        assert _bits_per_weight(kept, 64, 640) == bits + side


def test_the_options_it_names_are_the_command_s(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    usage = capsys.readouterr().out
    for option in re.findall(r"`(--[a-z-]+)`", README):
        assert option in usage, option
    assert {"--bits", "--samples", "--preserve-mtp"} <= set(
        re.findall(r"`(--[a-z-]+)`", README)
    )


def test_the_imatrix_cache_is_where_it_says(source, tmp_path):
    assert "It keeps that in `.oqe_imatrix/` beside the output folder" in README
    (name,) = re.findall(r"`(<source>-oQe-s<samples>-l<length>\.npz)`", README)
    output = tmp_path / "tiny-oQ4eL"
    cli.main([str(source), str(output), "--samples", "4", "--seq-length", "16"])
    for field, value in (("source", source.name), ("samples", 4), ("length", 16)):
        name = name.replace(f"<{field}>", str(value))
    kept = {path.name for path in (tmp_path / ".oqe_imatrix").iterdir()}
    assert "`<source>.verify.reference.npz`" in README
    assert "`<source>.verify.reference.json`" in README
    assert kept == {
        name,
        f"{name}.json",
        f"{source.name}.verify.reference.npz",
        f"{source.name}.verify.reference.json",
    }


# What a process runs before it first uses the formats, and whether the
# registration line then shows on its stderr.
_FIRST_USE = {
    "Python's default logging": ("", False),
    "the line the README gives": ("logging.basicConfig(level=logging.INFO)\n", True),
    "the command": (
        "oq.quantize_oq_streaming = lambda *args, **kwargs: formats.get('oqel')\n"
        "cli.main(['source', 'output'])\n",
        True,
    ),
}


@pytest.mark.parametrize("case", list(_FIRST_USE))
def test_the_registration_line_shows_at_info(case):
    assert "oMLX logs the plugin at INFO when it first uses its formats" in README
    assert "The command below logs at INFO." in README
    assert "the line shows after `logging.basicConfig(level=logging.INFO)`" in README
    setup, shown = _FIRST_USE[case]
    script = (
        "import logging\n"
        "from omlx import formats, oq\n"
        "from omlx_oqel import cli\n"
        f"{setup}"
        "formats.get('oqel')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    line = f"quant format plugin oqel ({PLUGIN}) registered oqel"
    assert (line in done.stderr) is shown, done.stderr
