# SPDX-License-Identifier: Apache-2.0
"""docs/model-card-template.md, the card of a published oQeL checkpoint: its
placeholders, and what it states, rendered for one bit width."""

import re
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import pytest

from omlx_oqel import FORMAT, cli, codebook

ROOT = Path(__file__).parents[1]
TEMPLATE = (ROOT / "docs" / "model-card-template.md").read_text()
README = (ROOT / "README.md").read_text()
# What the publication fills in: the source and the URLs, the build, and the
# publication gate's numbers with their methods.
PLACEHOLDERS = {
    "MODEL_NAME", "SOURCE_REPO", "SOURCE_DIR", "SOURCE_LICENSE", "SOURCE_LICENSE_ID",
    "HF_REPO", "FORK_URL", "PLUGIN_URL", "FORK_REVISION", "PLUGIN_VERSION",
    "LAYOUT_REVISION", "BITS", "LEVELS", "TABLE_ORIGIN", "FIT_OPTION", "SIZE_GB",
    "OQE_SIZE_GB", "KL_CODE", "KL_PROSE", "OQE_KL_CODE", "OQE_KL_PROSE", "PPL",
    "OQE_PPL", "MTP_ACCEPT", "OQE_MTP_ACCEPT", "DECODE_M3U", "DECODE_M5",
    "OQE_DECODE_M3U", "OQE_DECODE_M5", "PREFILL_M3U", "PREFILL_M5",
    "OQE_PREFILL_M3U", "OQE_PREFILL_M5", "KL_METHOD", "PPL_METHOD", "MTP_METHOD",
    "SPEED_METHOD", "NOT_MEASURED", "CURRENT_LIMITS",
}  # fmt: skip


def render(values):
    """The card with every placeholder filled; a KeyError for one not given."""
    return re.sub(r"\{\{([A-Z0-9_]+)\}\}", lambda m: str(values[m[1]]), TEMPLATE)


def _values(bits):
    values = {name: f"<{name.lower()}>" for name in PLACEHOLDERS}
    table = next(t for t in FORMAT.spec.tables if t.bits == bits)
    values.update(
        BITS=bits,
        MODEL_NAME=f"Qwen3.8-Flash-Next-oQ{bits}eL",
        LEVELS=", ".join(map(str, table.levels)),
        PLUGIN_VERSION=version("omlx-oqel"),
        LAYOUT_REVISION=codebook.REVISION,
        FIT_OPTION=" --fit",
    )
    return values


def _blocks(text, language):
    return re.findall(rf"```{language}\n(.*?)```", text, flags=re.DOTALL)


def test_its_placeholders_are_the_publication_s():
    assert set(re.findall(r"\{\{([A-Z0-9_]+)\}\}", TEMPLATE)) == PLACEHOLDERS
    # No other brace survives a rendering.
    assert "{{" not in render(_values(4)) and "}}" not in render(_values(4))


@pytest.mark.parametrize("bits", [4])
def test_rendered_it_opens_on_the_warning_and_states_the_layout(bits):
    card = render(_values(bits))
    front, body = card.split("---\n", 2)[1:]
    assert "base_model: <source_repo>" in front and "license: " in front
    assert body.lstrip().startswith(
        "# Qwen3.8-Flash-Next-oQ4eL\n\n> [!WARNING]\n> **Experimental.**"
    )
    assert "not upstream yet (<fork_url>, branch `quant-plugins-poc`)" in body
    assert f"layout (revision {codebook.REVISION})" in body
    # The layout it states is the format's.
    layout = FORMAT.layout(2560, 1280, bits, 64)
    assert (
        layout["row_scales"][1] == mx.bfloat16 and "one bfloat16 scale per row" in body
    )
    assert (
        codebook.GROUP == 16 and "groups of 16 weights with a scale byte each" in body
    )
    assert (
        "-110, -84, -66, -50, -37, -25, -14, -3, 9, 21, 35, 49, 65, 82, 101, 127"
        in body
    )
    assert f"quantized to **oQ{bits}eL** with omlx-oqel {version('omlx-oqel')}" in body
    # The command it reproduces with is the plugin's.
    (command,) = (b for b in _blocks(body, "sh") if b.startswith("omlx-oqel "))
    assert command.split()[3:] == ["--bits", str(bits), "--fit"]


def test_the_options_it_names_are_the_command_s(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    usage = capsys.readouterr().out
    (command,) = (b for b in _blocks(TEMPLATE, "sh") if b.startswith("omlx-oqel "))
    options = [word for word in command.split() if word.startswith("--")]
    assert options == ["--bits"] and all(option in usage for option in options)
    assert "--fit" in usage


def test_its_install_is_the_readme_s_with_the_urls_left_to_fill():
    (readme_setup,) = (b for b in _blocks(README, "sh") if "venv" in b)
    (install,) = (b for b in _blocks(TEMPLATE, "sh") if "venv" in b)
    fork = re.search(r"https://\S+omlx\.git", readme_setup)[0]
    readme_lines = readme_setup.replace(fork, "{{FORK_URL}} omlx").splitlines()
    assert install.splitlines()[:4] == readme_lines
    assert install.splitlines()[4:] == [
        "git clone {{PLUGIN_URL}} omlx-oqel",
        "python -m pip install ./omlx-oqel",
        "hf download {{HF_REPO}} --local-dir ./models/{{MODEL_NAME}}",
    ]
    # The Python it gives to load is the README's, on the downloaded folder.
    (load,) = (b for b in _blocks(TEMPLATE, "python"))
    (readme_load,) = (b for b in _blocks(README, "python") if "load_model" in b)
    assert load == readme_load.replace(
        "/path/to/model-oQ4eL", "./models/{{MODEL_NAME}}"
    )


def test_every_number_it_reports_has_its_method_and_its_oqe_twin():
    for metric in (
        "KL_CODE",
        "KL_PROSE",
        "PPL",
        "MTP_ACCEPT",
        "DECODE_M3U",
        "DECODE_M5",
        "PREFILL_M3U",
        "PREFILL_M5",
    ):
        assert f"{{{{OQE_{metric}}}}}" in TEMPLATE, metric
    for method in ("KL_METHOD", "PPL_METHOD", "MTP_METHOD", "SPEED_METHOD"):
        assert f": {{{{{method}}}}}\n" in TEMPLATE, method
    assert "## Not measured\n\n{{NOT_MEASURED}}\n" in TEMPLATE
    # A speed loss above 2% at equal bytes is disclosed with its cause.
    assert "## Current limits\n\n{{CURRENT_LIMITS}}\n" in TEMPLATE
    assert "above 2% against oQ{{BITS}}e at equal bytes" in TEMPLATE
    assert "its measured cause and what would remove it" in TEMPLATE
