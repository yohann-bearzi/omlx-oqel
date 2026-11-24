# SPDX-License-Identifier: Apache-2.0
"""The tests run against an oMLX that has the plugin installed: nothing here
registers the format. oMLX finds it through the package's entry point.

A float32 reference is float32 on every Mac: MLX multiplies float32 matrices
in TF32 on a GPU with tensor units (an M5 Max: off by about 2^-11 of a row)
unless MLX_ENABLE_TF32 is 0, set here before the suite imports MLX."""

import json
import os

os.environ["MLX_ENABLE_TF32"] = "0"

import mlx.core as mx  # noqa: E402
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3_5_moe
from omlx.formats import testing
from tokenizers import Tokenizer, pre_tokenizers
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast


@pytest.fixture(scope="session", autouse=True)
def verified():
    """oQ reads the synthetic text model and writes a Qwen3.5 MoE checkpoint.
    Admit both model types for tests that exercise the writer and loader."""
    families = ("qwen3_5_moe_text", "qwen3_5_moe")
    with testing.verified(*families):
        yield families


@pytest.fixture(autouse=True)
def dot_defects():
    """Fail a test in which the format's ``dot()`` was defective."""
    with testing.no_dot_defects() as defects:
        yield defects


@pytest.fixture(autouse=True)
def kernel_proofs():
    """Give each test a fresh proof registry (``testing.fresh_proofs``) and
    fail on teardown if any compiled format kernel proof failed or retired."""
    with testing.fresh_proofs() as proofs:
        yield proofs
    failed = [key for key, proof in proofs.items() if proof.failed]
    assert not failed, f"compiled format kernel proof failed: {failed}"


@pytest.fixture
def monkeypatch(dot_defects, kernel_proofs, monkeypatch):
    """Run pytest's monkeypatch inside omlx.formats.testing's blocks so any
    patch is undone before their registries are restored."""
    return monkeypatch


@pytest.fixture(scope="session")
def source(tmp_path_factory):
    """A tiny Qwen3.5 MoE checkpoint in bfloat16, with a tokenizer of
    characters for oQe's calibration corpus."""
    config = {
        "model_type": "qwen3_5_moe_text",
        "hidden_size": 512,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "linear_num_value_heads": 4,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "vocab_size": 64,
        "full_attention_interval": 2,
        "max_position_embeddings": 512,
        "mtp_num_hidden_layers": 0,
        "tie_word_embeddings": False,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "shared_expert_intermediate_size": 256,
        "moe_intermediate_size": 320,
    }
    mx.random.seed(7)
    model = qwen3_5_moe.Model(qwen3_5_moe.ModelArgs.from_dict(config))
    model.set_dtype(mx.bfloat16)
    path = tmp_path_factory.mktemp("source")
    weights = {
        name.removeprefix("language_model."): value
        for name, value in tree_flatten(model.parameters())
    }
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    (path / "config.json").write_text(json.dumps(config))
    characters = "\n etaoinsrhldcumfpgwybvkxjqz0123456789.,;:()[]{}=+-*/_'\"<>#!?&|"
    vocab = {"<unk>": 0, **{c: i + 1 for i, c in enumerate(characters)}}
    assert len(vocab) == config["vocab_size"]
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>"
    ).save_pretrained(path)
    return path
