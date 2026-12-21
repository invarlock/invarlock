"""Offline compact checkpoint for the Hugging Face integration examples."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Protocol

import pytest


class _CheckpointTokenizer(Protocol):
    def save_pretrained(self, checkpoint: Path, /) -> object: ...


def build_tiny_tokenizer(
    *, transformers: ModuleType, tokenizers: ModuleType
) -> _CheckpointTokenizer:
    """Build a fresh word-level tokenizer for each offline checkpoint."""
    vocabulary = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        "alpha": 4,
        "beta": 5,
        "target": 6,
        "other": 7,
    }
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocabulary, unk_token="<unk>")
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer: _CheckpointTokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    return tokenizer


def install_tiny_compact_profile(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the real compact-model path with a small offline fixture."""

    def load_model_and_tokenizer(
        *, torch: ModuleType, transformers: ModuleType
    ) -> tuple[object, object]:
        tokenizers = import_module("tokenizers")
        torch.manual_seed(example._SEED)
        tokenizer = build_tiny_tokenizer(
            transformers=transformers, tokenizers=tokenizers
        )
        config = transformers.Qwen3Config(
            vocab_size=8,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
            use_cache=False,
            tie_word_embeddings=False,
        )
        return transformers.Qwen3ForCausalLM(config), tokenizer

    monkeypatch.setattr(
        example.compact_model_profile,
        "load_model_and_tokenizer",
        load_model_and_tokenizer,
    )
