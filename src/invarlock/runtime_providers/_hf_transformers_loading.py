"""Offline Transformers loaders for local model and tokenizer artifacts."""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import cast

from invarlock.evidence_pack_json import StrictJsonError, read_regular_file_bytes
from invarlock.runtime_providers._hf_safetensors_identity import (
    HFSafetensorsIdentityError,
    safetensors_storage_keys,
)


def load_hf_model_with_strict_loading_info(
    loader: Callable[..., object],
    checkpoint: Path,
) -> object:
    """Validate local weight paths before loading, then require complete loader state."""

    # Reject unsafe index references before a native loader can interpret them.
    # The checkpoint must remain immutable through loading and subsequent binding.
    try:
        safetensors_storage_keys(checkpoint)
    except HFSafetensorsIdentityError as exc:
        raise RuntimeError(
            "strict HF checkpoint must use a canonical safetensors layout"
        ) from exc

    loaded = loader(
        str(checkpoint),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        output_loading_info=True,
        dtype="auto",
    )
    if (
        not isinstance(loaded, tuple)
        or len(loaded) != 2
        or not isinstance(loaded[1], Mapping)
    ):
        raise RuntimeError("strict HF loader did not return loading information")
    model, loading_info = loaded
    for name in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        value = loading_info.get(name)
        if not isinstance(value, (list, tuple, set, frozenset)):
            raise RuntimeError("strict HF loader returned invalid loading information")
        if value:
            raise ValueError(
                "strict HF checkpoint loading reported missing, unexpected, "
                "mismatched, or invalid model tensors"
            )
    return model


def _text_generation_model_loader(
    transformers: object,
    checkpoint: Path,
) -> Callable[..., object]:
    """Select a local auto-model class that accepts text-only causal inputs."""

    auto_config = getattr(transformers, "AutoConfig", None)
    config_loader = getattr(auto_config, "from_pretrained", None)
    if not callable(config_loader):
        raise RuntimeError("transformers AutoConfig is unavailable")
    try:
        config = config_loader(
            str(checkpoint),
            local_files_only=True,
            trust_remote_code=False,
        )
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "transformers checkpoint configuration is unavailable"
        ) from exc

    for auto_model_name in (
        "AutoModelForCausalLM",
        "AutoModelForImageTextToText",
    ):
        auto_model = getattr(transformers, auto_model_name, None)
        model_loader = getattr(auto_model, "from_pretrained", None)
        model_mapping = getattr(auto_model, "_model_mapping", None)
        if not callable(model_loader) or model_mapping is None:
            continue
        try:
            supported = config.__class__ in model_mapping
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "transformers text-generation model mapping is unavailable"
            ) from exc
        if supported:
            return cast(Callable[..., object], model_loader)
    raise ValueError(
        "transformers checkpoint architecture does not support text generation"
    )


def load_hf_text_tokenizer(
    loader: Callable[..., object],
    checkpoint: Path,
) -> object:
    """Load one offline tokenizer with architecture-scoped compatibility options."""

    try:
        config = json.loads(
            read_regular_file_bytes(
                checkpoint / "config.json",
                label="HF checkpoint configuration",
                max_bytes=1024 * 1024,
            )
        )
    except (json.JSONDecodeError, StrictJsonError, UnicodeDecodeError) as exc:
        raise RuntimeError("HF checkpoint configuration is unavailable") from exc
    if not isinstance(config, Mapping):
        raise RuntimeError("HF checkpoint configuration is invalid")
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or not model_type:
        raise RuntimeError("HF checkpoint model type is unavailable")
    options: dict[str, object] = {
        "local_files_only": True,
        "trust_remote_code": False,
    }
    if model_type == "mistral3":
        options["fix_mistral_regex"] = True
    return loader(str(checkpoint), **options)


def load_local_text_model(
    checkpoint: Path, *, device_kind: str
) -> tuple[object, object]:
    """Load the authenticated checkpoint for evaluation and return its tokenizer."""

    transformers = importlib.import_module("transformers")
    auto_tokenizer = getattr(transformers, "AutoTokenizer", None)
    tokenizer_from_pretrained = getattr(auto_tokenizer, "from_pretrained", None)
    if not callable(tokenizer_from_pretrained):
        raise RuntimeError("transformers AutoTokenizer is unavailable")
    tokenizer = load_hf_text_tokenizer(tokenizer_from_pretrained, checkpoint)
    model_from_pretrained = _text_generation_model_loader(
        transformers,
        checkpoint,
    )
    model = load_hf_model_with_strict_loading_info(
        model_from_pretrained,
        checkpoint,
    )
    move_to_device = getattr(model, "to", None)
    if not callable(move_to_device):
        raise RuntimeError("loaded HF model does not expose to()")
    model = move_to_device(device_kind)
    evaluate = getattr(model, "eval", None)
    if not callable(evaluate):
        raise RuntimeError("loaded HF model does not expose eval()")
    evaluate()
    return model, tokenizer
