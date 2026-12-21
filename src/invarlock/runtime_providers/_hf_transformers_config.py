"""Compare live model behavior with the authenticated Transformers configuration."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from invarlock.runtime_providers._hf_transformers_identity import (
    _json_safe_tokenizer_value,
)


def _authenticated_behavior_config(
    authenticated_config: object | None,
    *,
    model: object,
    live_config: object,
) -> object:
    """Select the exact authenticated config governing live model execution."""

    if authenticated_config is None:
        raise RuntimeError("strict HF checkpoint configuration is unavailable")
    if authenticated_config.__class__ is live_config.__class__:
        return authenticated_config
    if not (
        getattr(authenticated_config, "model_type", None) == "qwen3_5"
        or getattr(live_config, "model_type", None) == "qwen3_5_text"
    ):
        raise ValueError(
            "strict HF live model config class does not match the checkpoint"
        )
    try:
        config_module = importlib.import_module(
            "transformers.models.qwen3_5.configuration_qwen3_5"
        )
        model_module = importlib.import_module(
            "transformers.models.qwen3_5.modeling_qwen3_5"
        )
        expected_top_config = config_module.Qwen3_5Config
        expected_text_config = config_module.Qwen3_5TextConfig
        expected_vision_config = config_module.Qwen3_5VisionConfig
        expected_model = model_module.Qwen3_5ForCausalLM
    except (AttributeError, ImportError) as exc:
        raise RuntimeError(
            "strict HF native Qwen3.5 compatibility profile is unavailable"
        ) from exc
    text_config = getattr(authenticated_config, "text_config", None)
    vision_config = getattr(authenticated_config, "vision_config", None)
    if not (
        authenticated_config.__class__ is expected_top_config
        and text_config.__class__ is expected_text_config
        and vision_config.__class__ is expected_vision_config
        and live_config.__class__ is expected_text_config
        and model.__class__ is expected_model
        and getattr(authenticated_config, "model_type", None) == "qwen3_5"
        and getattr(text_config, "model_type", None) == "qwen3_5_text"
        and getattr(vision_config, "model_type", None) == "qwen3_5_vision"
        and getattr(live_config, "model_type", None) == "qwen3_5_text"
        and getattr(authenticated_config, "architectures", None)
        == ["Qwen3_5ForConditionalGeneration"]
        and getattr(expected_model, "_keys_to_ignore_on_load_unexpected", None)
        == [r"^mtp.*", r"^model.visual.*"]
    ):
        raise ValueError("strict HF Qwen3.5 causal projection profile is unsupported")
    return text_config


def _drop_inferred_dtypes(
    live: dict[str, object], authenticated: dict[str, object]
) -> None:
    """Ignore inferred dtypes only where the authored config leaves them unset.

    The provider binds live tensor inventories and values independently.
    """

    for key in tuple(authenticated):
        authenticated_value = authenticated[key]
        if key == "dtype" and authenticated_value is None:
            live.pop(key, None)
            authenticated.pop(key)
            continue
        live_value = live.get(key)
        if isinstance(live_value, dict) and isinstance(authenticated_value, dict):
            _drop_inferred_dtypes(live_value, authenticated_value)


def _normalize_fp8_configs(live: object, authenticated: object) -> None:
    """Apply the 5.14.1 FP8 defaults to the private JSON copies only."""

    if not isinstance(live, dict) or not isinstance(authenticated, dict):
        return
    methods = {live.get("quant_method"), authenticated.get("quant_method")}
    if "fp8" not in methods:
        return
    if methods != {"fp8"}:
        raise ValueError(
            "strict HF live model quantization config class does not "
            "match the checkpoint"
        )
    allowed = {
        "activation_scheme",
        "dequantize",
        "fmt",
        "modules_to_not_convert",
        "quant_method",
        "scale_fmt",
        "weight_block_size",
    }
    if not (live.keys() <= allowed and authenticated.keys() <= allowed):
        raise ValueError(
            "strict HF fine-grained FP8 config contains unsupported fields"
        )
    # Only the authored checkpoint may carry the legacy e4m3 marker.
    if "fmt" in live:
        raise ValueError(
            "strict HF live fine-grained FP8 config contains an unsupported legacy field"
        )
    if "fmt" in authenticated and authenticated.pop("fmt") != "e4m3":
        raise ValueError("strict HF fine-grained FP8 legacy format is unsupported")
    for config in (live, authenticated):
        config.setdefault("activation_scheme", "dynamic")
        config.setdefault("dequantize", False)
        config.setdefault("modules_to_not_convert", None)
        config.setdefault("scale_fmt", "float")
        config.setdefault("weight_block_size", [128, 128])


def _require_model_config_match(checkpoint: Path, *, model: object) -> object:
    """Compare the live model config with a fresh offline checkpoint load."""

    transformers = importlib.import_module("transformers")
    auto_config = getattr(transformers, "AutoConfig", None)
    from_pretrained = getattr(auto_config, "from_pretrained", None)
    live_config = getattr(model, "config", None)
    live_to_dict = getattr(live_config, "to_dict", None)
    if not callable(from_pretrained) or not callable(live_to_dict):
        raise RuntimeError("strict HF model configuration is unavailable")
    try:
        authenticated_config = from_pretrained(
            str(checkpoint),
            local_files_only=True,
            trust_remote_code=False,
        )
        if not callable(getattr(authenticated_config, "to_dict", None)):
            raise TypeError
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "strict HF checkpoint configuration could not be authenticated"
        ) from exc
    behavioral_config = _authenticated_behavior_config(
        authenticated_config,
        model=model,
        live_config=live_config,
    )
    try:
        authenticated_to_dict = getattr(behavioral_config, "to_dict", None)
        if not callable(authenticated_to_dict):
            raise TypeError
        live_payload = live_to_dict()
        authenticated_payload = authenticated_to_dict()
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "strict HF checkpoint configuration could not be authenticated"
        ) from exc
    if not isinstance(live_payload, Mapping) or not isinstance(
        authenticated_payload, Mapping
    ):
        raise RuntimeError("strict HF model configuration is unavailable")
    if (
        live_config.__class__.__module__,
        live_config.__class__.__qualname__,
    ) != (
        behavioral_config.__class__.__module__,
        behavioral_config.__class__.__qualname__,
    ):
        raise ValueError(
            "strict HF live model config class does not match the checkpoint"
        )
    normalized_live = cast(dict[str, object], _json_safe_tokenizer_value(live_payload))
    normalized_authenticated = cast(
        dict[str, object], _json_safe_tokenizer_value(authenticated_payload)
    )
    # This locator is not behavioral and differs when an already-created model is
    # saved before being loaded through ``from_pretrained``.
    normalized_live.pop("_name_or_path", None)
    normalized_authenticated.pop("_name_or_path", None)

    _drop_inferred_dtypes(normalized_live, normalized_authenticated)
    _normalize_fp8_configs(
        normalized_live.get("quantization_config"),
        normalized_authenticated.get("quantization_config"),
    )
    if normalized_live != normalized_authenticated:
        raise ValueError(
            "strict HF live model config does not match the authenticated checkpoint"
        )
    return authenticated_config


def _require_model_eval_mode(model: object) -> None:
    modules = getattr(model, "modules", None)
    if not callable(modules):
        raise RuntimeError("strict HF native model does not expose module state")
    try:
        bound_modules = tuple(modules())
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "strict HF native model module state is unavailable"
        ) from exc
    if not bound_modules or any(
        getattr(module, "training", None) is not False for module in bound_modules
    ):
        raise RuntimeError(
            "strict HF causal scoring requires model.eval() for every submodule"
        )
