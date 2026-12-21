"""Native Qwen3.5 exceptions to exact checkpoint tensor binding."""

from __future__ import annotations

import importlib
from collections.abc import Mapping

from invarlock.runtime_providers._hf_transformers_config import (
    _authenticated_behavior_config,
)

_QWEN3_5_NON_EXECUTING_MTP_KEYS = frozenset(
    {
        "mtp.fc.weight",
        "mtp.layers.0.input_layernorm.weight",
        "mtp.layers.0.mlp.down_proj.weight",
        "mtp.layers.0.mlp.gate_proj.weight",
        "mtp.layers.0.mlp.up_proj.weight",
        "mtp.layers.0.post_attention_layernorm.weight",
        "mtp.layers.0.self_attn.k_norm.weight",
        "mtp.layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.self_attn.q_norm.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight",
        "mtp.norm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
    }
)


def _native_model_classes() -> tuple[type[object], type[object]]:
    try:
        module = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
        return module.Qwen3_5ForCausalLM, module.Qwen3_5ForConditionalGeneration
    except (AttributeError, ImportError) as exc:
        raise RuntimeError(
            "strict HF native Qwen3.5 compatibility profile is unavailable"
        ) from exc


def _qwen3_5_non_executing_checkpoint_keys(
    authenticated_keys: set[str],
    *,
    live_state: Mapping[str, object],
    model: object,
    authenticated_config: object | None = None,
) -> set[str]:
    """Recognize authenticated Qwen3.5 tensors excluded from causal execution."""

    mtp_keys = {key for key in authenticated_keys if key.startswith("mtp.")}
    candidate_visual_keys = {
        key for key in authenticated_keys if key.startswith("model.visual.")
    }
    if not mtp_keys and not candidate_visual_keys:
        return set()
    expected_causal_class, expected_multimodal_class = _native_model_classes()
    model_class = model.__class__
    config = getattr(model, "config", None)
    accepted_native_profiles = (
        (
            expected_causal_class,
            "qwen3_5_text",
            [r"^mtp.*", r"^model.visual.*"],
        ),
        (
            expected_multimodal_class,
            "qwen3_5",
            [r"^mtp.*"],
        ),
    )
    accepted_profile = next(
        (
            native_class
            for native_class, model_type, ignored_keys in accepted_native_profiles
            if model_class is native_class
            and getattr(config, "model_type", None) == model_type
            and getattr(model_class, "_keys_to_ignore_on_load_unexpected", None)
            == ignored_keys
        ),
        None,
    )
    if accepted_profile is None or (
        mtp_keys and mtp_keys != _QWEN3_5_NON_EXECUTING_MTP_KEYS
    ):
        raise ValueError(
            "strict HF checkpoint contains an unsupported non-executing "
            "tensor inventory"
        )
    visual_keys = (
        candidate_visual_keys if accepted_profile is expected_causal_class else set()
    )
    if visual_keys:
        projected_config = _authenticated_behavior_config(
            authenticated_config,
            model=model,
            live_config=config,
        )
        if (
            accepted_profile is not expected_causal_class
            or authenticated_config is None
            or projected_config is authenticated_config
        ):
            raise ValueError(
                "strict HF checkpoint contains an unsupported non-executing "
                "tensor inventory"
            )

    def names_from(method_name: str) -> tuple[str, ...]:
        method = getattr(model, method_name, None)
        if not callable(method):
            raise RuntimeError("strict HF native model state is unavailable")
        try:
            entries = tuple(method())
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            raise RuntimeError("strict HF native model state is unavailable") from exc
        names: list[str] = []
        for entry in entries:
            if (
                not isinstance(entry, tuple)
                or len(entry) != 2
                or not isinstance(entry[0], str)
            ):
                raise RuntimeError("strict HF native model state is unavailable")
            names.append(entry[0])
        return tuple(names)

    live_names = set(live_state)
    live_names.update(names_from("named_parameters"))
    live_names.update(names_from("named_buffers"))
    live_names.update(names_from("named_modules"))
    if any(name == "mtp" or name.startswith("mtp.") for name in live_names) or (
        visual_keys
        and any(
            name == "model.visual" or name.startswith("model.visual.")
            for name in live_names
        )
    ):
        raise ValueError(
            "strict HF non-executing checkpoint tensors overlap live model state"
        )
    return mtp_keys | visual_keys


def _qwen3_5_native_float32_to_bfloat16_keys(
    model: object,
    *,
    authenticated_config: object | None,
) -> set[str] | None:
    """Return the exact native mixed-dtype inventory cast by Transformers."""

    config = getattr(model, "config", None)
    config_model_type = getattr(config, "model_type", None)
    if config_model_type not in {"qwen3_5", "qwen3_5_text"}:
        return None
    expected_causal_class, expected_multimodal_class = _native_model_classes()
    if authenticated_config is None:
        raise RuntimeError(
            "strict HF native Qwen3.5 authenticated configuration is unavailable"
        )
    if model.__class__ is expected_multimodal_class:
        text_config = getattr(config, "text_config", None)
        authenticated_text_config = getattr(authenticated_config, "text_config", None)
        if (
            authenticated_config.__class__ is not config.__class__
            or authenticated_text_config.__class__ is not text_config.__class__
            or getattr(authenticated_config, "model_type", None) != "qwen3_5"
            or getattr(authenticated_text_config, "model_type", None) != "qwen3_5_text"
        ):
            raise ValueError(
                "strict HF native Qwen3.5 authenticated configuration is unsupported"
            )
        source_prefix = "model.language_model"
        live_dtype = str(getattr(config, "dtype", None)).removeprefix("torch.")
        live_text_dtype = str(getattr(text_config, "dtype", None)).removeprefix(
            "torch."
        )
    elif model.__class__ is expected_causal_class:
        projected_config = _authenticated_behavior_config(
            authenticated_config,
            model=model,
            live_config=config,
        )
        if projected_config is authenticated_config:
            return None
        text_config = config
        authenticated_text_config = projected_config
        source_prefix = "model.language_model"
        live_dtype = str(getattr(config, "dtype", None)).removeprefix("torch.")
        live_text_dtype = live_dtype
    else:
        raise ValueError("strict HF native Qwen3.5 model class is unsupported")
    authenticated_dtype_value = getattr(authenticated_config, "dtype", None)
    authenticated_dtype = str(authenticated_dtype_value).removeprefix("torch.")
    authenticated_text_dtype = str(
        getattr(authenticated_text_config, "dtype", None)
    ).removeprefix("torch.")
    if (
        authenticated_dtype_value is not None and authenticated_dtype != "bfloat16"
    ) or authenticated_text_dtype != "bfloat16":
        if live_dtype == "bfloat16" or live_text_dtype == "bfloat16":
            raise ValueError(
                "strict HF native Qwen3.5 bfloat16 materialization is not "
                "authorized by the checkpoint configuration"
            )
        return None
    if live_dtype != "bfloat16" or live_text_dtype != "bfloat16":
        raise ValueError(
            "strict HF native Qwen3.5 bfloat16 materialization was not preserved"
        )
    if (
        getattr(authenticated_config, "quantization_config", None) is not None
        or getattr(config, "quantization_config", None) is not None
        or bool(getattr(model, "is_quantized", False))
        or getattr(model, "hf_quantizer", None) is not None
    ):
        raise ValueError(
            "strict HF native Qwen3.5 dtype conversion requires an "
            "unquantized checkpoint"
        )
    dtype_plan_loader = getattr(model, "_get_dtype_plan", None)
    if not callable(dtype_plan_loader):
        raise RuntimeError("strict HF native model dtype plan is unavailable")
    try:
        dtype_plan = dtype_plan_loader(getattr(authenticated_config, "dtype", None))
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeError("strict HF native model dtype plan is unavailable") from exc
    if not isinstance(dtype_plan, Mapping) or dtype_plan:
        raise ValueError(
            "strict HF native Qwen3.5 dtype conversion plan is unsupported"
        )
    layer_count = getattr(authenticated_text_config, "num_hidden_layers", None)
    layer_types = getattr(authenticated_text_config, "layer_types", None)
    if (
        isinstance(layer_count, bool)
        or not isinstance(layer_count, int)
        or layer_count <= 0
        or not isinstance(layer_types, (list, tuple))
        or len(layer_types) != layer_count
        or any(
            layer_type not in {"linear_attention", "full_attention"}
            for layer_type in layer_types
        )
    ):
        raise ValueError("strict HF native Qwen3.5 dtype conversion profile is invalid")
    return {
        f"{source_prefix}.layers.{index}.linear_attn.{suffix}"
        for index, layer_type in enumerate(layer_types)
        if layer_type == "linear_attention"
        for suffix in ("A_log", "norm.weight")
    }
