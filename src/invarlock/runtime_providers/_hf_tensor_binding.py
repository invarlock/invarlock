"""Authenticate safetensors inventory, tensor values, and live model aliases."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from invarlock.runtime_providers._hf_qwen3_5_tensors import (
    _qwen3_5_native_float32_to_bfloat16_keys,
    _qwen3_5_non_executing_checkpoint_keys,
)
from invarlock.runtime_providers._hf_safetensors_identity import (
    HFSafetensorsIdentityError,
    safetensors_storage_keys,
)


def _live_tensor_candidates(key: str, prefix: str | None) -> tuple[str, ...]:
    if prefix is None:
        return (key,)
    prefix_marker = f"{prefix}."
    if not key.startswith(prefix_marker):
        return key, f"{prefix}.{key}"
    suffix = key[len(prefix_marker) :]
    return key, f"{prefix}.language_model.{suffix}", f"{prefix}.text_model.{suffix}"


def _authoritative_checkpoint_key_targets(
    authenticated_keys: set[str],
    *,
    live_state: Mapping[str, object],
    model: object,
) -> dict[str, str]:
    """Apply the exact native Transformers renames used during model loading."""

    model_module = model.__class__.__module__
    if not model_module.startswith("transformers.models."):
        return {key: key for key in authenticated_keys}
    try:
        conversion_mapping = importlib.import_module("transformers.conversion_mapping")
        core_loading = importlib.import_module("transformers.core_model_loading")
        get_mapping = conversion_mapping.get_model_conversion_mapping
        rename_source_key = core_loading.rename_source_key
        weight_renaming = core_loading.WeightRenaming
        weight_converter = core_loading.WeightConverter
        if not callable(get_mapping) or not callable(rename_source_key):
            raise TypeError
        conversions = get_mapping(model)
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "strict HF native checkpoint conversion metadata is unavailable"
        ) from exc
    if not isinstance(conversions, list) or any(
        not isinstance(item, (weight_renaming, weight_converter))
        for item in conversions
    ):
        raise RuntimeError("strict HF native checkpoint conversion metadata is invalid")
    if any(isinstance(item, weight_converter) for item in conversions):
        raise ValueError("strict HF checkpoint requires unsupported tensor conversion")
    renamings = [item for item in conversions if isinstance(item, weight_renaming)]
    targets: dict[str, str] = {}
    sources_by_target: dict[str, str] = {}
    live_snapshot = dict(live_state)
    prefix = getattr(model, "base_model_prefix", None)
    base_model_prefix = prefix if isinstance(prefix, str) else None
    for source in sorted(authenticated_keys):
        try:
            target, converter_pattern = rename_source_key(
                source,
                renamings,
                [],
                base_model_prefix,
                live_snapshot,
            )
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "strict HF native checkpoint key conversion failed"
            ) from exc
        if (
            not isinstance(target, str)
            or not target
            or target != target.strip()
            or converter_pattern is not None
        ):
            raise RuntimeError(
                "strict HF native checkpoint conversion metadata is invalid"
            )
        prior_source = sources_by_target.get(target)
        if prior_source is not None and prior_source != source:
            raise ValueError("strict HF checkpoint key conversion is not one-to-one")
        sources_by_target[target] = source
        targets[source] = target
    return targets


def _tensor_storage_identity(value: object) -> tuple[object, ...] | None:
    try:
        detach = getattr(value, "detach", None)
        if not callable(detach):
            return None
        tensor = detach()
        pointer = tensor.untyped_storage().data_ptr()
        if not pointer:
            return None
        return (
            pointer,
            tensor.storage_offset(),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            str(tensor.dtype),
            str(tensor.device),
        )
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None


def _tensors_share_exact_storage(left: object, right: object) -> bool:
    if left is right:
        return True
    left_identity = _tensor_storage_identity(left)
    return left_identity is not None and left_identity == _tensor_storage_identity(
        right
    )


def _bind_authenticated_live_tensors(
    authenticated_keys: set[str],
    *,
    live_state: Mapping[str, object],
    model: object,
    prefix: str | None,
    authoritative_targets: Mapping[str, str],
) -> dict[str, tuple[tuple[str, object], ...]]:
    get_buffer = getattr(model, "get_buffer", None)
    bindings: dict[str, tuple[tuple[str, object], ...]] = {}
    source_by_live_name: dict[str, str] = {}
    for key in sorted(authenticated_keys):
        matches: list[tuple[str, object]] = []
        authoritative_target = authoritative_targets[key]
        candidates = (
            (authoritative_target,)
            if authoritative_target != key
            else _live_tensor_candidates(key, prefix)
        )
        for candidate in candidates:
            if candidate in live_state:
                matches.append((candidate, live_state[candidate]))
                continue
            if callable(get_buffer):
                try:
                    matches.append((candidate, get_buffer(candidate)))
                except (AttributeError, KeyError):
                    continue
                except (RuntimeError, TypeError, ValueError) as exc:
                    raise RuntimeError(
                        "strict HF native model buffer state is unavailable"
                    ) from exc
        if len(matches) > 1 and any(
            not _tensors_share_exact_storage(matches[0][1], candidate[1])
            for candidate in matches[1:]
        ):
            raise ValueError(
                "strict HF loaded model has an ambiguous authenticated "
                "checkpoint tensor mapping"
            )
        for live_name, _value in matches:
            prior_source = source_by_live_name.get(live_name)
            if prior_source is not None and prior_source != key:
                raise ValueError(
                    "strict HF checkpoint key conversion is not one-to-one"
                )
            source_by_live_name[live_name] = key
        bindings[key] = tuple(matches)
    return bindings


def _verify_authenticated_safetensors(
    checkpoint: Path,
    *,
    authenticated_keys: set[str],
    bindings: Mapping[str, tuple[tuple[str, object], ...]],
    model: object,
    safe_open: Callable[..., Any],
    non_executing_keys: set[str],
    authenticated_config: object | None,
) -> tuple[set[str], list[object]]:
    observed_keys: set[str] = set()
    authenticated_live_names: set[str] = set()
    authenticated_live_tensors: list[object] = []
    native_cast_profile = _qwen3_5_native_float32_to_bfloat16_keys(
        model,
        authenticated_config=authenticated_config,
    )
    allowed_native_casts = native_cast_profile or set()
    observed_native_casts: set[str] = set()
    shards = sorted(checkpoint.glob("*.safetensors"), key=lambda path: path.name)
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                observed_keys.add(key)
                bound_matches = bindings[key]
                if not bound_matches:
                    if key in non_executing_keys:
                        continue
                    raise ValueError(
                        "strict HF loaded model is missing authenticated "
                        "checkpoint tensors"
                    )
                stored = handle.get_tensor(key)
                live = bound_matches[0][1]
                detach = getattr(live, "detach", None)
                if not callable(detach):
                    raise RuntimeError(
                        "strict HF native model state contains a non-tensor value"
                    )
                live_cpu = detach().to(device="cpu").contiguous()
                shape_matches = tuple(stored.shape) == tuple(live_cpu.shape)
                exact_match = (
                    stored.dtype == live_cpu.dtype
                    and shape_matches
                    and bool(stored.equal(live_cpu))
                )
                stored_is_float = bool(
                    stored.is_floating_point() or stored.is_complex()
                )
                live_is_float = bool(
                    live_cpu.is_floating_point() or live_cpu.is_complex()
                )
                native_cast_match = (
                    native_cast_profile is not None
                    and key in allowed_native_casts
                    and str(stored.dtype) == "torch.float32"
                    and str(live_cpu.dtype) == "torch.bfloat16"
                    and shape_matches
                    and bool(stored.to(dtype=live_cpu.dtype).equal(live_cpu))
                )
                if native_cast_profile is not None and (
                    stored_is_float or live_is_float
                ):
                    exact_match = (
                        exact_match
                        and str(stored.dtype) == "torch.bfloat16"
                        and str(live_cpu.dtype) == "torch.bfloat16"
                    )
                if not exact_match and not native_cast_match:
                    raise ValueError(
                        "strict HF loaded model tensors do not match the "
                        "authenticated checkpoint"
                    )
                if native_cast_match:
                    observed_native_casts.add(key)
                authenticated_live_names.update(name for name, _value in bound_matches)
                authenticated_live_tensors.extend(
                    value for _name, value in bound_matches
                )
    if observed_keys != authenticated_keys:
        raise RuntimeError(
            "strict HF checkpoint tensor inventory changed during binding"
        )
    if observed_native_casts and observed_native_casts != allowed_native_casts:
        raise ValueError(
            "strict HF checkpoint native dtype conversion profile is incomplete"
        )
    return authenticated_live_names, authenticated_live_tensors


def _require_complete_live_state(
    live_state: Mapping[str, object],
    *,
    authenticated_names: set[str],
    authenticated_tensors: list[object],
) -> None:
    authenticated_objects = {id(value) for value in authenticated_tensors}
    authenticated_storage = {
        identity
        for value in authenticated_tensors
        if (identity := _tensor_storage_identity(value)) is not None
    }
    unauthenticated = []
    for key, value in live_state.items():
        if key in authenticated_names or id(value) in authenticated_objects:
            continue
        identity = _tensor_storage_identity(value)
        if identity is not None and identity in authenticated_storage:
            continue
        unauthenticated.append(key)
    if unauthenticated:
        raise ValueError(
            "strict HF loaded model contains unauthenticated live model tensors"
        )


def _require_safetensors_match(
    checkpoint: Path,
    *,
    model: object,
    authenticated_config: object | None = None,
) -> None:
    """Authenticate stored tensors and bind every live execution tensor exactly."""

    try:
        from safetensors import safe_open

    except ImportError as exc:  # pragma: no cover - optional dependency boundary
        raise RuntimeError(
            "strict HF artifact binding requires the safetensors runtime"
        ) from exc

    state_dict = getattr(model, "state_dict", None)
    if not callable(state_dict):
        raise RuntimeError("strict HF native model does not expose state_dict")
    try:
        live_state = state_dict()
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeError("strict HF native model state is unavailable") from exc
    if not isinstance(live_state, Mapping):
        raise RuntimeError("strict HF native model state is unavailable")

    try:
        authenticated_keys = safetensors_storage_keys(checkpoint)
    except HFSafetensorsIdentityError as exc:
        raise RuntimeError(
            "strict HF checkpoint must use a canonical safetensors layout"
        ) from exc
    prefix = getattr(model, "base_model_prefix", None)
    authenticated_prefix = (
        prefix if isinstance(prefix, str) and prefix.isidentifier() else None
    )
    authoritative_targets = _authoritative_checkpoint_key_targets(
        authenticated_keys,
        live_state=live_state,
        model=model,
    )
    non_executing_keys = _qwen3_5_non_executing_checkpoint_keys(
        authenticated_keys,
        live_state=live_state,
        model=model,
        authenticated_config=authenticated_config,
    )
    bindings = _bind_authenticated_live_tensors(
        authenticated_keys,
        live_state=live_state,
        model=model,
        prefix=authenticated_prefix,
        authoritative_targets=authoritative_targets,
    )
    authenticated_names, authenticated_tensors = _verify_authenticated_safetensors(
        checkpoint,
        authenticated_keys=authenticated_keys,
        bindings=bindings,
        model=model,
        safe_open=safe_open,
        non_executing_keys=non_executing_keys,
        authenticated_config=authenticated_config,
    )
    _require_complete_live_state(
        live_state,
        authenticated_names=authenticated_names,
        authenticated_tensors=authenticated_tensors,
    )
