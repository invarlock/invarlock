"""Backend-free validation for the native vLLM text profile."""

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any

from jsonschema import Draft202012Validator, validators

from invarlock.evidence_pack_json import parse_json_bytes
from invarlock.public_contracts import _load_object_contract

from .types import (
    HFSnapshotArtifactIdentity,
    RuntimeProviderCapabilities,
    RuntimeProviderReceipt,
)

NAME = "vllm_offline"
_MAX_NATIVE_BATCH = 64
# JSON Schema accepts 2.0 as an integer. Worker counts, range bounds and
# schedules require JSON integer tokens throughout collection and replay.
PlanValidator = validators.extend(
    Draft202012Validator,
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine(
        "integer", lambda checker, value: type(value) is int
    ),
)


def permitted_batch(provider: str, size: object) -> bool:
    limit = _MAX_NATIVE_BATCH if provider == NAME else 1
    return type(size) is int and 1 <= size <= limit


def batch_requirement(provider: str) -> str:
    if provider == NAME:
        return f"native vLLM requires batch_size from 1 to {_MAX_NATIVE_BATCH} matching the approved profile"
    return "strict paired execution requires batch_size=1"


def workflow_capabilities() -> dict[str, Any]:
    """Return fresh chat-session metadata for offline discovery."""
    return {
        "provider": NAME,
        "tasks": ["chat_text"],
        "sampling": "greedy",
        "parser": "json-call-v1",
        "batch_invariance": False,
        "session_schedulers": ["batch", "continuous-v1"],
        "chunked_prefill": True,
        "network": False,
    }


def capabilities() -> RuntimeProviderCapabilities:
    return RuntimeProviderCapabilities(
        NAME,
        ("hf_snapshot",),
        ("text_causal",),
        ("exact_match",),
        ("container",),
        None,
        None,
    )


def explicit_step_tokens(model: dict[str, Any]) -> int | None:
    """Bound one scheduler step independently of the total live reservation."""
    settings = model["settings"]
    if "chunked_prefill" in settings:
        tokens = settings.get("engine_step_tokens")
        if (
            settings["chunked_prefill"] is not True
            or settings.get("scheduler") != "continuous-v1"
            or settings.get("strict") is not False
            or settings.get("cache") is not False
            or type(tokens) is not int
            or not model["batch_size"]
            <= tokens
            < model["context"]
            <= model["batch_tokens"]
        ):
            raise ValueError("invalid chunked prefill step token limit or profile")
        return tokens
    if "engine_step_tokens" not in settings:
        # The worker uses batch_tokens as its implicit step limit. Preserve
        # legacy plans while requiring one decode token per wider queue slot.
        if (
            model["batch_size"] > _MAX_NATIVE_BATCH
            and model["batch_tokens"] < model["batch_size"]
        ):
            raise ValueError("invalid implicit vLLM engine step token limit")
        return None
    tokens = settings["engine_step_tokens"]
    if (
        settings.get("scheduler") != "continuous-v1"
        or type(tokens) is not int
        or not max(model["context"], model["batch_size"])
        <= tokens
        <= model["batch_tokens"]
    ):
        raise ValueError("invalid continuous vLLM engine step token limit")
    return tokens


def explicit_gemm_warmup(model: dict[str, Any]) -> bool:
    """Only a continuous FP8 profile can explicitly defer DeepGEMM warmup."""
    settings = model["settings"]
    if "deep_gemm_warmup" not in settings:
        return False
    if (
        settings["deep_gemm_warmup"] != "skip"
        or settings.get("scheduler") != "continuous-v1"
        or settings.get("precision") != "fp8"
        or settings.get("strict") is not False
    ):
        raise ValueError("invalid continuous FP8 warmup setting")
    return True


def validate_model(model: dict[str, Any]) -> None:
    if (
        not isinstance(model["settings"], dict)
        or model["provider"] != NAME
        or not re.fullmatch("[a-f0-9]{40,64}", model["revision"])
    ):
        raise ValueError("offline vLLM requires a materialized immutable revision")
    settings = model["settings"]
    # Only the workflow collector supports a wider continuous queue.
    width = model.get("batch_size")
    if type(width) is not int or not 1 <= width <= 512:
        raise ValueError("invalid vLLM batch size")
    if width > _MAX_NATIVE_BATCH and (
        settings.get("scheduler") != "continuous-v1"
        or settings.get("strict") is not False
    ):
        raise ValueError("wide batches require non-strict continuous vLLM scheduling")
    explicit_step_tokens(model)
    explicit_gemm_warmup(model)
    if "token_evidence" in settings and (
        settings["token_evidence"] != "sha256-v1"
        or settings.get("scheduler") != "continuous-v1"
    ):
        raise ValueError("token evidence requires sha256-v1 and continuous scheduling")
    if "batch_invariant" in settings and (
        settings["batch_invariant"] is not True
        or settings.get("scheduler") != "continuous-v1"
        or settings.get("cache") is not False
        or settings.get("strict") is not False
    ):
        raise ValueError(
            "batch invariance requires continuous scheduling with cache and strict mode off"
        )
    if "fp8_scale_dtype" in settings and (
        settings["precision"] != "fp8"
        or settings["fp8_scale_dtype"] not in ("bf16", "fp32")
    ):
        raise ValueError("scale storage type requires an FP8 checkpoint")
    if model["settings"]["strict"] and (
        model["batch_size"] != 1 or model["settings"]["cache"]
    ):
        raise ValueError("strict generation requires isolated single requests")
    if not model["output"] < model["context"] <= model["batch_tokens"]:
        raise ValueError("inconsistent vLLM context or token budget")


def decode(settings: Mapping[str, object]) -> dict[str, Any]:
    raw = settings.get("profile")
    if not isinstance(raw, str) or len(raw) > 16384:
        raise ValueError("a bounded offline model profile is required")
    model = parse_json_bytes(raw.encode(), label="vLLM profile")
    schema = _load_object_contract("workflow_plan.schema.json")
    if not isinstance(model, dict) or not PlanValidator(
        {"$defs": schema["$defs"], "$ref": "#/$defs/model"}
    ).is_valid(model):
        raise ValueError("invalid vLLM profile")
    validate_model(model)
    if "@" not in model["settings"]["image"]:
        raise ValueError("native runtime provider requires an image repository digest")
    if "scheduler" in model["settings"]:
        raise ValueError(
            "continuous scheduling requires the workflow session collector"
        )
    if not permitted_batch(NAME, settings.get("batch_size")):
        raise ValueError(batch_requirement(NAME))
    expected = {
        "profile": raw,
        "context_length": model["context"],
        "seed": model["seed"],
        "batch_size": model["batch_size"],
        "max_output_tokens": model["output"],
        "timeout_seconds": settings.get("timeout_seconds"),
    }
    if (
        settings != expected
        or any(type(v) is not int for k, v in settings.items() if k != "profile")
        or not 1 <= expected["timeout_seconds"] <= 86400
    ):
        raise ValueError("vLLM execution settings differ from the profile")
    return model


def artifact(model: dict[str, Any]) -> HFSnapshotArtifactIdentity:
    return HFSnapshotArtifactIdentity(
        model["model"],
        model["revision"],
        model["artifact"][7:],
        model["settings"]["tokenizer"][7:],
    )


def build_digest(model: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            model, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def receipt_matches(model: dict[str, Any], receipt: RuntimeProviderReceipt) -> bool:
    config = model["settings"]
    backend = receipt.backend
    return (
        receipt.capabilities == capabilities()
        and receipt.artifact_identity == artifact(model)
        and receipt.plugin.distribution == "invarlock"
        and receipt.plugin.name == NAME
        and backend.name == "vllm"
        and backend.version == config["backend"]
        and backend.build_sha256 == build_digest(model)
        and backend.source_sha256 == config["wheel"][7:]
        and backend.binary_sha256 is None
        and not receipt.execution_settings.allow_network
        and receipt.outer_image_digest == config["image"].split("@")[1]
        and receipt.device.device_kind == "cuda"
        and receipt.device.device_name == config["device"]
        and bool(receipt.device.cuda_runtime_version)
    )
