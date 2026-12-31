"""Replay runtime judge observations against the plan and provider receipts."""

from __future__ import annotations

from typing import Any, cast

from invarlock.core.runtime_provider import (
    EvaluationInputPart,
    ModelRuntimeSpec,
    RuntimeExecutionSettings,
    RuntimeScoringRecord,
    artifact_identity_sha256,
    evaluation_input_parts_sha256,
)
from invarlock.core.runtime_provider.offline_profile import permitted_batch
from invarlock.core.runtime_provider.scoring_digests import scoring_records_sha256
from invarlock.judge_measurement_types import JudgeConfig, JudgeMeasurementPlan
from invarlock.runtime_provider_evidence import (
    RuntimeProviderEvidenceError,
    decode_artifact_identity,
    decode_runtime_provider_receipt,
    decode_scoring_observation,
    runtime_provider_evidence_errors,
    runtime_request_binding_errors,
)

from ._contract_support import _fail, _sha256, canonical_payload
from ._plan_contract import render_runtime_prompt
from ._trial_contract import _single_provider_attempt


def _runtime_provider_source_errors(
    source: dict[str, Any],
    plan: dict[str, Any],
    *,
    plan_sha256: str | None = None,
) -> list[str]:
    """Replay one local runtime source without importing its provider."""

    errors: list[str] = []
    raw_spec = source.get("runtime_spec")
    if not isinstance(raw_spec, dict) or set(raw_spec) != {
        "provider_name",
        "model_id",
        "settings",
    }:
        return ["retained runtime judge spec has an unsupported shape"]
    try:
        spec = ModelRuntimeSpec(
            provider_name=raw_spec["provider_name"],
            model_id=raw_spec["model_id"],
            settings=raw_spec["settings"],
        )
        artifact_bytes = canonical_payload(source["artifact_identity"])
        observation_bytes = canonical_payload(source["scoring_observation"])
        receipt_bytes = canonical_payload(source["provider_receipt"])
        artifact = decode_artifact_identity(artifact_bytes)
        observation = decode_scoring_observation(observation_bytes)
        receipt = decode_runtime_provider_receipt(receipt_bytes)
    except (KeyError, TypeError, ValueError, RuntimeProviderEvidenceError) as exc:
        return [f"retained runtime judge evidence is invalid: {str(exc)[:240]}"]

    judge = plan["judge"]
    if spec.provider_name not in {"hf_transformers", "llama_cpp", "vllm_offline"}:
        errors.append("retained runtime judge provider is unsupported")
    if spec.provider_name != judge["provider"]:
        errors.append("retained runtime judge provider differs from the plan")
    if spec.model_id != judge["requested_model"] or judge[
        "approved_resolved_models"
    ] != [spec.model_id]:
        errors.append("retained runtime judge model differs from the plan")
    identity = judge["model_identity"]
    if identity.get("kind") != "local_weights" or identity.get(
        "weights_sha256"
    ) != artifact_identity_sha256(artifact):
        errors.append("retained runtime judge artifact identity differs from the plan")
    if receipt.plugin.distribution != "invarlock":
        errors.append("retained runtime judge provider is not first-party")
    if receipt.outer_image_digest is None:
        errors.append("retained runtime judge lacks a pinned outer image")
    errors.extend(
        runtime_provider_evidence_errors(
            artifact_identity=artifact,
            scoring_observation=observation,
            receipt=receipt,
            scoring_observation_bytes=observation_bytes,
            expected_outer_image_digest=receipt.outer_image_digest,
        )
    )
    errors.extend(
        runtime_request_binding_errors(
            provider_name=spec.provider_name,
            settings=spec.settings,
            artifact_identity=artifact,
            receipt=receipt,
        )
    )
    if (
        "text_causal" not in receipt.capabilities.tasks
        or "exact_match" not in receipt.capabilities.metrics
    ):
        errors.append("retained runtime judge lacks required text capabilities")
    errors.extend(
        _runtime_execution_errors(spec, receipt.execution_settings, judge["config"])
    )
    # Full replay already hashed the supplied plan. A checkpoint checks it here.
    if plan_sha256 is None:
        plan_sha256 = _sha256(canonical_payload(plan))
    if observation.schedule_sha256 != plan_sha256:
        errors.append("retained runtime judge observation differs from the plan")
    aggregate = scoring_records_sha256(observation.records)
    if observation.aggregate_source_sha256 != aggregate:
        errors.append("retained runtime judge observation aggregate is invalid")

    errors.extend(
        _runtime_trial_errors(
            observation.records, source["trials"], plan=cast(JudgeMeasurementPlan, plan)
        )
    )
    return errors


def _runtime_execution_errors(
    spec: ModelRuntimeSpec, execution: RuntimeExecutionSettings, config: JudgeConfig
) -> list[str]:
    """Check both the recorded generation settings and the requested bounds."""
    errors: list[str] = []
    settings = spec.settings
    seed = settings.get("seed")
    batch_size = settings.get("batch_size")
    context_length = settings.get("context_length")
    max_output_tokens = settings.get("max_output_tokens")
    timeout_seconds = settings.get("timeout_seconds")
    if (
        execution.allow_network
        or execution.seed != config["seed"]
        or execution.max_output_tokens != config["max_output_tokens"]
        or config["temperature"] != "0"
        or config["top_p"] != "1"
        or config["reasoning_effort"] is not None
    ):
        errors.append("retained runtime judge generation settings differ from the plan")
    if (
        type(seed) is not int
        or seed != config["seed"]
        or type(max_output_tokens) is not int
        or max_output_tokens != config["max_output_tokens"]
        or type(batch_size) is not int
        or not permitted_batch(spec.provider_name, batch_size)
        or type(context_length) is not int
        or not 1 <= context_length <= 1024 * 1024
        or max_output_tokens > context_length
        or type(timeout_seconds) is not int
        or not 1 <= timeout_seconds <= 604800
    ):
        errors.append("retained runtime judge spec violates strict execution bounds")
    return errors


def _runtime_trial_errors(
    records: tuple[RuntimeScoringRecord, ...],
    trials: object,
    *,
    plan: JudgeMeasurementPlan,
) -> list[str]:
    """Match each scoring record to the prompt and outcome of its retained trial."""

    if not isinstance(trials, list) or len(records) != len(trials):
        return ["retained runtime judge observation coverage is incomplete"]

    errors: list[str] = []
    for index, (record, trial) in enumerate(zip(records, trials, strict=True)):
        if not isinstance(trial, dict):
            errors.append("retained runtime judge trial must be an object")
            continue
        attempt = _single_provider_attempt(trial)
        if attempt is None:
            errors.append("retained runtime judge trial must contain one attempt")
            continue
        request = attempt.get("request")
        if not isinstance(request, dict) or not isinstance(request.get("text"), str):
            errors.append("retained runtime judge request is invalid")
            continue
        prompt = request["text"]
        try:
            runtime_prompt = render_runtime_prompt(plan, prompt.encode("utf-8"))
        except (UnicodeError, ValueError) as exc:
            errors.append(f"retained runtime judge prompt is invalid: {str(exc)[:240]}")
            continue
        part = EvaluationInputPart(
            kind="text",
            role="prompt",
            text=runtime_prompt.decode("utf-8"),
            sha256=_sha256(runtime_prompt),
        )
        source_ref = attempt.get("source")
        if (
            record.record_id != trial.get("trial_id")
            or record.input_sha256 != evaluation_input_parts_sha256((part,))
            or not isinstance(source_ref, dict)
            or source_ref.get("record_index") != index
            or source_ref.get("model_event_id") != record.record_id
        ):
            errors.append("retained runtime judge record does not match its trial")
        if record.status == "ok":
            response = attempt.get("response")
            if (
                attempt.get("status") != "completed"
                or record.output_text is None
                or not isinstance(response, dict)
                or response.get("text") != record.output_text
                or response.get("sha256") != record.output_sha256
            ):
                errors.append("retained runtime judge output differs from its attempt")
        elif (
            attempt.get("status") != "cancelled"
            or attempt.get("response") is not None
            or not isinstance(attempt.get("error"), dict)
        ):
            errors.append("retained runtime judge error differs from its attempt")
    return errors


def _runtime_receipt_identity(source: dict[str, Any]) -> dict[str, Any] | None:
    """Only the scoring observation digest may vary between shard receipts."""
    receipt = source["provider_receipt"]
    if not isinstance(receipt, dict):
        # The receipt decoder rejects malformed first shards. Later shards
        # must match the identity of that first validated receipt.
        return None
    identity = receipt.copy()
    identity.pop("scoring_observation_sha256", None)
    return identity


def _check_runtime_provider_sources(
    runtime_sources: list[dict[str, Any]],
    plan: dict[str, Any],
    *,
    plan_sha256: str | None = None,
) -> None:
    if not runtime_sources:
        return
    judge = plan["judge"]
    config = judge["config"]
    schedule = plan["schedule"]
    if (
        judge["model_identity"]["kind"] != "local_weights"
        or judge["provider"] not in {"hf_transformers", "llama_cpp", "vllm_offline"}
        or judge["approved_resolved_models"] != [judge["requested_model"]]
        or config["temperature"] != "0"
        or config["top_p"] != "1"
        or config["seed"] is None
        or config["reasoning_effort"] is not None
        or schedule["max_attempts"] != 1
        or schedule["retry_on"]
        or schedule["cache"] != "forbid"
    ):
        _fail("runtime judge plan does not satisfy the strict local profile")
    expected_spec = runtime_sources[0]["runtime_spec"]
    expected_artifact = runtime_sources[0]["artifact_identity"]
    expected_receipt = _runtime_receipt_identity(runtime_sources[0])
    for source in runtime_sources:
        receipt = _runtime_receipt_identity(source)
        if (
            source["runtime_spec"] != expected_spec
            or source["artifact_identity"] != expected_artifact
            or receipt != expected_receipt
        ):
            _fail("retained runtime judge shards have inconsistent runtime identity")
        errors = _runtime_provider_source_errors(source, plan, plan_sha256=plan_sha256)
        if errors:
            _fail(errors[0])
