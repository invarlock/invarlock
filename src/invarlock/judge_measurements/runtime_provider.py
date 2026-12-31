"""Offline judge collection through authenticated first-party runtime providers."""

from __future__ import annotations

import hashlib
from contextlib import closing
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import Any, cast

from invarlock.core.runtime_provider import (
    EvaluationBatch,
    EvaluationInputPart,
    EvaluationRecord,
    ModelArtifactIdentity,
    ModelRuntimeSpec,
    RuntimeArtifactResources,
    RuntimeProvider,
    RuntimeScoringRecord,
    RuntimeSession,
    artifact_identity_sha256,
    evaluation_input_parts_sha256,
)
from invarlock.core.runtime_provider.offline_profile import permitted_batch
from invarlock.core.runtime_provider.scoring_digests import scoring_records_sha256
from invarlock.evidence_pack_json import parse_json_bytes, read_regular_file_bytes
from invarlock.filesystem.atomic_file import write_file_no_replace
from invarlock.judge_measurement_types import (
    JudgeMeasurementPlan,
    JudgeMeasurements,
)
from invarlock.runtime_provider_evidence import (
    encode_artifact_identity,
    encode_runtime_provider_receipt,
    encode_scoring_observation,
    runtime_provider_evidence_errors,
    runtime_request_binding_errors,
)
from invarlock.runtime_security_helpers import (
    network_allowed,
    remote_code_allowed,
    strict_container_boundary_present,
    third_party_plugins_allowed,
)

from ._plan_contract import _validate_frozen_answer_bindings
from ._retained import RetainedTrials, parse_rating, planned_trial
from ._runtime_contract import _runtime_provider_source_errors
from ._trial_contract import _check_attempts, _validate_measurement_trial_shape
from .contracts import (
    JUDGE_REQUEST_MAX_BYTES,
    MEASUREMENTS_MAX_BYTES,
    RUNTIME_PROVIDER_SOURCE_FORMAT,
    canonical_payload,
    measurement_plan_digest,
    render_judge_request,
    render_runtime_prompt,
    validate_measurement_plan,
    validate_measurements,
)

_SUPPORTED_PROVIDERS = frozenset({"hf_transformers", "llama_cpp", "vllm_offline"})
RUNTIME_PROVIDER_COLLECTION_PROFILE = "runtime-provider-text-frozen-answer-v1"
_SOURCE_MAX_BYTES = 16 * 1024 * 1024
# A source is embedded as a JSON string and its trial is repeated in the outer
# contract. Reserving twice the source maximum plus one source maximum for the
# repeated trial is deliberately conservative and makes final serialization
# admission-safe even for escape-heavy model output.
_RETAINED_BYTES_PER_TRIAL = 3 * _SOURCE_MAX_BYTES
_MEASUREMENTS_ENVELOPE_BYTES = 1024 * 1024
_MAX_CONTEXT_LENGTH = 1024 * 1024
_MAX_TIMEOUT_SECONDS = 604800


class RuntimeProviderJudgeError(ValueError):
    """A local judge cannot be collected under the strict runtime profile."""


@dataclass(frozen=True)
class RuntimeProviderJudgeOptions:
    """Bounded retained-source identity for one local collection."""

    source_id: str = "runtime-provider-judge"
    scorer_id: str = "judge"
    checkpoint_directory: Path | None = None

    def validate(self) -> None:
        for label, value in (
            ("source_id", self.source_id),
            ("scorer_id", self.scorer_id),
        ):
            if (
                not isinstance(value, str)
                or not 1 <= len(value) <= 128
                or any(
                    ord(character) < 32 or ord(character) == 127 for character in value
                )
            ):
                raise RuntimeProviderJudgeError(
                    f"runtime judge {label} must be a bounded printable identifier"
                )
        if self.checkpoint_directory is not None and not isinstance(
            self.checkpoint_directory, Path
        ):
            raise RuntimeProviderJudgeError(
                "runtime judge checkpoint_directory must be a Path"
            )


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _decoded_object(payload: bytes, *, label: str) -> dict[str, Any]:
    value = parse_json_bytes(payload, label=label)
    if not isinstance(value, dict):  # pragma: no cover - typed encoders guarantee this
        raise RuntimeProviderJudgeError(f"{label} must encode an object")
    return cast(dict[str, Any], value)


def _runtime_spec(spec: ModelRuntimeSpec) -> dict[str, Any]:
    return {
        "provider_name": spec.provider_name,
        "model_id": spec.model_id,
        "settings": dict(spec.settings),
    }


def _checkpoint_identity(
    *,
    plan_digest: str,
    spec: ModelRuntimeSpec,
    resources: RuntimeArtifactResources,
    artifact_digest: str,
    options: RuntimeProviderJudgeOptions,
) -> bytes:
    return canonical_payload(
        {
            "format": "invarlock/runtime-provider-judge-checkpoint-v1",
            "plan_sha256": plan_digest,
            "runtime_spec": _runtime_spec(spec),
            "artifact_identity_sha256": artifact_digest,
            "outer_image_digest": resources.container_image_digest,
            "device_kind": resources.device_kind,
            "source_id": options.source_id,
            "scorer_id": options.scorer_id,
        }
    )


def _admission(index: int) -> bytes:
    return canonical_payload(
        {"format": "invarlock/runtime-provider-judge-admission-v1", "batch": index + 1}
    )


def _read_admitted_result(
    index: int, admission_path: Path, result_path: Path
) -> dict[str, Any]:
    """Require matching admission before reading a retained batch result."""
    if not admission_path.exists():
        raise RuntimeProviderJudgeError(
            "runtime judge checkpoint result lacks prior admission"
        )
    admission = read_regular_file_bytes(
        admission_path,
        label="runtime judge checkpoint admission",
        max_bytes=1024,
    )
    if admission != _admission(index):
        raise RuntimeProviderJudgeError("runtime judge checkpoint admission is invalid")
    raw = read_regular_file_bytes(
        result_path,
        label="runtime judge checkpoint result",
        max_bytes=_SOURCE_MAX_BYTES,
    )
    decoded = parse_json_bytes(raw, label="runtime judge checkpoint result")
    if not isinstance(decoded, dict):
        raise RuntimeProviderJudgeError(
            "runtime judge checkpoint result must be an object"
        )
    if canonical_payload(decoded) != raw:
        raise RuntimeProviderJudgeError(
            "runtime judge checkpoint result must use canonical JSON"
        )
    return cast(dict[str, Any], decoded)


def _prepare_checkpoint(
    options: RuntimeProviderJudgeOptions, identity: bytes, *, batch_count: int
) -> list[dict[str, Any]]:
    directory = options.checkpoint_directory
    if directory is None:
        return []
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        metadata = directory.stat(follow_symlinks=False)
    except OSError as exc:
        raise RuntimeProviderJudgeError(
            "runtime judge checkpoint directory is unavailable"
        ) from exc
    if not directory.is_dir() or metadata.st_mode & 0o077:
        raise RuntimeProviderJudgeError(
            "runtime judge checkpoint directory must be private (0700)"
        )
    identity_path = directory / "identity.json"
    if identity_path.exists():
        observed = read_regular_file_bytes(
            identity_path,
            label="runtime judge checkpoint identity",
            max_bytes=1024 * 1024,
        )
        if observed != identity:
            raise RuntimeProviderJudgeError(
                "runtime judge checkpoint belongs to a different collection"
            )
    else:
        write_file_no_replace(identity_path, identity)
    allowed_names = {"identity.json"}
    for index in range(batch_count):
        suffix = f"{index + 1:06d}.json"
        allowed_names.update({f"admission-{suffix}", f"result-{suffix}"})
    try:
        observed_names = {entry.name for entry in directory.iterdir()}
    except OSError as exc:
        raise RuntimeProviderJudgeError(
            "runtime judge checkpoint directory cannot be enumerated"
        ) from exc
    unexpected = observed_names - allowed_names
    if unexpected:
        raise RuntimeProviderJudgeError(
            "runtime judge checkpoint contains an unexpected entry"
        )
    completed: list[dict[str, Any]] = []
    gap = False
    for index in range(batch_count):
        suffix = f"{index + 1:06d}.json"
        result_path = directory / f"result-{suffix}"
        admission_path = directory / f"admission-{suffix}"
        if gap and (result_path.exists() or admission_path.exists()):
            raise RuntimeProviderJudgeError(
                "runtime judge checkpoint contains a non-contiguous shard"
            )
        if result_path.exists():
            completed.append(_read_admitted_result(index, admission_path, result_path))
            continue
        if admission_path.exists():
            raise RuntimeProviderJudgeError(
                "runtime judge has an admitted inference without a retained result; "
                "the outcome is ambiguous and cannot be retried"
            )
        gap = True
    return completed


def _source_id(options: RuntimeProviderJudgeOptions, index: int, count: int) -> str:
    return (
        options.source_id
        if count == 1
        else f"{options.source_id[:115]}-{index + 1:06d}"
    )


_PendingTrial = tuple[dict[str, Any], bytes, EvaluationRecord]


def _restore_checkpoint(
    identity: bytes,
    *,
    pending: list[tuple[_PendingTrial, ...]],
    plan: JudgeMeasurementPlan,
    spec: ModelRuntimeSpec,
    resources: RuntimeArtifactResources,
    options: RuntimeProviderJudgeOptions,
) -> list[dict[str, Any]]:
    """Authenticate every cached batch before allowing more work."""
    sources = _prepare_checkpoint(options, identity, batch_count=len(pending))
    required_source = {
        "format",
        "runtime_spec",
        "artifact_identity",
        "scoring_observation",
        "provider_receipt",
        "trials",
    }
    for index, source in enumerate(sources):
        if (
            set(source) != required_source
            or source.get("format") != RUNTIME_PROVIDER_SOURCE_FORMAT
        ):
            raise RuntimeProviderJudgeError(
                "runtime judge checkpoint source has an unsupported shape"
            )
        if source["runtime_spec"] != _runtime_spec(spec):
            raise RuntimeProviderJudgeError(
                "runtime judge checkpoint spec differs from the current request"
            )
        errors = _runtime_provider_source_errors(source, cast(dict[str, Any], plan))
        if errors:
            raise RuntimeProviderJudgeError(errors[0])
        receipt = cast(dict[str, Any], source["provider_receipt"])
        device = receipt.get("device")
        if (
            receipt.get("outer_image_digest") != resources.container_image_digest
            or not isinstance(device, dict)
            or device.get("device_kind") != resources.device_kind
        ):
            raise RuntimeProviderJudgeError(
                "runtime judge checkpoint execution resources differ from the current request"
            )
        trials = source.get("trials")
        if not isinstance(trials, list) or len(trials) != len(pending[index]):
            raise RuntimeProviderJudgeError(
                "runtime judge checkpoint source has incorrect coverage"
            )
        for position, (trial, scheduled) in enumerate(
            zip(trials, pending[index], strict=True)
        ):
            if not isinstance(trial, dict):
                raise RuntimeProviderJudgeError(
                    "runtime judge checkpoint trial must be an object"
                )
            try:
                _validate_measurement_trial_shape(trial)
            except ValueError as exc:
                raise RuntimeProviderJudgeError(str(exc)) from exc
            expected, request, _ = scheduled
            for name, value in expected.items():
                if trial.get(name) != value:
                    raise RuntimeProviderJudgeError(
                        "runtime judge checkpoint trial differs from its planned shard"
                    )
            source_id = _source_id(options, index, len(pending))
            try:
                _check_attempts(
                    trial,
                    plan=cast(dict[str, Any], plan),
                    source_ids={source_id},
                    expected_request_sha256=_sha256(request),
                )
            except ValueError as exc:
                raise RuntimeProviderJudgeError(str(exc)) from exc
            attempts = trial.get("attempts")
            if (
                not isinstance(attempts, list)
                or len(attempts) != 1
                or attempts[0].get("source")
                != {
                    "source_id": source_id,
                    "scorer_id": options.scorer_id,
                    "model_event_id": trial["trial_id"],
                    "record_index": position,
                    "attempt_index": 0,
                }
            ):
                raise RuntimeProviderJudgeError(
                    "runtime judge checkpoint source mapping is invalid"
                )

    return sources


def _admit_trial(
    options: RuntimeProviderJudgeOptions, index: int, retained_bytes: int
) -> None:
    if (
        retained_bytes + _RETAINED_BYTES_PER_TRIAL + _MEASUREMENTS_ENVELOPE_BYTES
        > MEASUREMENTS_MAX_BYTES
    ):
        raise RuntimeProviderJudgeError(
            "runtime judge retained capacity was exhausted before the next "
            "inference admission; completed checkpoint shards remain durable"
        )
    if options.checkpoint_directory is None:
        return
    write_file_no_replace(
        options.checkpoint_directory / f"admission-{index + 1:06d}.json",
        _admission(index),
    )


def _retain_trial(
    options: RuntimeProviderJudgeOptions, index: int, source: dict[str, Any]
) -> bytes:
    encoded = canonical_payload(source)
    if len(encoded) > _SOURCE_MAX_BYTES:
        raise RuntimeProviderJudgeError(
            f"runtime judge retained source exceeds {_SOURCE_MAX_BYTES} bytes"
        )
    if options.checkpoint_directory is not None:
        write_file_no_replace(
            options.checkpoint_directory / f"result-{index + 1:06d}.json", encoded
        )
    return encoded


def _local_plan_constraints(
    plan: JudgeMeasurementPlan,
    *,
    spec: ModelRuntimeSpec,
    artifact_digest: str,
) -> None:
    judge = plan["judge"]
    config = judge["config"]
    schedule = plan["schedule"]
    if spec.provider_name not in _SUPPORTED_PROVIDERS:
        raise RuntimeProviderJudgeError(
            "runtime judge provider must be hf_transformers or llama_cpp or vllm_offline"
        )
    if judge["provider"] != spec.provider_name:
        raise RuntimeProviderJudgeError(
            "runtime judge provider differs from the approved plan"
        )
    if judge["requested_model"] != spec.model_id or judge[
        "approved_resolved_models"
    ] != [spec.model_id]:
        raise RuntimeProviderJudgeError(
            "runtime judge model must be the sole approved resolved model"
        )
    identity = judge["model_identity"]
    if identity != {"kind": "local_weights", "weights_sha256": artifact_digest}:
        raise RuntimeProviderJudgeError(
            "runtime judge plan must bind the complete artifact identity digest"
        )
    if (
        config["temperature"] != "0"
        or config["top_p"] != "1"
        or config["reasoning_effort"] is not None
        or config["seed"] is None
    ):
        raise RuntimeProviderJudgeError(
            "runtime judge requires temperature=0, top_p=1, an explicit seed, "
            "and reasoning_effort=null"
        )
    if (
        schedule["max_attempts"] != 1
        or schedule["retry_on"]
        or schedule["cache"] != "forbid"
    ):
        raise RuntimeProviderJudgeError(
            "runtime judge requires one uncached attempt without retries"
        )


def validate_runtime_provider_collection(
    configuration: dict[str, Any], plan: JudgeMeasurementPlan
) -> dict[str, int]:
    """Validate closed local collection reserves without loading a model."""

    if set(configuration) != {"profile", "max_calls", "max_output_tokens"}:
        raise RuntimeProviderJudgeError(
            "runtime judge collection must contain profile, max_calls, and "
            "max_output_tokens"
        )
    if configuration["profile"] != RUNTIME_PROVIDER_COLLECTION_PROFILE:
        raise RuntimeProviderJudgeError("unsupported runtime judge collection profile")
    limits: dict[str, int] = {}
    for name, maximum in (("max_calls", 200_000), ("max_output_tokens", 10**12)):
        value = configuration[name]
        if type(value) is not int or not 1 <= value <= maximum:
            raise RuntimeProviderJudgeError(
                f"runtime judge {name} must be a bounded positive integer"
            )
        limits[name] = value
    expected = plan["schedule"]["expected_trials"]
    if expected > 1000 * 16:
        raise RuntimeProviderJudgeError(
            "runtime judge schedule exceeds 1000 bounded sources"
        )
    reserved_output = expected * plan["judge"]["config"]["max_output_tokens"]
    if limits["max_calls"] < expected or limits["max_output_tokens"] < reserved_output:
        raise RuntimeProviderJudgeError(
            "runtime judge collection must reserve every planned inference"
        )
    return limits


def preflight_runtime_provider(
    plan: JudgeMeasurementPlan,
    *,
    provider: RuntimeProvider,
    spec: ModelRuntimeSpec,
    resources: RuntimeArtifactResources,
) -> dict[str, Any]:
    """Authenticate a local judge and strict boundary without loading the model."""

    validate_measurement_plan(plan)
    if (
        not strict_container_boundary_present()
        or network_allowed()
        or remote_code_allowed()
        or third_party_plugins_allowed()
    ):
        raise RuntimeProviderJudgeError(
            "runtime judge collection requires execution inside the authenticated "
            "strict offline container"
        )
    if provider.name != spec.provider_name:
        raise RuntimeProviderJudgeError(
            "runtime judge provider instance differs from its model spec"
        )
    provider.validate_config(spec)
    settings = spec.settings
    context_length = settings.get("context_length")
    batch_size = settings.get("batch_size")
    max_output_tokens = settings.get("max_output_tokens")
    timeout_seconds = settings.get("timeout_seconds")
    if (
        type(context_length) is not int
        or not 1 <= context_length <= _MAX_CONTEXT_LENGTH
        or type(batch_size) is not int
        or not permitted_batch(spec.provider_name, batch_size)
        or type(max_output_tokens) is not int
        or max_output_tokens != plan["judge"]["config"]["max_output_tokens"]
        or type(settings.get("seed")) is not int
        or settings.get("seed") != plan["judge"]["config"]["seed"]
        or type(timeout_seconds) is not int
        or not 1 <= timeout_seconds <= _MAX_TIMEOUT_SECONDS
    ):
        raise RuntimeProviderJudgeError(
            "runtime judge requires bounded context_length and timeout_seconds, "
            "a supported batch_size, and the planned max_output_tokens"
        )
    if max_output_tokens > context_length:
        raise RuntimeProviderJudgeError(
            "runtime judge max_output_tokens cannot exceed context_length"
        )
    artifact = provider.authenticate_artifact(spec, resources.primary_path())
    artifact_digest = artifact_identity_sha256(artifact)
    _local_plan_constraints(plan, spec=spec, artifact_digest=artifact_digest)
    capabilities = provider.capabilities()
    if (
        capabilities.provider_name != spec.provider_name
        or "text_causal" not in capabilities.tasks
        or "exact_match" not in capabilities.metrics
    ):
        raise RuntimeProviderJudgeError(
            "runtime judge provider lacks text_causal exact-match collection"
        )
    return {
        "provider": spec.provider_name,
        "model_id": spec.model_id,
        "artifact_identity_sha256": artifact_digest,
        "outer_image_digest": resources.container_image_digest,
        "device_kind": resources.device_kind,
        "strict_offline_container": True,
        "model_loaded": False,
    }


def _input_record(trial_id: str, request: bytes) -> EvaluationRecord:
    text = request.decode("utf-8")
    part = EvaluationInputPart(
        kind="text",
        role="prompt",
        text=text,
        sha256=_sha256(request),
    )
    parts = (part,)
    return EvaluationRecord(
        record_id=trial_id,
        input_text=text,
        input_sha256=evaluation_input_parts_sha256(parts),
        input_parts=parts,
    )


def _attempt(
    *,
    record: RuntimeScoringRecord,
    request: bytes,
    spec: ModelRuntimeSpec,
    options: RuntimeProviderJudgeOptions,
    source_id: str,
    record_index: int,
) -> dict[str, Any]:
    request_blob = {
        "media_type": "application/json",
        "text": request.decode("utf-8"),
        "sha256": _sha256(request),
    }
    response = None
    error = None
    if record.status == "ok":
        if record.output_text is None or record.output_sha256 != _sha256(
            record.output_text.encode("utf-8")
        ):
            raise RuntimeProviderJudgeError(
                "runtime judge output text and digest are incomplete"
            )
        if len(record.output_text.encode("utf-8")) > JUDGE_REQUEST_MAX_BYTES:
            raise RuntimeProviderJudgeError("runtime judge response exceeds 1 MiB")
        response = {
            "media_type": "application/json",
            "text": record.output_text,
            "sha256": record.output_sha256,
        }
        status = "completed"
    else:
        status = "cancelled"
        error = {
            "code": "runtime-provider-error",
            "message": f"runtime provider record failed with code {record.error_code}",
        }
    return {
        "attempt": 1,
        "role": "judge",
        "resolved_model": spec.model_id if status == "completed" else None,
        "status": status,
        "request": request_blob,
        "response": response,
        "request_id": None,
        "finish_reason": None,
        "error": error,
        "usage": None,
        "cache": "none",
        "source": {
            "source_id": source_id,
            "scorer_id": options.scorer_id,
            "model_event_id": record.record_id,
            "record_index": record_index,
            "attempt_index": 0,
        },
    }


def _planned_trials(
    plan: JudgeMeasurementPlan,
    spec: ModelRuntimeSpec,
    baseline_run: dict[str, Any],
    subject_run: dict[str, Any],
) -> tuple[str, list[_PendingTrial]]:
    """Resolve the frozen inputs and bounds before any artifact or model access."""
    _validate_frozen_answer_bindings(plan, baseline_run, subject_run)

    runs = {
        "baseline": {row["id"]: row for row in baseline_run.get("records", [])},
        "subject": {row["id"]: row for row in subject_run.get("records", [])},
    }
    plan_digest = measurement_plan_digest(plan)
    pending: list[_PendingTrial] = []
    for binding in sorted(plan["answer_bindings"], key=lambda item: item["case_id"]):
        case_id = binding["case_id"]
        for side in ("baseline", "subject"):
            try:
                frozen = runs[side][case_id]
            except KeyError as exc:
                raise RuntimeProviderJudgeError(
                    "runtime judge frozen runs do not match the plan"
                ) from exc
            request = render_judge_request(
                plan,
                input_text=frozen.get("input"),
                answer_text=frozen.get("output"),
                reference_text=frozen.get("expected"),
            )
            runtime_prompt = render_runtime_prompt(plan, request)
            context_length = cast(int, spec.settings["context_length"])
            if (
                len(runtime_prompt) + plan["judge"]["config"]["max_output_tokens"]
                > context_length
            ):
                raise RuntimeProviderJudgeError(
                    "runtime judge prompt and output reservation exceed context_length"
                )
            for repetition in range(1, plan["schedule"]["repetitions"] + 1):
                trial = planned_trial(plan_digest, binding, side, repetition)
                pending.append(
                    (trial, request, _input_record(trial["trial_id"], runtime_prompt))
                )

    validate_runtime_provider_collection(
        {
            "profile": RUNTIME_PROVIDER_COLLECTION_PROFILE,
            "max_calls": len(pending),
            "max_output_tokens": len(pending)
            * plan["judge"]["config"]["max_output_tokens"],
        },
        plan,
    )
    return plan_digest, pending


def _open_session(
    provider: RuntimeProvider,
    spec: ModelRuntimeSpec,
    resources: RuntimeArtifactResources,
    artifact_digest: str,
) -> RuntimeSession:
    context = provider.prepare_execution(spec, resources)
    try:
        if (
            not context.strict
            or context.allow_network
            or context.container_image_digest != resources.container_image_digest
            or context.device_kind != resources.device_kind
            or context.artifact_identity_sha256 != artifact_digest
        ):
            raise RuntimeProviderJudgeError(
                "runtime judge requires a strict offline execution context"
            )
        return provider.open(spec, context)
    except BaseException:
        if context.close_callback is not None:
            context.close_callback()
        raise


def _score_shard(
    pending: tuple[_PendingTrial, ...],
    *,
    session: RuntimeSession,
    plan: JudgeMeasurementPlan,
    spec: ModelRuntimeSpec,
    resources: RuntimeArtifactResources,
    options: RuntimeProviderJudgeOptions,
    source_id: str,
    artifact: ModelArtifactIdentity,
    artifact_bytes: bytes,
) -> dict[str, Any]:
    """One logical source can contain several sequential single-request generations."""
    plan_digest = pending[0][0]["plan_sha256"]
    observation = session.score(
        EvaluationBatch(
            schedule_sha256=plan_digest,
            records=tuple(item[2] for item in pending),
            metric="exact_match",
            task="text_causal",
        )
    )
    receipt = session.runtime_receipt()
    observation_bytes = encode_scoring_observation(observation)
    receipt_bytes = encode_runtime_provider_receipt(receipt)
    if (
        len(artifact_bytes) > 64 * 1024
        or len(observation_bytes) > 2 * 1024 * 1024
        or len(receipt_bytes) > 256 * 1024
    ):
        raise RuntimeProviderJudgeError(
            "runtime judge provider evidence exceeds its retained reservation"
        )
    evidence_errors = runtime_provider_evidence_errors(
        artifact_identity=artifact,
        scoring_observation=observation,
        receipt=receipt,
        scoring_observation_bytes=observation_bytes,
        expected_outer_image_digest=resources.container_image_digest,
    )
    evidence_errors += runtime_request_binding_errors(
        provider_name=spec.provider_name,
        settings=spec.settings,
        artifact_identity=artifact,
        receipt=receipt,
    )
    if evidence_errors:
        raise RuntimeProviderJudgeError(evidence_errors[0])
    if receipt.plugin.distribution != "invarlock":
        raise RuntimeProviderJudgeError(
            "runtime judge requires a first-party InvarLock provider receipt"
        )
    execution = receipt.execution_settings
    if (
        execution.allow_network
        or execution.seed != plan["judge"]["config"]["seed"]
        or execution.max_output_tokens != plan["judge"]["config"]["max_output_tokens"]
    ):
        raise RuntimeProviderJudgeError(
            "runtime judge receipt differs from the approved generation settings"
        )
    if observation.schedule_sha256 != plan_digest or len(observation.records) != len(
        pending
    ):
        raise RuntimeProviderJudgeError(
            "runtime judge observation differs from the plan"
        )
    aggregate = scoring_records_sha256(observation.records)
    if observation.aggregate_source_sha256 != aggregate:
        raise RuntimeProviderJudgeError(
            "runtime judge observation aggregate digest is invalid"
        )
    for position, (record, (trial, request, expected_record)) in enumerate(
        zip(observation.records, pending, strict=True)
    ):
        if (
            record.record_id != expected_record.record_id
            or record.input_sha256 != expected_record.input_sha256
        ):
            raise RuntimeProviderJudgeError(
                "runtime judge observation does not match its planned prompt"
            )
        attempt = _attempt(
            record=record,
            request=request,
            spec=spec,
            options=options,
            source_id=source_id,
            record_index=position,
        )
        parsed = (
            parse_rating(record.output_text, plan)
            if record.status == "ok" and record.output_text is not None
            else {"status": "unavailable", "rating": None, "value": None}
        )
        trial.update(
            status="complete" if parsed["status"] == "ok" else "incomplete",
            attempts=[attempt],
            selected_attempt=1 if record.status == "ok" else None,
            parse=parsed,
        )
    return {
        "format": RUNTIME_PROVIDER_SOURCE_FORMAT,
        "runtime_spec": _runtime_spec(spec),
        "artifact_identity": _decoded_object(
            artifact_bytes, label="runtime judge artifact identity"
        ),
        "scoring_observation": _decoded_object(
            observation_bytes, label="runtime judge scoring observation"
        ),
        "provider_receipt": _decoded_object(
            receipt_bytes, label="runtime judge provider receipt"
        ),
        "trials": [item[0] for item in pending],
    }


def collect_runtime_provider(
    plan: JudgeMeasurementPlan,
    *,
    provider: RuntimeProvider,
    spec: ModelRuntimeSpec,
    resources: RuntimeArtifactResources,
    baseline_run: dict[str, Any],
    subject_run: dict[str, Any],
    options: RuntimeProviderJudgeOptions = RuntimeProviderJudgeOptions(),
) -> JudgeMeasurements:
    """Collect one complete frozen-answer schedule without network access.

    The retained attempt keeps the exact normalized judge request JSON. The
    plan-selected runtime format deterministically produces the model prompt,
    whose digest is bound by the scoring observation. The retained source embeds
    the provider's artifact identity, observation and receipt so later
    verification requires no provider installation.
    """

    options.validate()
    plan_digest, trials = _planned_trials(plan, spec, baseline_run, subject_run)
    # Preserve the original checkpoint schedule through 1,000 trials. Larger
    # schedules share a provider receipt, never an answer or rating slot.
    width = (len(trials) + 999) // 1000
    if spec.provider_name == "vllm_offline":
        width = max(width, min(16, cast(int, spec.settings["batch_size"])))
    if width > 16:
        raise RuntimeProviderJudgeError(
            "runtime judge schedule exceeds 1000 bounded sources"
        )
    pending = list(batched(trials, width))
    preflight = preflight_runtime_provider(
        plan, provider=provider, spec=spec, resources=resources
    )
    artifact = provider.identify_artifact(spec)
    artifact_digest = artifact_identity_sha256(artifact)
    if artifact_digest != preflight["artifact_identity_sha256"]:
        raise RuntimeProviderJudgeError(
            "runtime judge artifact identity changed after authentication"
        )

    checkpoint_identity = _checkpoint_identity(
        plan_digest=plan_digest,
        spec=spec,
        resources=resources,
        artifact_digest=artifact_digest,
        options=options,
    )
    artifact_bytes = encode_artifact_identity(artifact)
    if (
        _MEASUREMENTS_ENVELOPE_BYTES + len(pending) * _RETAINED_BYTES_PER_TRIAL
        > MEASUREMENTS_MAX_BYTES
        and options.checkpoint_directory is None
    ):
        raise RuntimeProviderJudgeError(
            "runtime judge schedules above the in-memory worst-case retained capacity "
            "require a checkpoint directory"
        )
    sources = _restore_checkpoint(
        checkpoint_identity,
        pending=pending,
        plan=plan,
        spec=spec,
        resources=resources,
        options=options,
    )
    retained = RetainedTrials(
        plan, plan_digest, profile=RUNTIME_PROVIDER_SOURCE_FORMAT, cached=sources
    )
    start = len(sources)
    del sources
    if start < len(pending):
        with closing(
            _open_session(provider, spec, resources, artifact_digest)
        ) as session:
            for index in range(start, len(pending)):
                source_id = _source_id(options, index, len(pending))
                # Local collection reserves an incomplete prefix even when all
                # trials so far succeeded, including before the first trial.
                _admit_trial(options, index, retained.encoded_size(incomplete=True))
                source = _score_shard(
                    pending[index],
                    session=session,
                    plan=plan,
                    spec=spec,
                    resources=resources,
                    options=options,
                    source_id=source_id,
                    artifact=artifact,
                    artifact_bytes=artifact_bytes,
                )
                encoded = _retain_trial(options, index, source)
                retained.append(source, encoded)

    result = retained.result
    if len(canonical_payload(result)) > MEASUREMENTS_MAX_BYTES:
        raise RuntimeProviderJudgeError(
            "runtime judge retained measurements exceed the global byte limit"
        )
    validate_measurements(
        result,
        plan,
        baseline_run=baseline_run,
        subject_run=subject_run,
    )
    return result


__all__ = [
    "RUNTIME_PROVIDER_COLLECTION_PROFILE",
    "RuntimeProviderJudgeError",
    "RuntimeProviderJudgeOptions",
    "collect_runtime_provider",
    "preflight_runtime_provider",
    "validate_runtime_provider_collection",
]
