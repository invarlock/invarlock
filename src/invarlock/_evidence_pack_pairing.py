"""Bind provider observations to the schedule before replaying paired scores."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

from invarlock._evidence_pack_values import (
    MAX_RECORDS,
    EvidencePackError,
    canonical_json_bytes,
    normalize_digest,
    parse_json_object,
    sha256_digest,
)
from invarlock.core.runtime_provider import (
    RuntimeBehavioralSchedule,
    RuntimeScoringRecord,
)
from invarlock.core.runtime_provider.scoring_digests import scoring_records_sha256
from invarlock.core.scorer_extension import (
    SCORER_REPLAY_OUTPUT_KIND,
    AuthenticatedScorerRecord,
    ScorerExtensionBinding,
    ScorerExtensionError,
    ScorerExtensionRegistry,
    ScorerReplayRequest,
    scorer_binding_payload,
    scorer_result_payload,
)
from invarlock.runtime_provider_evidence import (
    RuntimeProviderEvidenceError,
    decode_artifact_identity,
    decode_runtime_provider_receipt,
    decode_scoring_observation,
    runtime_provider_evidence_errors,
)

PAIRED_RECORDS_FORMAT = "invarlock/paired-records-v1"
RUNTIME_SIDE_REPORT_FORMAT = "invarlock/runtime-side-report-v1"
DERIVED_PERPLEXITY_METHOD = "target_token_weighted_perplexity_ratio_v1"


@dataclass(frozen=True)
class RuntimeSideEvidence:
    """Exact evaluation bytes for one side of a comparison.

    These bytes are copied, not regenerated, so the runtime manifest continues
    to bind the same report, config, provider receipt, observation, and artifact
    identity that evaluation emitted.
    """

    run_report: bytes
    runtime_manifest: bytes
    runtime_config: bytes
    artifact_identity: bytes
    provider_receipt: bytes
    scoring_observation: bytes


def _runtime_side_from_loaded(
    side: str, loaded: Mapping[str, bytes]
) -> RuntimeSideEvidence:
    return RuntimeSideEvidence(
        run_report=loaded[f"{side}_run_report"],
        runtime_manifest=loaded[f"{side}_runtime_manifest"],
        runtime_config=loaded[f"{side}_runtime_config"],
        artifact_identity=loaded[f"{side}_provider_identity"],
        provider_receipt=loaded[f"{side}_provider_receipt"],
        scoring_observation=loaded[f"{side}_scoring_observation"],
    )


def _record_digest(record: RuntimeScoringRecord) -> str:
    return sha256_digest(canonical_json_bytes(asdict(record), newline=False))


def _validate_observation_records(
    records: Sequence[RuntimeScoringRecord], *, side: str
) -> None:
    for record in records:
        if record.status != "ok":
            raise EvidencePackError(
                f"{side} observation record {record.record_id!r} is not successful"
            )
        if record.output_text is not None:
            expected = hashlib.sha256(record.output_text.encode("utf-8")).hexdigest()
            if record.output_sha256 != expected:
                raise EvidencePackError(
                    f"{side} observation record {record.record_id!r} output digest "
                    "does not match output text"
                )
    if not records:
        raise EvidencePackError(f"{side} observation has no records")


def _score_record(
    record: RuntimeScoringRecord, *, expected_output: str, metric: str, side: str
) -> float:
    if metric == "exact_match":
        if record.output_text is None:
            raise EvidencePackError(
                f"{side} record {record.record_id!r} lacks output text"
            )
        return 1.0 if record.output_text == expected_output else 0.0
    if record.logprob_sum is None or (
        metric == "normalized_nll_per_utf8_byte"
        and (record.utf8_byte_count is None or record.utf8_byte_count <= 0)
    ):
        raise EvidencePackError(
            f"{side} record {record.record_id!r} lacks normalized NLL facts"
        )
    assert record.utf8_byte_count is not None
    expected_byte_count = len(expected_output.encode("utf-8"))
    if record.utf8_byte_count != expected_byte_count:
        raise EvidencePackError(
            f"{side} record {record.record_id!r} utf8_byte_count does not match "
            "expected_output"
        )
    score = -float(record.logprob_sum) / record.utf8_byte_count
    if not math.isfinite(score) or score < 0:
        raise EvidencePackError(
            f"{side} record {record.record_id!r} has invalid normalized NLL"
        )
    return score


def _derived_perplexity_measurement(
    *,
    baseline_records: Sequence[RuntimeScoringRecord],
    subject_records: Sequence[RuntimeScoringRecord],
    baseline_tokenizer_sha256: str,
    subject_tokenizer_sha256: str,
) -> dict[str, object]:
    """Derive a non-authoritative perplexity interpretation when comparable."""

    unavailable: dict[str, object] = {
        "status": "unavailable",
        "basis": "authenticated_target_likelihood",
        "method": DERIVED_PERPLEXITY_METHOD,
    }
    if baseline_tokenizer_sha256 != subject_tokenizer_sha256:
        return {**unavailable, "reason": "tokenizer_contracts_differ"}
    baseline_logprobs: list[float] = []
    subject_logprobs: list[float] = []
    total_tokens = 0
    for baseline, subject in zip(baseline_records, subject_records, strict=True):
        if (
            baseline.token_count is None
            or baseline.token_count <= 0
            or subject.token_count is None
            or subject.token_count <= 0
        ):
            return {**unavailable, "reason": "target_token_counts_unavailable"}
        if baseline.token_count != subject.token_count:
            return {**unavailable, "reason": "target_token_counts_differ"}
        assert baseline.logprob_sum is not None
        assert subject.logprob_sum is not None
        baseline_logprobs.append(float(baseline.logprob_sum))
        subject_logprobs.append(float(subject.logprob_sum))
        total_tokens += baseline.token_count
    try:
        baseline_nll = -math.fsum(baseline_logprobs) / total_tokens
        subject_nll = -math.fsum(subject_logprobs) / total_tokens
        baseline_perplexity = math.exp(baseline_nll)
        subject_perplexity = math.exp(subject_nll)
        ratio = math.exp(subject_nll - baseline_nll)
    except OverflowError:
        return {**unavailable, "reason": "derived_value_non_finite"}
    if not all(
        math.isfinite(value) and value > 0
        for value in (baseline_perplexity, subject_perplexity, ratio)
    ):
        return {**unavailable, "reason": "derived_value_non_finite"}
    return {
        "status": "available",
        "basis": "authenticated_target_likelihood",
        "method": DERIVED_PERPLEXITY_METHOD,
        "tokenizer_metadata_sha256": baseline_tokenizer_sha256,
        "target_token_count": total_tokens,
        "baseline_perplexity": baseline_perplexity,
        "subject_perplexity": subject_perplexity,
        "ratio": ratio,
    }


def _authenticated_scorer_records(
    schedule: RuntimeBehavioralSchedule,
    observed_records: Sequence[RuntimeScoringRecord],
    *,
    side: str,
) -> tuple[AuthenticatedScorerRecord, ...]:
    records: list[AuthenticatedScorerRecord] = []
    for scheduled, observed in zip(schedule.records, observed_records, strict=True):
        if scheduled.expected_output is None or observed.output_text is None:
            raise EvidencePackError(
                f"{side} record {scheduled.record_id!r} lacks text scorer facts"
            )
        if observed.output_sha256 is None:
            raise EvidencePackError(
                f"{side} record {scheduled.record_id!r} lacks output digest"
            )
        records.append(
            AuthenticatedScorerRecord(
                record_id=scheduled.record_id,
                input_sha256=scheduled.input_sha256,
                facts={
                    "expected_output": scheduled.expected_output,
                    "output_text": observed.output_text,
                    "output_sha256": observed.output_sha256,
                },
            )
        )
    return tuple(records)


@dataclass(frozen=True)
class _BoundObservations:
    records: tuple[RuntimeScoringRecord, ...]
    tokenizer_sha256: str


def _bind_provider_observations(
    evidence: RuntimeSideEvidence,
    *,
    side: str,
    schedule: RuntimeBehavioralSchedule,
    collection_metric: str,
    artifact_digest: str,
    runtime_digest: str,
) -> _BoundObservations:
    """Authenticate one provider's records and tokenizer before pairing the sides."""
    try:
        artifact = decode_artifact_identity(evidence.artifact_identity)
        observation = decode_scoring_observation(evidence.scoring_observation)
        receipt = decode_runtime_provider_receipt(evidence.provider_receipt)
        provider_errors = runtime_provider_evidence_errors(
            artifact_identity=artifact,
            scoring_observation=observation,
            receipt=receipt,
            scoring_observation_bytes=evidence.scoring_observation,
            expected_outer_image_digest=runtime_digest,
        )
    except RuntimeProviderEvidenceError as exc:
        raise EvidencePackError(
            f"{side} runtime provider evidence is invalid: {exc}"
        ) from exc
    if provider_errors:
        raise EvidencePackError(
            f"{side} runtime provider evidence is invalid: "
            + "; ".join(provider_errors)
        )
    if collection_metric not in receipt.capabilities.metrics:
        raise EvidencePackError(
            f"{side} runtime provider evidence does not declare metric "
            f"{collection_metric!r}"
        )
    if schedule.task not in receipt.capabilities.tasks:
        raise EvidencePackError(
            f"{side} runtime provider evidence does not declare task {schedule.task!r}"
        )
    if sha256_digest(evidence.artifact_identity) != artifact_digest:
        raise EvidencePackError(
            f"{side} input identity does not match provider artifact identity"
        )
    if observation.schedule_sha256 != schedule.schedule_sha256:
        raise EvidencePackError(
            f"{side} observation does not bind the canonical schedule"
        )
    _validate_observation_records(observation.records, side=side)
    aggregate = scoring_records_sha256(observation.records)
    if observation.aggregate_source_sha256 != aggregate:
        raise EvidencePackError(
            f"{side} observation aggregate_source_sha256 is invalid"
        )
    run_report = parse_json_object(
        evidence.run_report, label=f"{side} runtime side report"
    )
    expected_run_report = {
        "format": RUNTIME_SIDE_REPORT_FORMAT,
        "provider": observation.provider_name,
        "artifact_identity_sha256": observation.artifact_identity_sha256,
        # Provider validation already bound this digest to the observation bytes.
        "scoring_observation_sha256": receipt.scoring_observation_sha256,
        "schedule_sha256": schedule.schedule_sha256,
        "record_count": len(observation.records),
    }
    if run_report != expected_run_report:
        raise EvidencePackError(
            f"{side} runtime side report does not bind its provider observation"
        )
    return _BoundObservations(observation.records, artifact.tokenizer_metadata_sha256)


def _replay_scorer(
    schedule: RuntimeBehavioralSchedule,
    observations: Mapping[str, _BoundObservations],
    *,
    metric: str,
    scorer_binding: ScorerExtensionBinding,
    scorer_registry: ScorerExtensionRegistry | None,
) -> tuple[dict[str, object], dict[str, tuple[float, ...]]]:
    replay_payloads: dict[str, object] = {}
    replay_values: dict[str, tuple[float, ...]] = {}
    if metric != scorer_binding.scorer_id:
        raise EvidencePackError("selected scorer ID does not match paired metric")
    if scorer_registry is None:
        raise EvidencePackError("an explicitly authorized scorer registry is required")
    input_kinds = tuple(
        sorted(
            {
                part.kind
                for scheduled in schedule.records
                for part in scheduled.input_parts
            }
            or {"text"}
        )
    )
    for side, observed in observations.items():
        records = _authenticated_scorer_records(schedule, observed.records, side=side)
        try:
            replay = scorer_registry.replay(
                ScorerReplayRequest(
                    binding=scorer_binding,
                    task=schedule.task,
                    input_kinds=input_kinds,
                    output_kind=SCORER_REPLAY_OUTPUT_KIND,
                    schedule_sha256=schedule.schedule_sha256,
                    records=records,
                )
            )
        except ScorerExtensionError as exc:
            raise EvidencePackError(str(exc)) from exc
        replay_payloads[side] = scorer_result_payload(replay)
        replay_values[side] = tuple(item.value for item in replay.record_results)
    return replay_payloads, replay_values


def _paired_rows(
    schedule: RuntimeBehavioralSchedule,
    observations: Mapping[str, _BoundObservations],
    *,
    metric: str,
    replay_values: Mapping[str, tuple[float, ...]] | None,
) -> list[dict[str, object]]:
    paired: list[dict[str, object]] = []
    for index, scheduled in enumerate(schedule.records):
        side_records = (
            ("baseline", observations["baseline"].records[index]),
            ("subject", observations["subject"].records[index]),
        )
        for side, record in side_records:
            if record.input_sha256 != scheduled.input_sha256:
                raise EvidencePackError(
                    f"{side} record {record.record_id!r} input digest does not "
                    "match the schedule"
                )
        expected_output = scheduled.expected_output
        if expected_output is None:
            raise EvidencePackError(
                f"schedule record {scheduled.record_id!r} lacks expected output"
            )
        paired_record: dict[str, object] = {
            "record_id": scheduled.record_id,
            "input_sha256": scheduled.input_sha256,
        }
        for side, record in side_records:
            paired_record[side] = {
                "observation_record_digest": _record_digest(record),
                "score": (
                    replay_values[side][index]
                    if replay_values is not None
                    else _score_record(
                        record,
                        expected_output=expected_output,
                        metric=metric,
                        side=side,
                    )
                ),
            }
        paired.append(paired_record)
    return paired


def derive_paired_records(
    *,
    schedule: RuntimeBehavioralSchedule,
    metric: str,
    baseline: RuntimeSideEvidence,
    subject: RuntimeSideEvidence,
    baseline_identity_digest: str,
    subject_identity_digest: str,
    baseline_runtime_digest: str,
    subject_runtime_digest: str,
    scorer_binding: ScorerExtensionBinding | None = None,
    scorer_registry: ScorerExtensionRegistry | None = None,
) -> dict[str, object]:
    """Derive canonical pairs solely from typed, cross-bound observations."""

    if len(schedule.records) > MAX_RECORDS:
        raise EvidencePackError(f"schedule exceeds the {MAX_RECORDS}-record limit")
    expected_artifacts = {
        "baseline": normalize_digest(
            baseline_identity_digest, label="baseline artifact identity"
        ),
        "subject": normalize_digest(
            subject_identity_digest, label="subject artifact identity"
        ),
    }
    expected_runtimes = {
        "baseline": normalize_digest(
            baseline_runtime_digest, label="baseline runtime identity"
        ),
        "subject": normalize_digest(
            subject_runtime_digest, label="subject runtime identity"
        ),
    }
    collection_metric = "exact_match" if scorer_binding is not None else metric
    observations = {
        side: _bind_provider_observations(
            evidence,
            side=side,
            schedule=schedule,
            collection_metric=collection_metric,
            artifact_digest=expected_artifacts[side],
            runtime_digest=expected_runtimes[side],
        )
        for side, evidence in (("baseline", baseline), ("subject", subject))
    }
    for side, observed in observations.items():
        if len(observed.records) != len(schedule.records) or any(
            record.record_id != scheduled.record_id
            for record, scheduled in zip(
                observed.records, schedule.records, strict=True
            )
        ):
            raise EvidencePackError(
                f"{side} observation record order does not match the schedule"
            )

    replay_values = None
    if scorer_binding is not None:
        replay_payloads, replay_values = _replay_scorer(
            schedule,
            observations,
            metric=metric,
            scorer_binding=scorer_binding,
            scorer_registry=scorer_registry,
        )
    paired = _paired_rows(
        schedule, observations, metric=metric, replay_values=replay_values
    )
    result: dict[str, object] = {
        "format": PAIRED_RECORDS_FORMAT,
        "metric": metric,
        "schedule_sha256": schedule.schedule_sha256,
        "records": paired,
    }
    if metric == "normalized_nll_per_utf8_byte":
        result["derived_measurements"] = {
            "perplexity_ratio": _derived_perplexity_measurement(
                baseline_records=observations["baseline"].records,
                subject_records=observations["subject"].records,
                baseline_tokenizer_sha256=observations["baseline"].tokenizer_sha256,
                subject_tokenizer_sha256=observations["subject"].tokenizer_sha256,
            )
        }
    if scorer_binding is not None:
        result["scorer_extension"] = scorer_binding_payload(scorer_binding)
        result["scorer_replay"] = replay_payloads
    return result
