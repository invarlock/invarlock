from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, replace
from typing import cast

import pytest

from invarlock.core.runtime_provider import (
    EvaluationBatch,
    EvaluationRecord,
    RuntimeScoringRecord,
    ScoringObservation,
    behavioral_observation,
    evaluation_input_parts_sha256,
    runtime_scoring_records_sha256,
)
from invarlock.core.runtime_provider.behavioral_observation import (
    RuntimeBehavioralMetricResult,
    RuntimeBehavioralObservationError,
    verify_runtime_behavioral_observation,
)
from invarlock.core.runtime_provider.scoring_digests import (
    scoring_observation_sha256,
    scoring_records_sha256,
)
from tests._support_prompt import text_parts


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_digest(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _batch(metric: str = "exact_match") -> EvaluationBatch:
    return EvaluationBatch(
        schedule_sha256=_sha256("schedule"),
        records=(
            EvaluationRecord(
                record_id="sample-1",
                input_text="What is the capital of France?",
                input_parts=text_parts("What is the capital of France?"),
                input_sha256=evaluation_input_parts_sha256(
                    text_parts("What is the capital of France?")
                ),
                expected_output="Paris",
            ),
            EvaluationRecord(
                record_id="sample-2",
                input_text="Choose A or B.",
                input_parts=text_parts("Choose A or B."),
                input_sha256=evaluation_input_parts_sha256(
                    text_parts("Choose A or B.")
                ),
                expected_output="A",
            ),
        ),
        metric=metric,  # type: ignore[arg-type]
    )


def _record(
    expected: EvaluationRecord,
    *,
    output: str,
    logprob_sum: float | None = -1.0,
) -> dict[str, object]:
    return {
        "record_id": expected.record_id,
        "input_sha256": expected.input_sha256,
        "status": "ok",
        "output_text": output,
        "output_sha256": _sha256(output),
        "logprob_sum": logprob_sum,
        "token_count": 1 if logprob_sum is not None else None,
        "utf8_byte_count": 1 if logprob_sum is not None else None,
        "error_code": None,
    }


def _records() -> list[dict[str, object]]:
    batch = _batch()
    return [
        _record(batch.records[0], output="Paris"),
        _record(batch.records[1], output="B"),
    ]


def _payload(records: list[dict[str, object]] | None = None) -> dict[str, object]:
    if records is None:
        records = _records()
    return {
        "format_version": "invarlock/runtime-scoring-observation-v1",
        "provider_name": "llama_cpp",
        "artifact_identity_sha256": _sha256("artifact"),
        "schedule_sha256": _batch().schedule_sha256,
        "records": records,
        "aggregate_source_sha256": _canonical_digest(records),
    }


def _verify(
    payload: Mapping[str, object], *, metric: str = "exact_match"
) -> RuntimeBehavioralMetricResult:
    return verify_runtime_behavioral_observation(
        payload,
        expected_provider_name="llama_cpp",
        expected_artifact_identity_sha256=_sha256("artifact"),
        expected_batch=_batch(metric),
        metric=metric,
    )


def test_invalid_record_after_a_complete_group_still_fails() -> None:
    rows = _records() * 16 + [
        _record(_batch().records[0], output="A", logprob_sum=float("nan"))
    ]
    with pytest.raises(ValueError):
        runtime_scoring_records_sha256(rows)


@pytest.mark.parametrize("size", [0, 1, 32, 33, 65])
def test_record_digest_matches_complete_canonical_array(size: int) -> None:
    template = _batch().records[0]
    rows = [
        {
            **_record(template, output=f'café "{i}"\n🚀', logprob_sum=-0.0),
            "record_id": str(i),
        }
        for i in range(size)
    ]
    records = tuple(RuntimeScoringRecord(**row) for row in rows)
    expected = _canonical_digest(rows)
    assert scoring_records_sha256(records) == expected
    assert runtime_scoring_records_sha256(rows) == expected


def test_observation_digest_binds_metadata_and_original_record_order() -> None:
    records = tuple(RuntimeScoringRecord(**row) for row in _records())
    observation = ScoringObservation(
        provider_name="llama_cpp",
        artifact_identity_sha256=_sha256("artifact"),
        schedule_sha256=_sha256("schedule"),
        records=records,
        aggregate_source_sha256=scoring_records_sha256(records),
    )
    assert scoring_observation_sha256(observation) == _canonical_digest(
        asdict(observation)
    )
    assert scoring_records_sha256(records[::-1]) != observation.aggregate_source_sha256


def test_verifier_recomputes_exact_match_from_record_facts() -> None:
    result = _verify(_payload())

    assert result.metric == "exact_match"
    assert result.value == 0.5
    assert result.correct_records == 1
    assert result.total_records == 2
    assert result.aggregate_source_sha256 == _payload()["aggregate_source_sha256"]


def test_verifier_recomputes_normalized_nll_from_record_facts() -> None:
    records = _records()
    records[0].update(logprob_sum=-5.0, token_count=2, utf8_byte_count=5)
    records[1].update(logprob_sum=-2.0, token_count=1, utf8_byte_count=1)
    payload = _payload(records)

    result = _verify(payload, metric="normalized_nll_per_utf8_byte")

    assert result.metric == "normalized_nll_per_utf8_byte"
    assert result.value == 1.5
    assert result.correct_records is None
    assert result.total_records == 2


@pytest.mark.parametrize(
    ("metric", "changes", "reason"),
    [
        (
            "exact_match",
            {"output_text": None, "output_sha256": None},
            "no output for exact-match replay",
        ),
        (
            "normalized_nll_per_utf8_byte",
            {"logprob_sum": None, "token_count": None, "utf8_byte_count": None},
            "lacks normalized NLL facts",
        ),
        (
            "normalized_nll_per_utf8_byte",
            {"utf8_byte_count": 4},
            "utf8_byte_count does not match expected_output",
        ),
        (
            "normalized_nll_per_utf8_byte",
            {"logprob_sum": 1.0, "utf8_byte_count": 5},
            "invalid normalized NLL",
        ),
    ],
)
def test_replay_rejects_authenticated_facts_unsuitable_for_metric(
    metric: str, changes: dict[str, object], reason: str
) -> None:
    records = _records()
    records[0].update(changes)

    with pytest.raises(RuntimeBehavioralObservationError, match=reason):
        _verify(_payload(records), metric=metric)


def test_verifier_rejects_metric_that_disagrees_with_batch() -> None:
    with pytest.raises(RuntimeBehavioralObservationError, match="expected batch"):
        verify_runtime_behavioral_observation(
            _payload(),
            expected_provider_name="llama_cpp",
            expected_artifact_identity_sha256=_sha256("artifact"),
            expected_batch=_batch(),
            metric="normalized_nll_per_utf8_byte",
        )


@pytest.mark.parametrize("output", ["paris", " Paris", "Paris\n"])
def test_exact_match_does_not_normalize_output(output: str) -> None:
    records = _records()
    records[0]["output_text"] = output
    records[0]["output_sha256"] = _sha256(output)
    payload = _payload(records)

    result = _verify(payload)

    assert result.correct_records == 0
    assert result.value == 0.0


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("provider_name", "other_provider", "provider"),
        ("artifact_identity_sha256", "f" * 64, "artifact"),
        ("schedule_sha256", "e" * 64, "schedule"),
    ],
)
def test_verifier_rejects_binding_drift(
    field: str, replacement: object, message: str
) -> None:
    payload = _payload()
    payload[field] = replacement

    with pytest.raises(RuntimeBehavioralObservationError, match=message):
        _verify(payload)


def test_verifier_requires_exact_ordered_record_pairing() -> None:
    records = list(reversed(_records()))
    payload = _payload(records)

    with pytest.raises(RuntimeBehavioralObservationError, match="pairing"):
        _verify(payload)


def test_verifier_rejects_duplicate_record_ids_before_aggregation() -> None:
    records = _records()
    records[1]["record_id"] = records[0]["record_id"]
    payload = _payload(records)

    with pytest.raises(RuntimeBehavioralObservationError, match="duplicate"):
        _verify(payload)


def test_verifier_rejects_backend_error_records() -> None:
    records = _records()
    records[0].update(
        {
            "status": "error",
            "output_text": None,
            "output_sha256": None,
            "logprob_sum": None,
            "token_count": None,
            "utf8_byte_count": None,
            "error_code": "backend_error",
        }
    )
    payload = _payload(records)

    with pytest.raises(RuntimeBehavioralObservationError, match="backend_error"):
        _verify(payload)


def test_verifier_rejects_output_hash_tampering() -> None:
    records = _records()
    records[0]["output_sha256"] = "d" * 64
    payload = _payload(records)

    with pytest.raises(RuntimeBehavioralObservationError, match="output_sha256"):
        _verify(payload)


def test_record_fact_boundary_rejects_nontext_output_before_hashing() -> None:
    records = _records()
    records[0]["output_text"] = 7

    with pytest.raises(RuntimeBehavioralObservationError, match="invalid output text"):
        behavioral_observation._require_authentic_record_facts(  # noqa: SLF001
            records,
            aggregate_source_sha256=_canonical_digest(records),
        )


def test_verifier_rejects_aggregate_source_tampering() -> None:
    payload = _payload()
    payload["aggregate_source_sha256"] = "d" * 64

    with pytest.raises(RuntimeBehavioralObservationError, match="aggregate_source"):
        _verify(payload)


@pytest.mark.parametrize(
    "logprob", [float("nan"), -(10**400)], ids=["nan", "oversized-integer"]
)
def test_verifier_rejects_non_finite_record_facts(logprob: float) -> None:
    records = _records()
    payload = _payload(records)
    records[0]["logprob_sum"] = logprob

    with pytest.raises(RuntimeBehavioralObservationError, match="finite"):
        _verify(payload)


def test_replay_rejects_overflow_when_combining_finite_likelihoods() -> None:
    records = _records()
    for record, size in zip(records, (5, 1), strict=True):
        record.update(logprob_sum=-1.7e308, utf8_byte_count=size)
    metric = "normalized_nll_per_utf8_byte"
    with pytest.raises(RuntimeBehavioralObservationError, match="finite"):
        _verify(_payload(records), metric=metric)


def test_verifier_rejects_provider_supplied_aggregate_values() -> None:
    payload = _payload()
    payload["exact_match"] = 1.0

    with pytest.raises(RuntimeBehavioralObservationError, match="schema"):
        _verify(payload)


def test_verifier_rejects_unbound_expected_inputs_and_answers() -> None:
    bad_hash_batch = _batch()
    object.__setattr__(bad_hash_batch.records[0], "input_sha256", "a" * 64)
    batch = _batch()
    first, second = batch.records
    missing_answer_batch = replace(
        batch, records=(first, replace(second, expected_output=None))
    )

    with pytest.raises(RuntimeBehavioralObservationError, match="input_sha256"):
        verify_runtime_behavioral_observation(
            _payload(),
            expected_provider_name="llama_cpp",
            expected_artifact_identity_sha256=_sha256("artifact"),
            expected_batch=bad_hash_batch,
            metric="exact_match",
        )
    with pytest.raises(RuntimeBehavioralObservationError, match="expected_output"):
        verify_runtime_behavioral_observation(
            _payload(),
            expected_provider_name="llama_cpp",
            expected_artifact_identity_sha256=_sha256("artifact"),
            expected_batch=missing_answer_batch,
            metric="exact_match",
        )


@pytest.mark.parametrize("metric", ["multiple_choice_accuracy", "provider_accuracy"])
def test_verifier_rejects_unsupported_metrics(metric: str) -> None:
    with pytest.raises(RuntimeBehavioralObservationError, match="unsupported metric"):
        verify_runtime_behavioral_observation(
            _payload(),
            expected_provider_name="llama_cpp",
            expected_artifact_identity_sha256=_sha256("artifact"),
            expected_batch=_batch(),
            metric=metric,
        )


def test_verifier_rejects_noncanonical_expected_bindings() -> None:
    with pytest.raises(RuntimeBehavioralObservationError, match="provider name"):
        verify_runtime_behavioral_observation(
            _payload(),
            expected_provider_name="Llama-Cpp",
            expected_artifact_identity_sha256=_sha256("artifact"),
            expected_batch=_batch(),
            metric="exact_match",
        )
    with pytest.raises(RuntimeBehavioralObservationError, match="lowercase sha256"):
        verify_runtime_behavioral_observation(
            _payload(),
            expected_provider_name="llama_cpp",
            expected_artifact_identity_sha256="SHA256:" + _sha256("artifact"),
            expected_batch=_batch(),
            metric="exact_match",
        )
    with pytest.raises(RuntimeBehavioralObservationError, match="EvaluationBatch"):
        verify_runtime_behavioral_observation(
            _payload(),
            expected_provider_name="llama_cpp",
            expected_artifact_identity_sha256=_sha256("artifact"),
            expected_batch=cast(EvaluationBatch, object()),
            metric="exact_match",
        )


def test_verifier_rejects_non_object_payload_before_schema_validation() -> None:
    with pytest.raises(RuntimeBehavioralObservationError, match="must be an object"):
        _verify(cast(Mapping[str, object], []))
