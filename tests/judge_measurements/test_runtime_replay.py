"""Check retained runtime judge evidence independently of the provider session."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

from invarlock.judge_measurement_types import (
    JudgeMeasurementPlan,
    JudgeMeasurements,
    JudgeRetainedSource,
)
from invarlock.judge_measurements._runtime_contract import (
    _runtime_provider_source_errors,
)
from invarlock.judge_measurements.contracts import (
    JudgeMeasurementContractError,
    canonical_payload,
    measurement_plan_digest,
    validate_measurements,
)
from tests.judge_measurements._support_provider import (
    _collect,
    _load,
    _plan,
    _Provider,
    _sha256,
)
from tests.judge_measurements._support_provider import (
    _strict_boundary as _strict_boundary,
)


def _write_source(retained: JudgeRetainedSource, decoded: dict[str, Any]) -> None:
    encoded = canonical_payload(decoded)
    retained.update(
        content=encoded.decode(), byte_size=len(encoded), sha256=_sha256(encoded)
    )


def _replay(
    measurements: JudgeMeasurements, plan: JudgeMeasurementPlan | None = None
) -> None:
    validate_measurements(
        measurements,
        _plan() if plan is None else plan,
        baseline_run=_load("baseline_run.json"),
        subject_run=_load("subject_run.json"),
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda s: s["runtime_spec"].update(model_id="different-local-judge"),
            "model differs",
        ),
        (
            lambda s: s["provider_receipt"]["plugin"].update(distribution="other"),
            "not first-party",
        ),
        (
            lambda s: s["provider_receipt"].update(outer_image_digest=None),
            "lacks a pinned outer image",
        ),
        (
            lambda s: s["provider_receipt"]["backend"].update(version="different"),
            "shards have inconsistent runtime identity",
        ),
        (lambda s: s.pop("provider_receipt"), "unsupported runtime-provider profile"),
        (
            lambda s: s["trials"][0].update(attempts=[None]),
            "trials must contain attempt objects",
        ),
    ],
)
def test_offline_replay_rejects_runtime_identity_tampering(
    tmp_path: Path, change: Callable[[dict[str, Any]], object], message: str
) -> None:
    measurements = _collect(tmp_path, _Provider())
    retained = measurements["sources"][0]
    source = json.loads(retained["content"])
    change(source)
    _write_source(retained, source)
    with pytest.raises(JudgeMeasurementContractError, match=message):
        _replay(measurements)


@pytest.mark.parametrize("receipt", [None, False, 1, "invalid", ["invalid"], []])
@pytest.mark.parametrize(
    ("shard", "message"),
    [
        (0, "runtime provider receipt must be a JSON object"),
        (1, "shards have inconsistent runtime identity"),
    ],
)
def test_runtime_shard_receipt_must_be_an_object(
    tmp_path: Path, shard: int, message: str, receipt: object
) -> None:
    measurements = _collect(tmp_path, _Provider())
    _replay(measurements)
    retained = measurements["sources"][shard]
    source = json.loads(retained["content"])
    source["provider_receipt"] = receipt
    _write_source(retained, source)
    with pytest.raises(JudgeMeasurementContractError, match=message):
        _replay(measurements)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("schedule_sha256", "observation differs from the plan"),
        ("aggregate_source_sha256", "observation aggregate is invalid"),
    ],
)
def test_observation_must_match_the_plan_and_records_even_with_a_matching_receipt(
    tmp_path: Path, field: str, message: str
) -> None:
    measurements = _collect(tmp_path, _Provider())
    retained = measurements["sources"][0]
    source = json.loads(retained["content"])
    observation = source["scoring_observation"]
    observation[field] = "0" * 64
    source["provider_receipt"]["scoring_observation_sha256"] = _sha256(
        canonical_payload(observation)
    )
    _write_source(retained, source)
    with pytest.raises(JudgeMeasurementContractError, match=message):
        _replay(measurements)


def test_runtime_error_requires_a_retained_attempt_error(tmp_path: Path) -> None:
    measurements = _collect(tmp_path, _Provider(record_status="error"))
    _replay(measurements)
    retained = measurements["sources"][0]
    source = json.loads(retained["content"])
    source["trials"][0]["attempts"][0]["error"] = None
    _write_source(retained, source)
    with pytest.raises(
        JudgeMeasurementContractError, match="error differs from its attempt"
    ):
        _replay(measurements)


def test_runtime_replay_rejects_an_approved_retry_policy_before_trial_binding(
    tmp_path: Path,
) -> None:
    measurements = _collect(tmp_path, _Provider())
    plan = _plan()
    plan["schedule"]["retry_on"] = ["transport_error"]
    measurements["plan_sha256"] = measurement_plan_digest(plan)
    with pytest.raises(JudgeMeasurementContractError, match="strict local profile"):
        _replay(measurements, plan)


def test_matching_runtime_and_receipt_seeds_must_still_match_the_plan(
    tmp_path: Path,
) -> None:
    measurements = _collect(tmp_path, _Provider())
    for retained in measurements["sources"]:
        source = json.loads(retained["content"])
        source["runtime_spec"]["settings"]["seed"] = 8
        source["provider_receipt"]["execution_settings"]["seed"] = 8
        _write_source(retained, source)
    with pytest.raises(
        JudgeMeasurementContractError, match="generation settings differ"
    ):
        _replay(measurements)


@pytest.mark.parametrize(
    ("name", "value"),
    [("batch_size", 2), ("context_length", 1_048_577), ("timeout_seconds", 604_801)],
)
def test_offline_replay_enforces_collector_execution_bounds(
    tmp_path: Path, name: str, value: int
) -> None:
    measurements = _collect(tmp_path, _Provider())
    for retained in measurements["sources"]:
        decoded = json.loads(retained["content"])
        decoded["runtime_spec"]["settings"][name] = value
        decoded["provider_receipt"]["execution_settings"][name] = value
        _write_source(retained, decoded)

    with pytest.raises(JudgeMeasurementContractError, match="strict execution bounds"):
        _replay(measurements)


def test_offline_replay_rejects_boolean_integer_aliases(tmp_path: Path) -> None:
    measurements = _collect(tmp_path, _Provider())
    for retained in measurements["sources"]:
        decoded = json.loads(retained["content"])
        decoded["runtime_spec"]["settings"]["batch_size"] = True
        _write_source(retained, decoded)
    with pytest.raises(JudgeMeasurementContractError, match="strict execution bounds"):
        _replay(measurements)


def test_offline_runtime_source_replay_rejects_malformed_evidence_and_records(
    tmp_path: Path,
) -> None:
    measurements = _collect(tmp_path, _Provider())
    source = json.loads(measurements["sources"][0]["content"])
    plan = cast(dict[str, Any], _plan())

    malformed = copy.deepcopy(source)
    malformed["runtime_spec"] = {}
    assert "unsupported shape" in _runtime_provider_source_errors(malformed, plan)[0]

    malformed = copy.deepcopy(source)
    malformed["artifact_identity"] = {}
    assert "evidence is invalid" in _runtime_provider_source_errors(malformed, plan)[0]

    malformed = copy.deepcopy(source)
    malformed["runtime_spec"]["provider_name"] = "custom_runtime"
    errors = _runtime_provider_source_errors(malformed, plan)
    assert "retained runtime judge provider is unsupported" in errors
    assert "retained runtime judge provider differs from the plan" in errors

    malformed = copy.deepcopy(source)
    malformed["provider_receipt"]["capabilities"]["metrics"] = [
        "normalized_nll_per_utf8_byte"
    ]
    errors = _runtime_provider_source_errors(malformed, plan)
    assert any("lacks required text capabilities" in error for error in errors)

    malformed = copy.deepcopy(source)
    malformed["trials"][0]["attempts"] = []
    assert any(
        "must contain one attempt" in error
        for error in _runtime_provider_source_errors(malformed, plan)
    )

    malformed = copy.deepcopy(source)
    malformed["trials"][0]["attempts"][0]["request"] = None
    assert any(
        "request is invalid" in error
        for error in _runtime_provider_source_errors(malformed, plan)
    )

    malformed = copy.deepcopy(source)
    malformed["trials"][0]["attempts"][0]["response"]["text"] = "different"
    assert any(
        "output differs" in error
        for error in _runtime_provider_source_errors(malformed, plan)
    )
