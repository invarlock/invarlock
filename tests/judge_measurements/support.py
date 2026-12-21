"""Construct fresh judge trials, publications and recipient policy fixtures."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
from pathlib import Path
from typing import Any, NamedTuple, cast

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from invarlock.engine import evaluated_subject_digest
from invarlock.evaluation_records.cases import case_set_digest
from invarlock.evaluation_records.io import run_digest
from invarlock.judge_measurement_types import JudgeMeasurementPlan, JudgeMeasurements
from invarlock.judge_measurements import contracts
from invarlock.judge_measurements.acceptance import (
    verify_judge_evidence_with_policy,
    write_signed_judge_verification_receipt,
)
from invarlock.judge_measurements.analysis import analyze_measurements
from invarlock.judge_measurements.contracts import (
    canonical_payload,
    expected_trial_id,
    measurement_plan_digest,
)
from invarlock.judge_measurements.evidence import (
    publish_judge_evidence,
    signed_envelope_bytes,
)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "judge_measurements"


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _plan() -> JudgeMeasurementPlan:
    return cast(JudgeMeasurementPlan, _fixture("plan.json"))


def _measurements() -> JudgeMeasurements:
    return cast(JudgeMeasurements, _fixture("measurements.json"))


def _run(side: str) -> dict[str, Any]:
    return _fixture(f"{side}_run.json")


def _retain_trials(value: JudgeMeasurements) -> None:
    """Refresh the retained source only, preserving any invalid completeness fields."""
    _replace_source(
        value, {"format": contracts.SOURCE_FORMAT, "trials": value["trials"]}
    )


def _replace_source(value: JudgeMeasurements, payload_value: object) -> None:
    source = value["sources"][0]
    payload = contracts.canonical_payload(payload_value)
    source["content"] = payload.decode("utf-8")
    source["byte_size"] = len(payload)
    source["sha256"] = hashlib.sha256(payload).hexdigest()


def _bind_plan(value: JudgeMeasurements, plan: JudgeMeasurementPlan) -> None:
    digest = contracts.measurement_plan_digest(plan)
    value["plan_sha256"] = digest
    for trial in value["trials"]:
        trial["plan_sha256"] = digest
        trial["trial_id"] = contracts.expected_trial_id(
            digest, trial["case_id"], trial["side"], trial["repetition"]
        )
    _retain_trials(value)


def _assert_measurement_error(
    value: JudgeMeasurements, message: str, *, retain: bool = True
) -> None:
    if retain:
        _retain_trials(value)
    with pytest.raises(contracts.JudgeMeasurementContractError, match=message):
        contracts.validate_measurements(
            value,
            _plan(),
            baseline_run=_run("baseline"),
            subject_run=_run("subject"),
        )


def _runs(plan):
    runs = []
    for side in ("baseline", "subject"):
        run = _run(side)
        template = run["records"][0]
        run["records"] = [
            {**copy.deepcopy(template), "id": case["case_id"]}
            for case in plan["sampling"]["case_units"]
        ]
        runs.append(run)
    return runs


def _analyze(plan, data, policy):
    baseline, subject = _runs(plan)
    return analyze_measurements(
        plan, data, policy, baseline_run=baseline, subject_run=subject
    )


def _retain(data: JudgeMeasurements) -> None:
    """Refresh a generated trial set and its derived completeness counts."""
    _retain_trials(data)
    count = sum(trial["status"] == "complete" for trial in data["trials"])
    data["completeness"].update(
        completed_trials=count,
        status="complete"
        if count == data["completeness"]["expected_trials"]
        else "incomplete",
    )


def _bundle(
    *,
    groups: tuple[str, ...] = tuple(f"u{i}" for i in range(16)),
    repetitions: int = 1,
    baseline: int = 0,
    subject: int = 1,
) -> tuple[JudgeMeasurementPlan, JudgeMeasurements]:
    plan = _plan()
    data = _measurements()
    plan["sampling"]["case_units"] = [
        {"case_id": f"case-{i}", "unit_id": group} for i, group in enumerate(groups)
    ]
    binding = plan["answer_bindings"][0]
    plan["answer_bindings"] = [
        {**binding, "case_id": case["case_id"]}
        for case in plan["sampling"]["case_units"]
    ]
    expected = len(groups) * repetitions * 2
    plan["schedule"].update(repetitions=repetitions, expected_trials=expected)
    baseline_run, subject_run = _runs(plan)
    plan["baseline_run_sha256"] = run_digest(baseline_run)
    plan["subject_run_sha256"] = run_digest(subject_run)
    plan["case_set_sha256"] = case_set_digest(
        {
            "format": "invarlock/evaluation-case-set-v1",
            "cases": [
                {key: row[key] for key in ("id", "input", "expected", "metadata")}
                for row in baseline_run["records"]
            ],
        }
    )
    digest = measurement_plan_digest(plan)
    templates = data["trials"]
    data["trials"] = []
    for case in plan["sampling"]["case_units"]:
        for template, value in zip(templates, (baseline, subject), strict=True):
            for rep in range(1, repetitions + 1):
                trial = copy.deepcopy(template)
                trial.update(
                    case_id=case["case_id"],
                    repetition=rep,
                    plan_sha256=digest,
                    trial_id=expected_trial_id(
                        digest, case["case_id"], trial["side"], rep
                    ),
                )
                trial["attempts"][0]["source"]["record_index"] = len(data["trials"])
                trial["attempts"][0]["source"]["model_event_id"] = (
                    f"event-{len(data['trials'])}"
                )
                trial["attempts"][0]["request_id"] = f"request-{len(data['trials'])}"
                rating = "correct" if value else "incorrect"
                response = canonical_payload({"rating": rating})
                trial["attempts"][0]["response"] = {
                    "media_type": "application/json",
                    "text": response.decode(),
                    "sha256": hashlib.sha256(response).hexdigest(),
                }
                trial["parse"].update(rating=rating, value=str(value))
                data["trials"].append(trial)
    data["plan_sha256"] = digest
    data["completeness"].update(expected_trials=expected, recorded_trials=expected)
    _retain(data)
    return plan, data


ACCEPTANCE_FIXTURES = (
    Path(__file__).parents[1] / "fixtures" / "judge_measurement_acceptance"
)
KEY = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
VERIFIER_KEY = Ed25519PrivateKey.from_private_bytes(bytes(reversed(range(32))))


def _json(path):
    return json.loads(path.read_text())


def _write(path, value):
    path.write_bytes(canonical_payload(value) + b"\n")


def _verifier_key_path(tmp_path):
    path = tmp_path / "verifier.pem"
    path.write_bytes(
        VERIFIER_KEY.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    path.chmod(0o600)
    return path


def _publish(
    tmp_path,
    *,
    role="required",
    baseline=0,
    subject=1,
    incomplete=False,
    signed=True,
    policy_changes=None,
):
    plan, data = _bundle(baseline=baseline, subject=subject)
    runs = _runs(plan)
    if incomplete:
        trial = data["trials"][0]
        trial["status"] = "incomplete"
        trial["parse"] = {"status": "invalid", "rating": None, "value": None}
        response = b'{"rating":"invalid"}'
        trial["attempts"][0]["response"].update(
            text=response.decode(), sha256=hashlib.sha256(response).hexdigest()
        )
        _retain(data)
    analysis_policy = _json(FIXTURES / "analysis_policy.json")
    analysis_policy.update(
        plan_sha256=measurement_plan_digest(plan),
        decision_role=role,
        minimum_units=1,
        maximum_interval_width="2",
        allowed_degradation="0",
    )
    analysis_policy.update(policy_changes or {})
    publication = publish_judge_evidence(
        tmp_path / "evidence",
        plan=plan,
        measurements=data,
        baseline_run=runs[0],
        subject_run=runs[1],
        analysis_policy=analysis_policy,
        signing_key=KEY if signed else None,
        signer_identity="example-signer" if signed else None,
    )
    # Test-owned recipient expectations are supplied separately from the evidence.
    public_key = KEY.public_key().public_bytes_raw()
    recipient = {
        "format": "invarlock/judge-measurement-recipient-policy-v1",
        "decision_scope": "bounded-judge-fixed-benchmark-v1",
        "intended_subject": evaluated_subject_digest(runs[1]),
        "required_metric_name": analysis_policy["metric_name"],
        "trusted_signer": {
            "identity": "example-signer",
            "public_key_sha256": "sha256:" + hashlib.sha256(public_key).hexdigest(),
        },
        "bindings": copy.deepcopy(publication.envelope["bindings"]),
        "required_decision": "pass",
    }
    policy_path = tmp_path / "recipient.json"
    _write(policy_path, recipient)
    return publication, policy_path


class _IssuedJudgeReceipt(NamedTuple):
    path: Path
    evidence_path: Path
    policy_path: Path
    verifier_fingerprint: str


def _issue_judge_receipt(tmp_path: Path) -> _IssuedJudgeReceipt:
    """Issue a fresh receipt for a newly published and locally verified comparison."""
    publication, policy_path = _publish(tmp_path)
    local = verify_judge_evidence_with_policy(publication.path, policy_path)
    receipt_path = tmp_path / "signed-receipt.json"
    fingerprint = write_signed_judge_verification_receipt(
        publication.path,
        local,
        receipt_path,
        recipient_policy_path=policy_path,
        verifier_identity="example-verifier",
        verifier_signing_key_path=_verifier_key_path(tmp_path),
    )
    return _IssuedJudgeReceipt(receipt_path, publication.path, policy_path, fingerprint)


def _resign(path):
    envelope = _json(path / "envelope.json")
    envelope["signature"] = base64.b64encode(
        KEY.sign(signed_envelope_bytes(envelope))
    ).decode()
    _write(path / "envelope.json", envelope)
