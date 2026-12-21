"""Native capture, publication and workspace fixtures."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from invarlock.evidence_pack_contract import canonical_json_bytes, sha256_digest
from invarlock.judge_measurements import native_workflow as workflow
from invarlock.judge_measurements.native_capture import validate_native_capture
from tests.evidence_packs._support_publication import (
    _request,
    _schedule,
    _side_evidence,
)


def _capture(tmp_path, *, observations=()):
    from invarlock.judge_measurements.native_capture import create_native_capture

    schedule = _schedule()
    fixtures = Path(__file__).parents[1] / "fixtures" / "judge_measurements"
    plan = json.loads((fixtures / "plan.json").read_text())
    for key in (
        "case_set_sha256",
        "baseline_run_sha256",
        "subject_run_sha256",
        "answer_bindings",
    ):
        del plan[key]
    del plan["rubric"]["sha256"]
    del plan["schedule"]["expected_trials"]
    plan["sampling"]["case_units"] = [
        {"case_id": row.record_id, "unit_id": row.record_id} for row in schedule.records
    ]
    analysis = json.loads((fixtures / "analysis_policy.json").read_text())
    del analysis["plan_sha256"]
    analysis.update(
        minimum_units=1, maximum_interval_width="2", allowed_degradation="0"
    )
    recipe = {
        "format": "invarlock/native-judge-policy-v1",
        "plan": plan,
        "analysis": analysis,
        "runner": {
            "scorer_id": "factual-correctness",
            "invocation_timeout_seconds": 120,
        },
        "collection": {
            "grader": "example-judge",
            "inspect_version": "0.3.263",
            "profile": "inspect-text-frozen-answer-v1",
            "epochs": 1,
            "log_model_api": True,
            "log_samples": True,
            "sdk_max_retries": 0,
            "tools": False,
            "max_calls": 4,
            "max_input_tokens": 4000,
            "max_output_tokens": 512,
            "max_cost_microusd": 2000000,
            "input_tokens_per_call": 1000,
            "cost_microusd_per_call": 500000,
            "concurrency": 1,
            "requests_per_minute": 10,
            "request_timeout_seconds": 30,
        },
    }
    policy = canonical_json_bytes(recipe)
    sides = [
        _side_evidence(
            tmp_path / side,
            schedule=schedule,
            image_digest="sha256:" + marker * 64,
            artifact_marker=artifact,
            outputs=("A", "B"),
            role=side,
            policy_digest=sha256_digest(policy),
        )
        for side, marker, artifact in (("baseline", "a", "c"), ("subject", "b", "d"))
    ]
    request = _request("judge")
    request["comparison"]["judge"] = {
        "workspace": "judge",
        "signer_identity": "example-signer",
    }
    if observations:
        request["observations"] = [
            {
                "id": item.observation_id,
                "kind": item.kind,
                "scope": item.scope,
                "payload_digest": sha256_digest(item.payload),
            }
            for item in observations
        ]
    return create_native_capture(
        request,
        schedule.to_payload(),
        policy,
        recipe,
        *sides,
        observations=observations,
    )


def _publication(tmp_path, *, observations=()):
    import hashlib

    from invarlock.judge_measurements.contracts import (
        expected_trial_id,
        measurement_plan_digest,
        render_judge_request,
    )
    from invarlock.judge_measurements.evidence import publish_judge_evidence
    from invarlock.judge_measurements.native_capture import validate_native_capture
    from invarlock.judge_measurements.native_recipe import finalize_native_plan
    from tests.judge_measurements.support import KEY, _bundle, _retain

    capture = _capture(tmp_path, observations=observations)
    baseline, subject = validate_native_capture(capture)
    plan, policy = finalize_native_plan(capture["recipe"], baseline, subject)
    _, measurements = _bundle(groups=("u0", "u1"))
    digest = measurement_plan_digest(plan)
    measurements["plan_sha256"] = digest
    for trial in measurements["trials"]:
        index = int(trial["case_id"].split("-")[1])
        run = baseline if trial["side"] == "baseline" else subject
        row = run["records"][index]
        trial.update(
            case_id=row["id"],
            plan_sha256=digest,
            trial_id=expected_trial_id(
                digest, row["id"], trial["side"], trial["repetition"]
            ),
            answer_sha256=hashlib.sha256(row["output"].encode()).hexdigest(),
        )
        request = render_judge_request(
            plan, input_text=row["input"], answer_text=row["output"]
        )
        trial["attempts"][0]["request"].update(
            text=request.decode(), sha256=hashlib.sha256(request).hexdigest()
        )
    _retain(measurements)
    publication = publish_judge_evidence(
        tmp_path / "evidence",
        plan=plan,
        measurements=measurements,
        baseline_run=baseline,
        subject_run=subject,
        analysis_policy=policy,
        native_capture=capture,
        signing_key=KEY,
        signer_identity="example-signer",
    )
    return publication


@pytest.fixture
def native(tmp_path, monkeypatch):
    frozen = _capture(tmp_path / "source")
    baseline, subject = validate_native_capture(frozen)
    request = SimpleNamespace(
        comparison=SimpleNamespace(
            judge=SimpleNamespace(
                workspace=tmp_path / "workspace", signer_identity="native-signer"
            )
        ),
        execution=SimpleNamespace(mode="import"),
        output=SimpleNamespace(evidence=tmp_path / "result"),
    )
    monkeypatch.setattr(workflow, "collection_preflight", lambda *_: {})
    monkeypatch.setattr(
        workflow,
        "collection_api",
        lambda: SimpleNamespace(
            CollectionOptions=lambda **kwargs: kwargs,
            prepare_collection=lambda *_args, **_kwargs: {"budget_exhausted": False},
        ),
    )
    kwargs = {
        "request": request,
        "normalized_request": frozen["normalized_request"],
        "schedule": frozen["schedule"],
        "policy_bytes": base64.b64decode(frozen["policy_base64"]),
        "signing_key": Ed25519PrivateKey.generate(),
        "expected_artifact_digests": {
            "baseline": baseline["artifact_digest"],
            "subject": subject["artifact_digest"],
        },
        "expected_runtime_digests": {
            side: run["records"][0]["context"]["runtime_digest"]
            for side, run in (("baseline", baseline), ("subject", subject))
        },
    }
    return frozen, kwargs
