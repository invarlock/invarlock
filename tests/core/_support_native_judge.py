"""Offline judge recipes, imports and synthetic measurements."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

from invarlock.judge_measurements.contracts import (
    canonical_payload,
    expected_trial_id,
    measurement_plan_digest,
    render_judge_request,
)
from tests._support_evidence_pack_signing import write_signing_key as _key
from tests._support_native import _materialize_request
from tests.judge_measurements.support import _retain_trials

FIXTURES = Path(__file__).parents[1] / "fixtures" / "judge_measurements"


def _recipe(case_ids=("one", "two")):
    plan = json.loads((FIXTURES / "plan.json").read_text())
    for field in (
        "case_set_sha256",
        "baseline_run_sha256",
        "subject_run_sha256",
        "answer_bindings",
    ):
        del plan[field]
    del plan["rubric"]["sha256"]
    del plan["schedule"]["expected_trials"]
    plan["sampling"]["case_units"] = [
        {"case_id": name, "unit_id": name} for name in case_ids
    ]
    plan["judge"].update(
        provider="openai",
        requested_model="openai/gpt-4o-2024-08-06",
        approved_resolved_models=["gpt-4o-2024-08-06"],
    )
    analysis = json.loads((FIXTURES / "analysis_policy.json").read_text())
    del analysis["plan_sha256"]
    analysis.update(
        minimum_units=1, maximum_interval_width="2", allowed_degradation="0"
    )
    collection = json.loads(
        (
            Path(__file__).parents[2] / "tests/judge_measurements/fixtures/export.json"
        ).read_text()
    )["collection"]
    collection["grader"] = plan["judge"]["requested_model"]
    return {
        "format": "invarlock/native-judge-policy-v1",
        "plan": plan,
        "analysis": analysis,
        "collection": collection,
        "runner": {
            "scorer_id": "factual-correctness",
            "invocation_timeout_seconds": 30,
        },
    }


def _select_judge(path):
    request = yaml.safe_load(path.read_text())
    request["comparison"].update(
        metric="judge",
        judge={"workspace": "judge-workspace", "signer_identity": "release"},
    )
    path.write_text(yaml.safe_dump(request))


def _incomplete_measurements(*, plan, **kwargs):
    if kwargs.get("status") is not None:
        kwargs["status"]["stop_reason"] = "deadline"
    digest = measurement_plan_digest(plan)
    trials = [
        {
            "trial_id": expected_trial_id(digest, binding["case_id"], side, repetition),
            "case_id": binding["case_id"],
            "side": side,
            "repetition": repetition,
            "answer_sha256": binding[f"{side}_answer_sha256"],
            "plan_sha256": digest,
            "status": "incomplete",
            "attempts": [],
            "selected_attempt": None,
            "parse": {"status": "unavailable", "rating": None, "value": None},
        }
        for binding in plan["answer_bindings"]
        for side in ("baseline", "subject")
        for repetition in range(1, plan["schedule"]["repetitions"] + 1)
    ]
    source = canonical_payload(
        {"format": "invarlock/retained-judge-json-v1", "trials": trials}
    )
    return {
        "format": "invarlock/judge-measurements-v1",
        "profile_id": plan["profile_id"],
        "plan_sha256": digest,
        "source_profile": "retained-judge-json-v1",
        "sources": [
            {
                "source_id": "offline",
                "profile": "retained-judge-json-v1",
                "encoding": "utf-8",
                "byte_size": len(source),
                "media_type": "application/json",
                "content": source.decode(),
                "sha256": hashlib.sha256(source).hexdigest(),
            }
        ],
        "trials": trials,
        "completeness": {
            "status": "incomplete",
            "expected_trials": len(trials),
            "recorded_trials": len(trials),
            "completed_trials": 0,
        },
    }


def _completed_measurements(*, plan, baseline_run, subject_run, **kwargs):
    if kwargs.get("status") is not None:
        kwargs["status"]["stop_reason"] = "complete"
    result = _incomplete_measurements(plan=plan)
    template = json.loads((FIXTURES / "measurements.json").read_bytes())["trials"][0][
        "attempts"
    ][0]
    records = {
        side: {row["id"]: row for row in run["records"]}
        for side, run in (("baseline", baseline_run), ("subject", subject_run))
    }
    per_case = plan["prompt"].get("reference_mode") == "per_case"
    for index, trial in enumerate(result["trials"]):
        case_id = trial["case_id"]
        row = records[trial["side"]][case_id]
        request = render_judge_request(
            plan,
            input_text=row["input"],
            answer_text=row["output"],
            reference_text=records["baseline"][case_id]["expected"]
            if per_case
            else None,
        )
        attempt = copy.deepcopy(template)
        attempt.update(
            resolved_model=plan["judge"]["approved_resolved_models"][0],
            request={
                "text": request.decode(),
                "sha256": hashlib.sha256(request).hexdigest(),
                "media_type": "application/json",
            },
            request_id=f"request-{index}",
        )
        attempt["source"].update(
            source_id="offline", record_index=index, model_event_id=f"event-{index}"
        )
        trial.update(
            attempts=[attempt],
            status="complete",
            selected_attempt=1,
            parse={"status": "ok", "rating": "correct", "value": "1"},
        )
    _retain_trials(result)
    result["completeness"].update(
        status="complete", completed_trials=len(result["trials"])
    )
    return result


def _import(tmp_path):
    material = _materialize_request(tmp_path, policy_document=_recipe())
    path = material["request"]
    _select_judge(path)
    key, _ = _key(tmp_path / "evidence.pem")
    return path, key, material
