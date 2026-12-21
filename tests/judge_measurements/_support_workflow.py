"""Staged judge workflows and endpoint requests."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
import yaml

from invarlock.core.evaluation_request import load_evaluation_request
from invarlock.evaluation_comparison.comparison import make_run
from invarlock.judge_measurements.contracts import canonical_payload
from invarlock.judge_measurements.native_recipe import finalize_native_plan
from invarlock.judge_measurements.workflow import load_judge_request
from tests.core._support_native_judge import _recipe
from tests.core._support_requests import collected

FIXTURES = Path(__file__).parents[1] / "fixtures" / "judge_measurements"


@pytest.fixture
def staged(tmp_path):
    for name in (
        "plan",
        "measurements",
        "baseline_run",
        "subject_run",
        "analysis_policy",
    ):
        shutil.copyfile(FIXTURES / f"{name}.json", tmp_path / f"{name}.json")
    value = {
        "format_version": "invarlock/evaluation-request-v3",
        "execution": {"mode": "judge_import", "collection": None},
        "comparison": {
            "plan": "plan.json",
            "measurements": "measurements.json",
            "baseline_run": "baseline_run.json",
            "subject_run": "subject_run.json",
            "policy": "analysis_policy.json",
        },
        "output": {
            "evidence": "evidence",
            "signer_identity": "example-signer",
        },
    }
    path = tmp_path / "request.json"
    path.write_text(json.dumps(value))
    return path, value


def stage_collection(staged: tuple[Path, dict]) -> Path:
    """Point the staged request at the collection settings supplied by each test."""
    path, value = staged
    value["execution"] = {
        "mode": "judge_collect",
        "collection": {
            "integration": "inspect-judge",
            "configuration": "collection.json",
        },
    }
    value["comparison"]["measurements"] = None
    path.write_text(json.dumps(value))
    return path


def _request(tmp_path):
    records = [
        {"id": case, "input": f"Task {case}", "expected": answer, "output": answer}
        for case, answer in (("one", "A"), ("two", "B"))
    ]
    runs = []
    for side, marker in (("baseline", "a"), ("subject", "b")):
        run = make_run(
            records,
            source={"name": "existing-evaluator", "version": "1"},
            run_id=side,
            artifact_digest="sha256:" + marker * 64,
        )
        (tmp_path / f"{side}.json").write_text(json.dumps(run))
        runs.append(run)
    recipe = _recipe()
    (tmp_path / "policy.json").write_text(json.dumps(recipe))
    value = {
        "format_version": "invarlock/evaluation-request-v2",
        "execution": {"mode": "captured"},
        "comparison": {
            "baseline": {"path": "baseline.json", "adapter": "invarlock"},
            "subject": {"path": "subject.json", "adapter": "invarlock"},
            "metric": "judge",
            "policy": "policy.json",
            "judge": {"workspace": "judge-work", "signer_identity": "reviewed-signer"},
        },
        "output": {"evidence": "evidence"},
    }
    path = tmp_path / "request.yaml"
    path.write_text(yaml.safe_dump(value))
    return path, value, recipe, runs


def configuration(max_calls=4):
    return {
        "profile": "openai-compatible-text-frozen-answer-v1",
        "service": "vllm",
        "base_url": "http://127.0.0.1:8000/v1/",
        "model": "test/judge",
        "authentication": "none",
        "request_timeout_seconds": 30,
        "max_calls": max_calls,
        "max_input_bytes": 100000,
        "max_output_tokens": max_calls * 128,
    }


def recipe(case_ids=("one", "two")):
    value = _recipe(list(case_ids))
    value["plan"]["judge"].update(
        provider="openai_compatible",
        requested_model="test/judge",
        approved_resolved_models=["test/judge"],
        model_identity={"kind": "hosted_api", "weights_sha256": None},
        service_identity={
            "service": configuration()["service"],
            "endpoint_sha256": hashlib.sha256(
                configuration()["base_url"].encode()
            ).hexdigest(),
        },
    )
    value["plan"]["judge"]["config"].update(
        temperature="0", top_p="1", max_output_tokens=128, reasoning_effort=None, seed=7
    )
    value["plan"]["schedule"]["retry_on"] = []
    value["collection"] = configuration(len(case_ids) * 2)
    value["runner"] = {"scorer_id": "judge"}
    return value


def stage(tmp_path, route):
    path, value, _, runs = _request(tmp_path)
    policy = recipe()
    (tmp_path / "policy.json").write_bytes(canonical_payload(policy))
    if route == "captured":
        return load_evaluation_request(path)
    plan, analysis = finalize_native_plan(policy, *runs)
    for name, payload in (
        ("plan", plan),
        ("analysis", analysis),
        ("collection", policy["collection"]),
    ):
        (tmp_path / (name + ".json")).write_bytes(canonical_payload(payload))
    value = collected(tmp_path)
    value["execution"]["collection"].pop("model")
    value["execution"]["collection"]["integration"] = "openai-compatible-judge"
    value["comparison"]["policy"] = "analysis.json"
    path.write_text(yaml.safe_dump(value))
    return load_judge_request(path)
