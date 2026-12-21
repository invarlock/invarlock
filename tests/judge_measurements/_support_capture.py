"""Evaluator capture requests and synthetic judge inputs."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from invarlock.cli.app import app
from invarlock.engine import captured_request_digest, normalize_captured_request
from invarlock.evaluation_records.adapters import load_run
from invarlock.evaluation_records.io import run_digest
from invarlock.judge_measurements.analysis import (
    analyze_measurements,
    decode_analysis_policy,
)
from invarlock.judge_measurements.captured_workflow import prepare_evaluator_judge
from invarlock.judge_measurements.evidence import DECISION_SCOPE, object_sha256
from tests._support_evidence_pack_signing import write_signing_key as _key
from tests.core._support_native_judge import _completed_measurements, _recipe

SIGNER = "reviewed-capture-signer"


def _write_request(tmp_path, sources, runs):
    recipe = _recipe([row["id"] for row in runs[0]["records"]])
    recipe["analysis"]["allowed_degradation"] = "1"
    plan, policy = prepare_evaluator_judge(recipe, *runs)
    measurements = _completed_measurements(
        plan=plan, baseline_run=runs[0], subject_run=runs[1]
    )
    analysis = analyze_measurements(
        plan,
        measurements,
        decode_analysis_policy(policy, plan=plan),
        baseline_run=runs[0],
        subject_run=runs[1],
    ).to_dict()
    assert analysis["decision"] == "pass"
    (tmp_path / "policy.json").write_text(json.dumps(recipe))
    (tmp_path / "measurements.json").write_text(json.dumps(measurements))
    value = {
        "format_version": "invarlock/evaluation-request-v2",
        "execution": {"mode": "captured"},
        "comparison": {
            "baseline": sources[0],
            "subject": sources[1],
            "metric": "judge",
            "policy": "policy.json",
            "judge": {
                "workspace": "judge-work",
                "signer_identity": SIGNER,
                "measurements": "measurements.json",
            },
        },
        "output": {"evidence": "evidence"},
    }
    request = tmp_path / "request.yaml"
    request.write_text(yaml.safe_dump(value))
    key, fingerprint = _key(tmp_path / "signer.pem")
    recipient = {
        "format": "invarlock/judge-measurement-recipient-policy-v1",
        "decision_scope": DECISION_SCOPE,
        "intended_subject": runs[1]["artifact_digest"],
        "required_metric_name": policy["metric_name"],
        "trusted_signer": {"identity": SIGNER, "public_key_sha256": fingerprint},
        "bindings": {
            "baseline_run_sha256": run_digest(runs[0]),
            "subject_run_sha256": run_digest(runs[1]),
            "case_set_sha256": plan["case_set_sha256"],
            "plan_sha256": object_sha256(plan),
            "measurements_sha256": object_sha256(measurements),
            "analysis_policy_sha256": object_sha256(policy),
            "analysis_result_sha256": object_sha256(analysis),
        },
        "required_decision": "pass",
    }
    recipient_path = tmp_path / "recipient.json"
    recipient_path.write_text(json.dumps(recipient))
    return request, key, recipient_path


def _journey(tmp_path, request, key, recipient, runs):
    runner = CliRunner()
    evaluation = runner.invoke(
        app, ["evaluate", str(request), "--signing-key", str(key), "--json"]
    )
    assert evaluation.exit_code == 0, evaluation.output
    result = json.loads(evaluation.stdout)
    assert result["kind"] == "judge"
    assert result["authentication"] == "signed"
    assert result["source_assurance"] == "captured_inputs"
    assert result["decision"] == "pass"
    evidence = tmp_path / "evidence"
    assert not (evidence / "native_capture.json").exists()
    assert not (tmp_path / "judge-work").exists()
    for side, expected in zip(("baseline", "subject"), runs, strict=True):
        assert json.loads((evidence / f"{side}_run.json").read_bytes()) == expected
    verification = runner.invoke(
        app, ["verify", str(evidence), "--trust-profile", str(recipient), "--json"]
    )
    assert verification.exit_code == 0, verification.output
    verified = json.loads(verification.stdout)
    assert verified["kind"] == "judge"
    assert verified["authenticated"] and verified["replayed"] and verified["accepted"]
    report = runner.invoke(app, ["report", str(evidence), "--json"])
    assert report.exit_code == 0, report.output
    rendered = json.loads(report.stdout)
    assert rendered["analysis"]["decision"] == "pass"
    assert (
        rendered["assurance"]["authentication"]
        == "signature_present_not_recipient_authorized"
    )
    html_path = tmp_path / "report.html"
    html = runner.invoke(app, ["report", str(evidence), "--html", str(html_path)])
    assert html.exit_code == 0, html.output
    assert runs[0]["source"]["name"] in html_path.read_text()


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "examples/captured-results/references/langfuse"


def retained_sources(tmp_path, metric):
    reference = json.loads((REFERENCE / "reference.json").read_bytes())
    sources, runs = [], []
    for side in ("baseline", "subject"):
        name = f"{metric}-{side}.json"
        raw = (REFERENCE / name).read_bytes()
        binding = reference["exports"][name]
        assert "sha256:" + hashlib.sha256(raw).hexdigest() == binding["sha256"]
        origin = reference["sources"][name]
        original_bytes = (ROOT / origin["path"]).read_bytes()
        assert (
            "sha256:" + hashlib.sha256(original_bytes).hexdigest() == origin["sha256"]
        )
        original_rows = {
            row["id"]: row for row in json.loads(original_bytes)["records"]
        }
        native_rows = json.loads(raw)["result"]["item_results"]
        assert len(native_rows) == binding["record_count"] == len(original_rows) == 400
        assert {row["item"]["metadata"]["invarlock_id"] for row in native_rows} == set(
            original_rows
        )
        for native in native_rows:
            metadata = native["item"]["metadata"]
            original = original_rows[metadata["invarlock_id"]]
            assert metadata["invarlock_retained_source_sha256"] == origin["sha256"]
            assert native["item"]["input"] == original["input"]
            assert native["item"]["expected_output"] == original["expected"]
            assert native["output"] == original["output"]
            assert {
                key: value
                for key, value in metadata.items()
                if not key.startswith("invarlock_")
            } == original["metadata"]
            if metric == "normalized_nll":
                assert (
                    metadata["invarlock_original_likelihood"] == original["likelihood"]
                )
                assert metadata["invarlock_likelihood"] == {
                    **original["likelihood"],
                    "source": {"name": "langfuse", "version": "4.14.1"},
                }
        path = tmp_path / name
        path.write_bytes(raw)
        source = {
            "adapter": "langfuse-json",
            "source": {"name": "langfuse", "version": "4.14.1"},
            "run_id": binding["run_id"],
            "artifact_digest": binding["artifact_digest"],
        }
        if "service_identity" in binding:
            source["service_identity"] = binding["service_identity"]
        runs.append(load_run(path, **source))
        sources.append({"path": name, **source})
    return sources, runs


def comparison_request(tmp_path, metric):
    sources, runs = retained_sources(tmp_path, metric)
    origin = (
        ROOT / "examples/hosted-service/references/mistral-7b-http"
        if metric == "exact_match"
        else ROOT / "examples/captured-results/references/mistral-7b-likelihood"
    )
    policy = json.loads((origin / "evidence/inputs/policy.json").read_bytes())
    (tmp_path / "policy.json").write_text(json.dumps(policy))
    request = {
        "format_version": "invarlock/evaluation-request-v2",
        "execution": {"mode": "captured"},
        "comparison": {
            "baseline": sources[0],
            "subject": sources[1],
            "policy": "policy.json",
        },
        "output": {"evidence": "evidence"},
    }
    request_path = tmp_path / "request.yaml"
    request_path.write_text(yaml.safe_dump(request))
    key, fingerprint = _key(tmp_path / "signer.pem")
    verifier, _ = _key(tmp_path / "verifier.pem")
    trust = {
        "format": "invarlock/trust-inputs-v2",
        "kind": "captured",
        "policy": {"path": "policy.json"},
        "anchors": {
            "baseline_run_digest": run_digest(runs[0]),
            "subject_run_digest": run_digest(runs[1]),
            "request_digest": captured_request_digest(
                normalize_captured_request(
                    request,
                    baseline=runs[0],
                    subject=runs[1],
                    policy=policy,
                )
            ),
            "evidence_signer_fingerprint": fingerprint,
        },
        "verifier": {
            "identity": "langfuse-recipient",
            "signing_key_path": verifier.name,
        },
    }
    trust_path = tmp_path / "trust.json"
    trust_path.write_text(json.dumps(trust))
    return request_path, key, trust_path, runs


def synthetic_judge_request(tmp_path):
    """Synthetic full judge measurements test plumbing, not actual model judging."""
    raw = json.loads((REFERENCE / "exact_match-baseline.json").read_bytes())
    sources, runs = [], []
    for side, marker in (("baseline", "a"), ("subject", "b")):
        exported = copy.deepcopy(raw)
        exported["result"]["run_name"] = f"synthetic-judge-{side}"
        exported["result"]["item_results"] = [
            {
                "item": {
                    "input": "Capital of France?",
                    "expected_output": "Paris",
                    "metadata": {"invarlock_id": "case-1"},
                },
                "output": "Paris",
                "evaluations": [{"name": "judge", "value": 1.0}],
                "trace_id": None,
                "dataset_run_id": None,
            }
        ]
        path = tmp_path / f"{side}.json"
        path.write_text(json.dumps(exported))
        source = {
            "adapter": "langfuse-json",
            "source": {"name": "langfuse", "version": "4.14.1"},
            "run_id": exported["result"]["run_name"],
            "artifact_digest": "sha256:" + marker * 64,
        }
        runs.append(load_run(path, **source))
        sources.append({"path": path.name, **source})
    return (*_write_request(tmp_path, sources, runs), runs)
