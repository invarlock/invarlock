"""Signed scorer journeys from retained Langfuse SDK exports, without SDK imports."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from invarlock.cli.app import app
from tests.judge_measurements._support_capture import (
    _journey,
    comparison_request,
    synthetic_judge_request,
)


@pytest.mark.parametrize(
    "metric,decision,status",
    [
        ("exact_match", "pass", 0),
        ("normalized_nll", "regression", 7),
    ],
)
def test_retained_real_sdk_exports_evaluate_verify_report(
    tmp_path, metric, decision, status
):
    request, key, trust, runs = comparison_request(tmp_path, metric)
    runner = CliRunner()
    evaluated = runner.invoke(
        app,
        [
            "evaluate",
            str(request),
            "--signing-key",
            str(key),
            "--fail-on-policy",
            "--json",
        ],
    )
    assert evaluated.exit_code == status, evaluated.output
    result = json.loads(evaluated.stdout)
    assert result["decision"] == decision
    assert result["authentication"] == "signed"
    evidence = tmp_path / "evidence"
    verified = runner.invoke(
        app,
        [
            "verify",
            str(evidence),
            "--trust-profile",
            str(trust),
            "--receipt",
            str(tmp_path / "verification.receipt.json"),
            "--json",
        ],
    )
    assert verified.exit_code == status, verified.output
    verification = json.loads(verified.stdout)
    assert verification["integrity_ok"] and verification["replay_status"] == "completed"
    assert verification["decision"] == decision
    report = runner.invoke(app, ["report", str(evidence), "--json"])
    assert report.exit_code == 0, report.output
    report_document = json.loads(report.stdout)
    assert report_document
    comparison = json.loads((evidence / "reports/evaluation.report.json").read_bytes())
    assert comparison["metrics"][0]["count"] == 400
    if metric == "normalized_nll":
        assert comparison["metrics"][0]["baseline_mean"] == pytest.approx(
            0.5446367517489973
        )
        assert comparison["metrics"][0]["subject_mean"] == pytest.approx(
            0.5942868193385209
        )
    html = tmp_path / "report.html"
    rendered = runner.invoke(app, ["report", str(evidence), "--html", str(html)])
    assert rendered.exit_code == 0, rendered.output
    assert "langfuse" in html.read_text()
    for side, run in zip(("baseline", "subject"), runs, strict=True):
        assert json.loads((evidence / f"records/{side}.json").read_bytes()) == run


def test_langfuse_judge_replays_full_synthetic_measurements(tmp_path):
    request, key, recipient, runs = synthetic_judge_request(tmp_path)
    _journey(tmp_path, request, key, recipient, runs)


def test_langfuse_scalar_judge_scores_do_not_replace_measurements(tmp_path):
    request, key, _, _ = synthetic_judge_request(tmp_path)
    (tmp_path / "measurements.json").write_text(json.dumps({"score": 1.0}))
    result = CliRunner().invoke(
        app,
        [
            "evaluate",
            str(request),
            "--signing-key",
            str(key),
            "--fail-on-policy",
            "--json",
        ],
    )
    assert result.exit_code != 0
    assert not (tmp_path / "evidence").exists()
