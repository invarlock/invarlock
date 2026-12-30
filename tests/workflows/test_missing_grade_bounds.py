"""Missing grades must not erase known siblings in aggregate diagnostics."""

import json
from fractions import Fraction

import pytest
from typer.testing import CliRunner

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.cli.app import app
from invarlock.workflows.contracts import digest, encode, read
from tests.workflows.test_session_boundaries import approve, run


@pytest.mark.parametrize("name", ["intake", "writing"])
def test_missing_sibling_bounds_leave_receipt_and_critical_decisions_intact(
    tmp_path, name
):
    path, trust, key = generate(tmp_path, selection=[name], variants=2, compact=True)
    plan = read(path)
    first, second = (f"{name}/t0-case0/v{i}" for i in range(2))
    script = tmp_path / "subject.json"
    answers = read(script)
    answers[second] = [None]
    binary = name == "intake"
    if binary:
        answers[first] = ["{}"]
    script.write_bytes(encode(answers))
    plan["subject"]["artifact"] = digest(answers)
    approve(path, trust, plan)
    evidence, html = tmp_path / "evidence", tmp_path / "details.html"
    signed = run(path, trust, key, tmp_path / "journal", evidence)
    key.unlink()
    profile = signed["workflows"][0]
    assert profile["scenario_results"]["identification_bounds"] == [-1, 0]
    assert profile["unit_results"]["delta"] is None
    assert profile["pending_critical"] == [second]
    assert profile["critical_failures"] == ([first] if binary else [])
    assert signed["policy_result"] == (
        "regression" if binary else "insufficient_evidence"
    )
    original = (evidence / "workflow.json").read_bytes()
    cli = CliRunner()
    command = ["report", str(evidence), "--trust-profile", str(trust), "--explain"]
    result = cli.invoke(app, [*command, "--json", "--html", str(html)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    extra = report.pop("explanation")
    assert encode(report) == encode(signed) == encode(workflows.verify(evidence, trust))
    assert original == (evidence / "workflow.json").read_bytes()
    aggregate = ["-1", "-1"] if binary else ["-1/2", "0"]
    assert extra["missing_grade_bounds"][name] == {
        "variants": ["-1", "-1/2"] if binary else aggregate,
        "scenarios": aggregate,
        "units": aggregate,
    }
    text = cli.invoke(app, command)
    assert text.exit_code == 0
    for view in (text.stdout, html.read_text()):
        assert "Missing-grade bounds" in view
        assert f"Units {aggregate[0]} to {aggregate[1]}" in view
        assert "outer bounds" in view


@pytest.mark.parametrize("aggregation", ["all", "mean"])
def test_unequal_groups_and_variant_counts(aggregation):
    from invarlock.workflows.analysis import missing_grade_bounds

    def value(score):
        if aggregation == "all":
            return {"score": score, "mechanical": score}
        return {
            "score": float(score) if score is not None else None,
            "mechanical": 1,
            "score_exact": str(score) if score is not None else None,
        }

    def pair(unit, case, variant, a, b):
        return {
            "unit": unit,
            "id": f"workflow/{case}/{variant}",
            "baseline": value(a),
            "subject": value(b),
        }

    # Repeated unit labels need not be adjacent. Lower-is-better changes
    # the meaning of the sign, never the subject-minus-baseline convention.
    mean = aggregation == "mean"
    workflow = {
        "aggregation": aggregation,
        "direction": "lower" if mean else "higher",
        "variants": [
            pair("u", 1, 1, None, 1),
            pair("u", 1, 2, 0, 1),
            pair("v", 2, 1, 1, None),
            pair("u", 3, 1, 0, Fraction(1, 3) if mean else 0),
        ],
    }
    assert missing_grade_bounds(workflow) == (
        {
            "variants": ["1/12", "7/12"],
            "scenarios": ["-1/18", "4/9"],
            "units": ["-7/24", "1/3"],
        }
        if mean
        else {
            "variants": ["0", "1/2"],
            "scenarios": ["0", "1/3"],
            "units": ["-1/2", "0"],
        }
    )


@pytest.mark.parametrize("direction,worst", [("higher", "0"), ("lower", "1")])
def test_missing_rating_cannot_undo_failed_mechanical_check(direction, worst):
    from invarlock.workflows.analysis import missing_grade_bounds

    row = {
        "id": "work/case/one",
        "unit": "u",
        "baseline": {"score": 0, "score_exact": "0", "mechanical": 1},
        "subject": {"score": None, "score_exact": None, "mechanical": 0},
    }
    workflow = {"aggregation": "mean", "direction": direction, "variants": [row]}
    assert missing_grade_bounds(workflow)["units"] == [worst, worst]
