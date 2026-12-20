"""Human preflight guidance uses the planned trials and validated frozen inputs."""

import json

import pytest
from typer.testing import CliRunner

from invarlock.cli.app import app
from invarlock.judge_measurements import native_workflow
from invarlock.judge_measurements.contracts import measurement_plan_digest
from tests.core.test_native_judge_transaction import _import
from tests.judge_measurements.test_captured_scorer_workflow import _request
from tests.judge_measurements.test_workflow import staged as staged

MATCH = "Same answer and normalized judge request on both sides"


def _preflight(path, *options, status=0):
    args = ["evaluate", str(path), "--preflight", *options]
    plain = CliRunner().invoke(app, args)
    structured = CliRunner().invoke(app, [*args, "--json"])
    assert plain.exit_code == structured.exit_code == status, plain.output
    assert "matching_input_cases" not in structured.output
    assert MATCH not in structured.output
    assert not (path.parent / "evidence").exists()
    return " ".join(plain.output.split()), json.loads(structured.output)


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(native_workflow, "collection_preflight", lambda _: {})
    monkeypatch.setattr(
        native_workflow, "collect_frozen", lambda **kw: pytest.fail("collected")
    )


def test_frozen_import_shows_each_case_once_without_recommending_collection(staged):
    path, _ = staged
    text, payload = _preflight(path)
    assert "1 rating per answer on each side" in text
    assert "One rating cannot show variation" in text and "at least 2" in text
    assert f"{MATCH} · 1 of 1 case." in text
    assert "Both sides are still required" in text
    assert "before collection" not in text
    assert "Paris" not in text
    assert "1 independent unit." in text
    assert payload["network_calls"] == 0 and payload["planned_trials"] == 2

    (path.parent / "subject_run.json").unlink()
    partial, _ = _preflight(path, status=2)
    assert "1 rating per answer on each side" in partial and MATCH not in partial
    (path.parent / "plan.json").unlink()
    missing, _ = _preflight(path, status=2)
    assert (
        "None" not in missing and "per answer" not in missing and MATCH not in missing
    )


def test_unbound_request_never_gets_a_matching_input_advisory(staged):
    path, _ = staged
    plan_path = path.parent / "plan.json"
    plan = json.loads(plan_path.read_text())
    plan["answer_bindings"][0]["subject_request_sha256"] = "0" * 64
    plan_path.write_text(json.dumps(plan))
    policy_path = path.parent / "analysis_policy.json"
    policy = json.loads(policy_path.read_text())
    policy["plan_sha256"] = measurement_plan_digest(plan)
    policy_path.write_text(json.dumps(policy))
    text, _ = _preflight(path, status=2)
    assert "request binding does not match frozen inputs" in text and MATCH not in text


@pytest.mark.parametrize("same", [0, 1, 2])
def test_captured_preflight_counts_cases_without_recounting_repeats(
    tmp_path, offline, same
):
    path, _, recipe, (_, subject) = _request(tmp_path)
    recipe["plan"]["schedule"]["repetitions"] = 2
    for unit in recipe["plan"]["sampling"]["case_units"]:
        unit["unit_id"] = "shared"
    (tmp_path / "policy.json").write_text(json.dumps(recipe))
    for row in subject["records"][same:]:
        row["output"] += " "
    (tmp_path / "subject.json").write_text(json.dumps(subject))
    text, payload = _preflight(path, "--unsigned")
    assert "2 ratings per answer on each side" in text
    assert "Repeats do not add independent units" in text
    assert "more independent units" in text and "guaranteed" in text
    assert payload["planned_trials"] == 8 and payload["independent_units"] == 1
    assert payload["network_calls"] == 0 and not (tmp_path / "judge-work").exists()
    if same:
        assert f"{MATCH} · {same} of 2 cases." in text
        assert "Both sides are still required" in text and "before collection" in text
    else:
        assert MATCH not in text


def test_native_preflight_does_not_compare_placeholder_answers(tmp_path, offline):
    path, key, _ = _import(tmp_path)
    text, payload = _preflight(path, "--signing-key", str(key))
    assert payload["judge"]["planned_trials"] == 4
    assert "1 rating per answer on each side" in text
    assert MATCH not in text
    assert not (tmp_path / "judge-workspace").exists()
