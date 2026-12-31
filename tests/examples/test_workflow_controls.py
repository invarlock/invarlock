"""Compare signed synthetic schedule controls without contacting a model."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from examples.workflow_review import qualify
from examples.workflow_review.generate import generate
from invarlock.workflows import collect, publish
from invarlock.workflows.providers import Scripted


@pytest.mark.parametrize(
    "invalid",
    [
        '{"k":1,"k":1}',
        '{"a":{"a":2,"\\u0061":3}}',
        "NaN",
        "-Infinity",
        "1e999",
        "free text",
    ],
)
def test_ambiguous_json_has_no_equivalence(invalid):
    assert qualify._json_identity(invalid) is None


def test_json_preserves_types_precision_and_list_order():
    identity = qualify._json_identity
    assert identity('{"k":1, "s":["\\u0061"]}') == identity('{"s":["a"],"k":1}')
    values = [
        "1",
        "1.0",
        "true",
        '"1"',
        "1.00000000000000001",
        "[1,2]",
        "[2,1]",
        '{"number":"1"}',
        "null",
    ]
    assert len({identity(v) for v in values} - {None}) == len(values)


def test_changed_rendering_and_ungraded_trial_do_not_count_as_matched_changes():
    def summary(rendered, reply, rating):
        trial = {"input": rendered, "reply": reply, "rating": rating}
        case = {"answer": "same", "mechanical": 1, "score": rating, "trials": [trial]}
        return {"observations": {"v": ("same", "answer")}, "cases": {"v": case}}

    first = summary("one", "valid", 1)
    second = summary("two", "abstained", None)
    counts = qualify._case_counts(first, second, "v")
    assert counts["changed_rendering_judge_inputs"] == 1
    assert counts["changed_rendering_rating_missing"] == 1
    assert (
        counts["changed_rendering_rating_changes"]
        == counts["matched_judge_inputs"]
        == 0
    )
    assert counts["changed_rendering_judge_reply_changes"] == 1


def _control(root, width):
    plan, trust, key = generate(
        root, selection=["analysis", "actions", "writing"], batch_size=width
    )
    for role in ("baseline", "subject", "checks", "judge"):
        collect(plan, trust, key, root / "journal", role)
    publish(plan, trust, key, root / "journal", root / "evidence")
    return root / "evidence", trust


def _run(*args):
    return subprocess.run(
        [sys.executable, Path(qualify.__file__), *args], text=True, capture_output=True
    )


@pytest.mark.parametrize("drift", [False, True])
def test_token_controls_distinguish_matching_text_from_matching_tokens(
    tmp_path, monkeypatch, drift
):
    from tests.workflows.test_qualification_journey import _panel

    _, runs = _panel(tmp_path, monkeypatch, change_tokens=drift)
    run = _run(
        runs["serial"],
        tmp_path / "serial/trust.json",
        runs["batch"],
        tmp_path / "batch/trust.json",
    )
    assert run.returncode == int(drift), run.stderr
    result = json.loads(run.stdout)
    assert result["comparable"]
    key = "actions/t0-case0/v0/subject"
    assert result["changed"] == ([key] if drift else [])
    traces = result["diagnostics"]["token_controls"]
    assert set(traces) == {"subject"}
    assert traces["subject"]["changed_tokens"] == int(drift)
    assert traces["subject"]["changed_text"] == 0
    assert traces["subject"]["requested_caps"] == [1, 2]
    assert traces["subject"]["observed_peaks"] == [1, 2]
    assert traces["subject"]["changed_cohorts"] > 0
    assert traces["subject"]["missing_stop_ids"] == 0
    if drift:
        assert result["diagnostics"]["differences"][key]["token_trace_changed"]


def test_both_missing_terminal_ids_are_incomplete(tmp_path, monkeypatch):
    from tests.workflows.test_continuous import Steps
    from tests.workflows.test_qualification_journey import _panel

    original = Steps.step

    def no_terminal_id(engine):
        rows = original(engine)
        for row in rows:
            row.outputs[0].token_ids[-1] = 258
        return rows

    monkeypatch.setattr(Steps, "step", no_terminal_id)
    _, runs = _panel(tmp_path, monkeypatch)
    run = _run(
        runs["serial"],
        tmp_path / "serial/trust.json",
        runs["batch"],
        tmp_path / "batch/trust.json",
    )
    assert run.returncode == 1, run.stderr
    result = json.loads(run.stdout)
    assert not result["comparable"] and not result["changed"]
    assert len(result["incomplete_token_controls"]) == 6
    assert result["diagnostics"]["token_controls"]["subject"]["missing_stop_ids"] > 0


def test_rendered_input_drift_prevents_direct_token_comparison(tmp_path, monkeypatch):
    from tests.workflows import test_qualification_journey as journey

    install = journey.install
    renders = 0

    def changed_tokenizer(mp, step, *, render):
        nonlocal renders
        renders += 1
        if renders == 1:
            return install(mp, step, render=render)
        return install(mp, step, render=lambda messages: [0, *render(messages)])

    monkeypatch.setattr(journey, "install", changed_tokenizer)
    _, runs = journey._panel(tmp_path, monkeypatch)
    result = qualify.compare(
        runs["serial"],
        tmp_path / "serial/trust.json",
        runs["batch"],
        tmp_path / "batch/trust.json",
    )
    assert not result["comparable"]
    assert len(result["incomplete_token_controls"]) == len(result["changed"]) == 6
    counts = result["diagnostics"]["token_controls"]["subject"]
    assert counts["changed_inputs"] > 0 and counts["changed_tokens"] == 0


def test_verified_case_and_trial_diagnostics(tmp_path, monkeypatch):
    reference = _control(tmp_path / "a", 1)
    original = Scripted.call

    def vary(self, sessions, op):
        rows = original(self, sessions, op)
        if op == "generate":
            for s, row in zip(sessions, rows, strict=True):
                role = s.model["model"]
                name = s.identifier
                if role == "baseline" and name.startswith("analysis/"):
                    row["text"] = " " + row["text"] if name.endswith("v0") else "{}"
                if role == "subject" and name.startswith("actions/") and not s.events:
                    row["text"] = " " + row["text"]
                if role == "baseline" and name.startswith("writing/"):
                    row["text"] += " Welcome!"
                if role == "judge" and name.endswith("/0"):
                    row["text"] = '{"rating":0}'
                row["output_tokens"] = len(row["text"].split())
        return rows

    monkeypatch.setattr(Scripted, "call", vary)
    other = _control(tmp_path / "b", 4)
    run = _run(*reference, *other)
    assert run.returncode == 1
    result = json.loads(run.stdout)
    assert result["comparable"] and result["sessions"] == 12
    assert len(result["changed"]) == 6
    assert "Visitors" not in run.stdout
    diagnostics = result["diagnostics"]
    assert "one" in diagnostics["scope"].lower()
    groups = diagnostics["by_role"]
    analysis = groups["baseline"]["analysis"]
    assert analysis["sessions"] == analysis["answer_changed"] == 2
    assert analysis["json_equivalent"] == analysis["mechanical_changed"] == 1
    assert analysis["score_changed"] == 1
    assert groups["subject"]["actions"]["trace_changed"] == 2
    assert groups["subject"]["actions"]["trace_changed_same_answer"] == 2
    assert groups["subject"]["actions"]["answer_changed"] == 0
    for role, category in (("baseline", "changed_answer"), ("subject", "matched")):
        writing = groups[role]["writing"]
        assert writing[category + "_judge_inputs"] == 4
        assert writing[category + "_rating_changes"] == 2
        assert writing["score_changed"] == 2 and writing["mechanical_changed"] == 0
    cases = diagnostics["differences"]
    assert cases["analysis/t0-case0/v0/baseline"]["json_equivalent"]
    assert cases["writing/t0-case0/v0/subject"]["matched_rating_changes"] == 1
    (other[0] / "workflow.json").write_text("{}")
    with pytest.raises(ValueError):
        qualify.compare(*reference, *other)


def test_judge_only_changes_and_missing_inputs(tmp_path, monkeypatch):
    first = _control(tmp_path / "first", 1)
    original = Scripted.call

    def vary(self, sessions, op):
        rows = original(self, sessions, op)
        if op == "generate":
            for s, row in zip(sessions, rows, strict=True):
                if s.model["model"] == "judge":
                    row.update(text='{"rating":0.5}')
                if s.model["batch_size"] == 8 and s.identifier.startswith("writing/"):
                    row.update(text="", output_tokens=0, finish="infrastructure")
        return rows

    monkeypatch.setattr(Scripted, "call", vary)
    second = _control(tmp_path / "second", 4)
    run = _run(*first, *second)
    assert run.returncode == 0
    result = json.loads(run.stdout)
    assert not result["changed"]
    writing = result["diagnostics"]["by_role"]["subject"]["writing"]
    assert writing["matched_rating_changes"] == 4
    third = _control(tmp_path / "missing", 8)
    result = qualify.compare(*first, *third)
    assert not result["comparable"] and result["incomplete"] == 4
    writing = result["diagnostics"]["by_role"]["subject"]["writing"]
    assert writing["missing_judge_inputs"] == 4
    assert writing["matched_judge_inputs"] == writing["score_changed"] == 0
    assert writing["score_missing"] == writing["answer_missing"] == 2


def test_reused_worker_is_not_a_fresh_control(tmp_path, monkeypatch):
    from tests.workflows import test_qualification_journey as journey

    simulate = journey._simulate

    def clone_nonce(mp, root, change_tokens):
        machines = simulate(mp, root, change_tokens)
        init = journey.DockerWorker.__init__

        def start(self, model, root, preflight, timeout):
            init(self, model, root, preflight, timeout)
            if not preflight:
                self.runtime.stepper.nonce = "f" * 32

        mp.setattr(journey.DockerWorker, "__init__", start)
        return machines

    monkeypatch.setattr(journey, "_simulate", clone_nonce)
    _, runs = journey._panel(tmp_path, monkeypatch)
    run = _run(
        runs["serial"],
        tmp_path / "serial/trust.json",
        runs["batch"],
        tmp_path / "batch/trust.json",
    )
    assert run.returncode == 1, run.stderr
    result = json.loads(run.stdout)
    assert not result["comparable"] and not result["changed"]
    assert result["diagnostics"]["reused_worker"]


def test_rendered_input_drift_without_token_commitments(tmp_path, monkeypatch):
    from tests.workflows.test_continuous import install, setup_plan

    def arm(root, token):
        path, trust, key = setup_plan(root, "analysis", count=1)
        with monkeypatch.context() as mp:
            install(mp, render=lambda messages: [token] * 10)
            for role in ("baseline", "subject"):
                collect(path, trust, key, root / "journal", role)
            publish(path, trust, key, root / "journal", root / "evidence")
        return root / "evidence", trust

    run = _run(*arm(tmp_path / "a", 1), *arm(tmp_path / "b", 2))
    assert run.returncode == 1, run.stderr
    result = json.loads(run.stdout)
    assert not result["comparable"] and not result["changed"]
    assert len(result["diagnostics"]["changed_renderings"]) == 2
    assert not result["diagnostics"]["token_controls"]
    assert result["diagnostics"]["reused_worker"] is None
