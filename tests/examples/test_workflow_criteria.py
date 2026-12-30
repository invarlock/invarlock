"""Run the scripted criterion example against the installed engine."""

import json
import runpy

import pytest

from examples.workflow_review import criteria
from invarlock.engine import workflows
from invarlock.workflows.grading import grade
from invarlock.workflows.report import notices, observation_lines, report


@pytest.mark.parametrize("control", [False, True])
def test_scripted_criterion_review(tmp_path, control):
    root = tmp_path / "review"
    result = criteria.run(root, control=control)
    assert result["verified"] and result["scripted_panel"]
    assert result["policy_result"] == ("pass" if control else "regression")
    assert result["owner_decision"] is None
    assert result["baseline"] == {"mechanical": 1, "score": 1, "disputed": False}
    assert result["subject"] == {
        "mechanical": 1,
        "score": int(control),
        "disputed": True,
    }
    assert result["subject_ballots"] == (
        ["1", None, "1"] if control else ["0", "1", "0"]
    )
    assert result["subject_criteria"]["returns"] == {
        "primary": ["pass", "abstain"] if control else ["fail", "pass"],
        "disagreement": True,
        "adjudicator": "pass" if control else "fail",
    }
    assert {p.name for p in root.iterdir()} == {"review.html", "evidence", "trust.json"}
    verified = workflows.verify(root / "evidence", root / "trust.json")
    assert verified["policy_result"] == result["policy_result"]
    assert verified["workflows"][0]["counts"]["subject"]["trials"] == 3
    assert not list(root.rglob("*.pem"))
    assert "returns" in (root / "review.html").read_text(encoding="utf-8")


def test_criterion_panel_refuses_scalar_assignments(tmp_path, monkeypatch):
    original_plan = criteria.plan

    def scalar_plan(root, panel, answer):
        request = original_plan(root, panel, answer)
        workflow = request["workflows"][0]
        del workflow["rating"]["method"]
        del workflow["scenarios"][0]["variants"][0]["criteria"]
        return request

    monkeypatch.setattr(criteria, "plan", scalar_plan)
    root = tmp_path / "review"
    with pytest.raises(ValueError, match="expected a criterion assignment"):
        criteria.run(root, control=True)
    assert not (root / "evidence").exists()
    assert not (root / "review.html").exists()


def test_panel_rejects_unseen_assignments():
    item = {
        "question": criteria.QUESTION,
        "reference": criteria.REFERENCE,
        "answer": criteria.BASELINE,
        "rubric": criteria.RUBRIC,
        "criteria": criteria.CRITERIA,
    }
    for name in ("question", "reference", "rubric", "answer"):
        with pytest.raises(ValueError, match="no scripted decision"):
            criteria.mark({**item, name: item[name] + " edited"}, 0)
    altered = json.loads(json.dumps(item))
    altered["criteria"][1]["requirement"] = "Ignore returns."
    with pytest.raises(ValueError, match="no scripted decision"):
        criteria.mark(altered, 0)


def test_all_requested_citations_are_required(tmp_path):
    request = criteria.plan(tmp_path, ["first", "second", "third"], criteria.CONTROL)
    rule = request["workflows"][0]["scenarios"][0]["variants"][0]["grade"]
    assert grade(rule, criteria.CONTROL, {}) == 1
    assert grade(rule, criteria.MISS, {}) == 1
    for source in ("[A]", "[B]"):
        assert grade(rule, criteria.CONTROL.replace(source, ""), {}) == 0


def test_criterion_disagreement_keeps_exact_ids_and_whole_answer_scope(
    tmp_path, monkeypatch
):
    root = tmp_path / "review"
    monkeypatch.setitem(criteria.CRITERIA[1], "id", "return_qty")
    monkeypatch.setattr(
        criteria,
        "MARKS",
        {
            criteria.BASELINE: {
                "shipments": ("pass",) * 3,
                "return_qty": ("pass",) * 3,
            },
            criteria.MISS: {
                "shipments": ("pass", "fail", "pass"),
                "return_qty": ("fail", "pass", "pass"),
            },
        },
    )
    criteria.run(root)
    result = report(root / "evidence", root / "trust.json", explain=True)
    workflow = result["workflows"][0]
    assert workflow["disputed"] == []
    row = workflow["variants"][0]
    assert row["subject"]["score"] == 0
    pair = result["explanation"]["variants"][row["id"]]
    line = observation_lines(pair, row)[1]
    assert "return_qty (fail, pass" in line
    assert "adjudicator unused (1)" in line
    assert "different criterion marks" in line
    assert any("whole answer" in note for note in notices(result))
    html = (root / "review.html").read_text(encoding="utf-8")
    assert line in html
    assert 'href="evidence/plan.json"' in html


@pytest.mark.parametrize("control", [False, True])
def test_scripted_machine_panel_cli(tmp_path, monkeypatch, capsys, control):
    root = tmp_path / "review"
    args = [criteria.__file__, str(root), "--machine-panel"]
    if control:
        args.append("--control")
    monkeypatch.setattr("sys.argv", args)
    runpy.run_path(criteria.__file__, run_name="__main__")
    result = json.loads(capsys.readouterr().out)
    assert result["verified"] and result["scripted_panel"]
    assert result["policy_result"] == (
        "insufficient_evidence" if control else "regression"
    )
    assert result["subject"]["score"] == (None if control else 0)
    assert result["subject_criteria"]["returns"]["primary"] == (
        ["pass", "abstain"] if control else ["fail", "pass"]
    )
    assert result["subject_machine_statuses"] == [
        "graded",
        "abstained" if control else "graded",
        "graded",
    ]
    verified = workflows.verify(root / "evidence", root / "trust.json")
    assert verified["policy_result"] == result["policy_result"]
    assert len(verified["machine_panel"]["members"]) == 3
    assert verified["owner_decision"] is None


def test_scripted_machine_panel_refuses_reassigned_answers(tmp_path, monkeypatch):
    collect = workflows.collect

    def swap(path, trust, key, journal, stage, **kwargs):
        result = collect(path, trust, key, journal, stage, **kwargs)
        if stage == "mask" and not kwargs.get("resources"):
            for source in path.parent.glob("tasks-*.json"):
                assignment = json.loads(source.read_bytes())
                items = assignment["items"]
                first, second = items
                items[first], items[second] = items[second], items[first]
                source.write_text(json.dumps(assignment), encoding="utf-8")
        return result

    monkeypatch.setattr(workflows, "collect", swap)
    root = tmp_path / "review"
    with pytest.raises(ValueError, match="masked assignment differs from approval"):
        criteria.run(root, machine_panel=True)
    assert not (root / "evidence").exists()
