"""Describe primary criterion marks without changing whole-answer decisions."""

import pytest

from examples.workflow_review.criteria import signer
from invarlock.workflows import (
    assessment_requests,
    attest,
    collect,
    diagnostics,
    ratings,
    render_report,
)
from invarlock.workflows.contracts import digest, encode, read
from invarlock.workflows.report import render, workflow_lines
from tests.workflows.test_criterion_integrity import ballots
from tests.workflows.test_criterion_review import masked, panel
from tests.workflows.test_session_boundaries import approve, run


@pytest.mark.parametrize(
    "codes,grade,zeros,differences,split",
    [
        ("pf fp pp", 0, 1, 1, 1),  # Same grade, different failed criteria.
        ("fp fa pp", 0, 1, 1, 0),  # Only the non-failing marks differ.
        ("fp pp aa", None, 0, 1, 0),  # Unresolved whole-answer conflict.
        ("fp pp pp", 1, 0, 1, 0),  # Adjudicator accepts the answer.
        ("fp pp fp", 0, 1, 1, 0),  # Adjudicated zero is not unanimous.
        ("pp pp ff", 1, 0, 0, 0),  # Unused adjudicator marks.
    ],
)
def test_explain_criterion_counts(tmp_path, codes, grade, zeros, differences, split):
    path, trust, key, people, journal, tasks = masked(tmp_path, mixed=True)
    states = {"p": "pass", "f": "fail", "a": "abstain"}
    for who, code in zip(people, codes.split(), strict=True):
        task = tasks[who]
        marks = {"grounding": states[code[0]], "scope": states[code[1]]}
        ratings.ballot(
            task,
            people[who][0],
            {
                k: marks if "criteria" in item else 1
                for k, item in task["items"].items()
            },
            tmp_path / f"ballot-{who[7:]}.json",
        )
    pack = tmp_path / "pack"
    signed = run(path, trust, key, journal, pack)
    html = tmp_path / "review.html"
    result = render_report(pack, trust, html=html, explain=True)
    explanation = result.pop("explanation")
    assert encode(result) == encode(signed)
    assert result["workflows"][0]["variants"][0]["subject"]["score"] == grade
    coverage = explanation["reviewer_coverage"]
    for side in ("baseline", "subject"):
        panel = coverage["synthesis"][side]
        assert panel["zero_after_mechanical_pass"] == zeros
        assert panel["zero_after_assessor_pass"] == 0
        assert panel["criterion_disagreements"] == differences
        assert panel["unanimous_zero_different_failures"] == split
        assert panel.keys() - coverage["writing"][side].keys() == {
            "zero_after_mechanical_pass",
            "zero_after_assessor_pass",
            "criterion_disagreements",
            "unanimous_zero_different_failures",
        }
    lines = workflow_lines(explanation, "synthesis")
    for text in (" ".join(lines), html.read_text()):
        assert f"Zero grades after mechanical checks passed {zeros}" in text
        assert f"Different primary criterion marks {differences}" in text
        assert f"Unanimous primary zeros with different failed criteria {split}" in text
    assert "criterion marks" not in " ".join(workflow_lines(explanation, "writing"))
    if split:
        bad = tmp_path / "wrong.json"
        bad.write_bytes(encode({**read(trust), "signer": digest("other")}))
        blocked = tmp_path / "blocked.html"
        with pytest.raises(ValueError):
            render_report(pack, bad, html=blocked, explain=True)
        assert not blocked.exists()


def test_missing_manual_and_mechanical_failures_do_not_imply_check_success():
    detail = {
        "mechanical": 1,
        "score_exact": "0",
        "rating_values_exact": ["0", "0"],
        "criterion_review": {},
    }
    rows = [
        dict(detail, assessment={"outcome": "manual"}),
        dict(detail, mechanical=0),
        dict(detail, mechanical=None, score_exact=None),
    ]
    workflow = {
        "rating": {"repetitions": 2},
        "variants": [{"subject": r} for r in rows],
    }
    assert (
        diagnostics._criterion_coverage(workflow, "subject")[
            "zero_after_mechanical_pass"
        ]
        == 0
    )


def test_assessor_pass_is_distinct_from_mechanical_checks(tmp_path):
    path, trust, key, people = panel(tmp_path)
    assessor = tmp_path / "assessor"
    plan = read(path)
    plan["workflows"][0]["scenarios"][0]["variants"][0]["grade"] = {
        "kind": "assessment",
        "method": digest("rubric"),
        "material": digest("reference"),
        "assessor": signer(assessor),
    }
    approve(path, trust, plan)
    journal = tmp_path / "journal"
    for role in ("baseline", "subject", "mask"):
        collect(path, trust, key, journal, role)
    for request in assessment_requests(path, trust, journal):
        outcome = "passed" if request["side"] == "subject" else "manual"
        attest(request, assessor, outcome, {}, tmp_path)
    tasks = {who: read(tmp_path / f"tasks-{who[7:]}.json") for who in people}
    ballots(tmp_path, people, tasks, mark="fail")
    pack, html = tmp_path / "evidence", tmp_path / "report.html"
    signed = run(path, trust, key, journal, pack)
    result = render_report(pack, trust, html=html, explain=True)
    explanation = result.pop("explanation")
    assert encode(result) == encode(signed)
    counts = explanation["reviewer_coverage"]["synthesis"]
    for side in ("subject", "baseline"):
        assert counts[side]["zero_after_mechanical_pass"] == 0
        assert counts[side]["zero_after_assessor_pass"] == int(side == "subject")
    for text in (" ".join(workflow_lines(explanation, "synthesis")), html.read_text()):
        assert "Zero grades after assessor reported a pass 1" in text
        assert "Zero grades after mechanical checks passed 1" not in text

    # Earlier unsigned explanations combined both types of pass in one count.
    for side in counts.values():
        side["zero_after_mechanical_pass"] += side.pop("zero_after_assessor_pass")
    legacy = {**result, "explanation": explanation}
    original = encode(legacy)
    for text in (
        " ".join(workflow_lines(explanation, "synthesis")),
        render(legacy, pack, html),
    ):
        assert (
            "Zero grades after a pass (mechanical and assessor counts combined) 1"
            in text
        )
        assert "Zero grades after mechanical checks passed" not in text
        assert "Zero grades after assessor reported a pass" not in text
    assert encode(legacy) == original
