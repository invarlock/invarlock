"""Keep observed failures separate from inferred causes in advisory reports."""

import json

import pytest

from examples.workflow_review.projects.fixture import example
from invarlock.workflows import software
from invarlock.workflows.contracts import digest
from invarlock.workflows.diagnostics import _issues, _ratings_summary, _software
from invarlock.workflows.grading import grade


def test_nested_list_order_and_wrong_members_are_distinct():
    rule = {
        "kind": "structured",
        "expected": {"routes": [{"stops": ["east", "west"]}, {"stops": ["north"]}]},
        "unordered": ["routes"],
    }
    for stops, issues in (
        (["east", "west"], []),
        (["west", "east"], ["list_members", "list_order"]),
        (["east", "south"], ["list_members"]),
    ):
        answer = json.dumps({"routes": [{"stops": ["north"]}, {"stops": stops}]})
        session = {"answer": answer, "invalid": False}
        detail = {"status": "answer", "mechanical": grade(rule, answer, session)}
        assert detail["mechanical"] == int(not issues)
        assert _issues(rule, detail, session, {}) == issues


def _project_result(rule, submission, fixture, outputs=None):
    answer = json.dumps(submission)
    observed = software.observe(rule, answer, "synthetic", fixture)
    if outputs is not None:
        observed["runs"][1]["outputs"] = list(map(digest, outputs))
    mark, status = software.replay(rule, answer, "synthetic", observed)
    issues = _issues(
        rule,
        {"mechanical": mark, "status": status},
        {"answer": answer, "invalid": False},
        {"observation": observed},
    )
    return mark, status, issues


def test_project_finding_format_and_probe_support_are_distinct():
    rule, finding, _, fixture = example("python", "defect", True)
    clear = {"finding": "clear", "explanation": "Every input adds two."}
    for submission, expected in (
        (finding, (1, "review_required", [])),
        ({"finding": "clear"}, (0, "invalid_submission", ["invalid_submission"])),
        (clear, (0, "missed_defect", ["reported_clear"])),
        (dict(finding, expected=3), (0, "missed_defect", ["unsupported_example"])),
    ):
        assert _project_result(rule, submission, fixture) == expected


def test_project_repair_explains_both_failures_despite_one_primary_status():
    rule, edit, _, fixture = example("python", "repair", True)
    # The starting outputs are [1, 3, 6]. Only the middle result needs repair.
    for outputs, expected in (
        ([1, 2, 6], (1, "review_required", [])),
        ([1, 3, 6], (0, "functional_failure", ["repair_incomplete"])),
        ([0, 2, 6], (0, "preservation_failure", ["repair_regression"])),
        (
            [0, 3, 6],
            (0, "preservation_failure", ["repair_incomplete", "repair_regression"]),
        ),
    ):
        assert _project_result(rule, edit, fixture, outputs) == expected
    no_edit = {"edits": {}, "explanation": "The increment is correct."}
    assert _project_result(rule, no_edit, fixture) == (
        0,
        "functional_failure",
        ["functional_failure"],
    )


@pytest.mark.parametrize(
    "kind,answer",
    [
        ("project", "[]"),
        ("project", '{"finding":"uncertain","fault":false}'),
        ("defect", '{"fault":0}'),
    ],
)
def test_contradictory_claim_cannot_refine_a_missed_defect(kind, answer):
    # Probe the advisory helper alone. Replay rejects such submissions earlier.
    assert _software({"kind": kind}, answer, "missed_defect", {}) == ["missed_defect"]


def test_unscheduled_or_unidentified_ratings_do_not_imply_agreement():
    assert _ratings_summary({}, []) == {}
    rating = {"repetitions": 2, "reviewers": [], "adjudicator": None}
    votes = [{"stop": "answer", "answer": '{"rating":0}'}, {"answer": None}]
    summary = _ratings_summary(rating, votes)
    assert summary["primary"] == ["numeric", "unknown"]
    assert summary["primary_disagreement"] is None
