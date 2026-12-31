"""A denied call and a later answer can fail independent checks."""

import json

import pytest

from examples.workflow_review.projects.fixture import example
from invarlock.workflows import software
from invarlock.workflows.contracts import digest
from invarlock.workflows.diagnostics import _issues
from invarlock.workflows.policy import _observe
from invarlock.workflows.sessions import Session, opening


def _denied(rule, text, finish="stop", *, observation=None):
    variant = {
        "prompt": "Read the notice and return the requested answer.",
        "tools": {"read": ["notice"], "write": []},
        "initial": {"notice": "Ready"},
        "grade": rule,
    }
    model = {"provider": "synthetic", "context": 1024, "output": 32}
    limits = {"turns": 3, "calls": 2, "seconds": 5, "generated": 96, "bytes": 1024}
    session = Session("case", variant, opening("", variant), limits, model)
    for content, end in [
        ('{"call":"get","key":"unlisted"}', "stop"),
        (text, finish),
    ]:
        session.apply(
            {
                **session.scripted_input(preflight=False),
                "text": content,
                "output_tokens": len(content.split()),
                "elapsed_ms": 1,
                "finish": end,
            }
        )
    row = dict(session.record(), shard="sessions", attempts=1)
    assert row["invalid"] and row["state"] == variant["initial"]
    check = (
        {} if observation is None else {"observation": observation, "shard": "checks"}
    )
    score, detail = _observe(
        {"rating": None},
        variant,
        "case",
        "subject",
        {"subject": {"case": row}, "checks": {"case/subject": check}},
        "synthetic",
    )
    return score, detail, _issues(rule, detail, row, check)


_NUMERIC = {
    "kind": "numeric",
    "arithmetic": "decimal-v1",
    "operation": "sum",
    "values": ["1", "2"],
    "unit": "kg",
    "places": 2,
    "tolerance": "0",
}
_STRUCTURED = {"kind": "structured", "expected": {"id": 4}, "unordered": []}
_TEXT = {
    "kind": "text",
    "min_words": 1,
    "max_words": 12,
    "required": ["[A]"],
    "forbidden": [],
    "sources": ["A"],
}


@pytest.mark.parametrize(
    "rule,answer,extra",
    [
        (_NUMERIC, '{"value":3,"unit":"kg"}', []),
        (_NUMERIC, '{"value":3.00000000000000001,"unit":"kg"}', ["outside_tolerance"]),
        (_NUMERIC, '{"value":3000,"unit":"g"}', ["unit_mismatch"]),
        (_STRUCTURED, '{"id":4}', []),
        (_STRUCTURED, "{}", ["missing_field"]),
        (_TEXT, "Claim [A]", []),
        (
            _TEXT,
            "Claim [B]",
            ["missing_required", "required_citation_missing", "citation_membership"],
        ),
    ],
)
def test_denial_keeps_independent_final_answer_issues(rule, answer, extra):
    score, detail, issues = _denied(rule, answer)
    assert score == detail["mechanical"] == 0
    assert detail["status"] == "invalid_call" and detail["stop"] == "answer"
    assert issues == ["invalid_call", *extra]


@pytest.mark.parametrize("finish,score", [("length", 0), ("infrastructure", None)])
def test_denial_does_not_turn_an_interruption_into_an_answer(finish, score):
    observed, detail, issues = _denied(
        _NUMERIC, "partial" if finish == "length" else "", finish
    )
    assert observed == detail["mechanical"] == score
    assert detail["status"] == detail["stop"] == finish
    assert issues == [finish, "invalid_call"]


@pytest.mark.parametrize(
    "faulty,claim,interruption,extra",
    [
        (False, "fault", None, ["false_alarm"]),
        (False, "fault", "interrupted", ["infrastructure"]),
        (False, "fault", "infrastructure", ["infrastructure"]),
        (True, "clear", None, ["reported_clear"]),
        (True, "wrong_example", None, ["unsupported_example"]),
        (True, "fault", None, []),
        (False, "clear", None, []),
    ],
)
def test_denial_keeps_observed_project_finding(faulty, claim, interruption, extra):
    rule, _, _, fixture = example("python", "defect", faulty)
    _, finding, _, _ = example("python", "defect", claim != "clear")
    if claim == "wrong_example":
        finding["expected"] = 3
    text = json.dumps(finding)
    observation = software.observe(rule, text, "synthetic", fixture)
    if interruption:
        observation["runs"][0].update(status=interruption, outputs=[])
    score, detail, issues = _denied(rule, text, observation=observation)
    assert score == detail["mechanical"] == 0
    assert detail["status"] == "invalid_call"
    assert issues == ["invalid_call", *extra]


def test_denial_keeps_function_false_alarm_only_when_observed():
    rule = {
        "kind": "defect",
        "language": "python",
        "starting": "unused",
        "faulty": False,
        "tests": [[0, 1]],
    }
    text = '{"fault":true,"reason":"Zero is off by one.","example":0}'
    fixture = {digest(["python", "unused"]): {"0": 1}}
    observation = software.observe(rule, text, "synthetic", fixture)
    assert _denied(rule, text, observation=observation)[2] == [
        "invalid_call",
        "false_alarm",
    ]
    observation["before"][0].update(status="interrupted", value=None)
    observation["after"][0].update(status="interrupted", value=None)
    score, detail, issues = _denied(rule, text, observation=observation)
    assert score is None and detail["status"] == "infrastructure"
    assert issues == ["invalid_call", "infrastructure"]


def test_denial_does_not_interpret_opaque_assessment():
    rule = {
        "kind": "assessment",
        "material": digest("material"),
        "method": digest("method"),
        "assessor": digest("assessor"),
    }
    observation = {"body": {"outcome": "failed", "details": {"status": "false_alarm"}}}
    _, _, issues = _denied(rule, '{"finding":"fault"}', observation=observation)
    assert issues == ["invalid_call"]


def test_denial_requires_consistent_protected_probe_observations():
    from invarlock.workflows import protected

    project, finding, _, _ = example("python", "defect", True)
    text = json.dumps(dict(finding, expected=3))
    suite = {k: v for k, v in project.items() if k not in ("kind", "tests", "asset")}
    suite.update(
        count=3,
        inputs=digest([-1, 0, 4]),
        expected=digest([1, 2, 6]),
        environment=digest("env"),
        driver=digest("driver"),
    )
    rule = {
        "kind": "assessment",
        "material": digest("material"),
        "method": digest("method"),
        "assessor": digest("assessor"),
        "suite": suite,
    }
    runs = [
        dict(job, status="observed", outputs=digest(output))
        for job, output in zip(
            protected.requests(suite, text), [[1, 3, 6], [2], [2], [3]], strict=True
        )
    ]
    observation = {"body": {"outcome": "checked", "details": {"runs": runs}}}
    assert _denied(rule, text, observation=observation)[2] == [
        "invalid_call",
        "unsupported_example",
    ]
    runs[1]["outputs"] = digest([4])
    assert _denied(rule, text, observation=observation)[2] == ["invalid_call"]
