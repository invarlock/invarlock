"""Automatic review retains missing primaries and detector referrals."""

from fractions import Fraction

import pytest

from invarlock.workflows import policy, ratings
from invarlock.workflows.diagnostics import _ratings_summary

RATING = {"repetitions": 2, "reviewers": ["a", "b"], "adjudicator": "c"}


def test_missing_criterion_reply_does_not_shift_later_votes():
    rows = _votes("malformed", 1, 1)
    rows[1]["marks"] = ["pass"]
    rows[2]["marks"] = ["pass"]
    detail = ratings.criterion_review([{"id": "evidence"}], rows, RATING)
    assert detail["evidence"] == {
        "primary": [None, "pass"],
        "disagreement": False,
        "adjudicator": "pass",
    }


def _votes(*values):
    return [
        {
            "attempts": 1,
            "shard": f"judge-{i}",
            "machine_status": value if isinstance(value, str) else "graded",
            **ratings.observation(None if isinstance(value, str) else value),
        }
        for i, value in enumerate(values)
    ]


@pytest.mark.parametrize(
    "values,score,disputed,adjudication",
    [
        ((1, "infrastructure", 1), None, False, "unused"),
        (("malformed", "abstained", 1), None, False, "unused"),
        ((1, 0, "abstained"), None, True, "consulted"),
        ((1, 0, 1), Fraction(1), True, "consulted"),
        ((0, 0, 1), Fraction(0), False, "unused"),
    ],
)
def test_machine_disputes_require_complete_primary_votes(
    values, score, disputed, adjudication
):
    rows = _votes(*values)
    assert ratings.resolve(rows, RATING) == (score, disputed)
    result = _ratings_summary(RATING, rows)
    assert result["source"] == "machine_ballots"
    assert result["adjudication"] == adjudication
    assert result["primary"] == [
        v if isinstance(v, str) else "numeric" for v in values[:2]
    ]


@pytest.mark.parametrize("outcome", ["manual", "infrastructure", "execute"])
def test_automatic_marks_never_supply_a_missing_check(outcome):
    rule = {
        "kind": "assessment",
        "assessor": "external",
        "method": "m",
        "material": "p",
    }
    records = {
        "subject": {
            "case": {
                "answer": "text",
                "events": [],
                "invalid": False,
                "stop": "answer",
                "shard": "subject",
                "attempts": 1,
            }
        },
        "checks": {
            "case/subject": {
                "shard": "checks",
                "observation": {"body": {"outcome": outcome}},
            }
        },
        "judge": {
            f"case/subject/{i}": row
            for i, row in enumerate(_votes(1, 1, "infrastructure"))
        },
    }
    value, detail = policy._observe(
        {"rating": RATING, "direction": "higher"},
        {"grade": rule, "tools": {}},
        "case",
        "subject",
        records,
        "fixture",
        exact=True,
        machine=True,
    )
    assert detail["mechanical"] is value is None
    assert detail["status"] == outcome
    assert detail["trial_infrastructure_failures"] == 1
    assert detail["graded_trials"] == 2
    assert detail["machine_statuses"] == ["graded", "graded", "infrastructure"]
    assert set(detail["judge_usage"].values()) == {None}
