"""Track overlapping interruption stages without changing grades."""

from invarlock.workflows import diagnostics, policy, software
from invarlock.workflows.contracts import SIDES, digest


def test_checker_interruption_survives_no_answer():
    rule = {
        "kind": "defect",
        "language": "python",
        "starting": "unused",
        "tests": [[0, 1]],
        "faulty": False,
    }
    variant = {"grade": rule, "tools": {"read": [], "write": []}}
    session = {
        "answer": None,
        "stop": "length",
        "invalid": False,
        "events": [],
        "attempts": 1,
        "shard": "page",
    }
    obs = {
        "starting": digest(rule["starting"]),
        "submission": digest(""),
        "resulting": digest(None),
        "runner": "synthetic",
        "tests": digest(rule["tests"]),
        "before": [{"status": "interrupted", "value": None}],
        "after": [],
    }
    check = {"observation": obs, "shard": "check"}
    records = {"subject": {"v": session}, "checks": {"v/subject": check}}
    assert software.replay(rule, "", "synthetic", obs) == (None, "infrastructure")
    score, detail = policy._observe(
        {"rating": None}, variant, "v", "subject", records, "synthetic"
    )
    assert detail["status"] == "length" and score == 0
    assert diagnostics._issues(rule, detail, session, check) == [
        "length",
        "checker_infrastructure",
    ]


def test_variant_coverage_is_not_a_sum_of_stages_or_trials():
    rows = [
        {"stop": "timeout", "status": "timeout", "trial_infrastructure_failures": 0},
        {
            "stop": "answer",
            "status": "invalid_call",
            "trial_infrastructure_failures": 2,
        },
        {"stop": "answer", "status": "answer", "trial_infrastructure_failures": 0},
    ]
    profile = {
        "variants": [
            {"id": str(i), **dict.fromkeys(SIDES, row)} for i, row in enumerate(rows)
        ],
        "counts": dict.fromkeys(
            SIDES,
            {
                "infrastructure_failures": 1,
                "trial_infrastructure_failures": 2,
                "trials": 6,
                "trial_attempts": 4,
            },
        ),
    }
    checkers = {f"{i}/{side}": True for i in range(2) for side in SIDES}
    result = diagnostics._infrastructure_coverage(profile, checkers)
    for side in SIDES:
        assert result[side] == {
            "variants": 3,
            "primary_variants": 1,
            "deployment_variants": 1,
            "checker_jobs": 2,
            "checker_variants": 2,
            "checker_not_primary": 2,
            "rating_slots": 6,
            "rating_attempts": 4,
            "rating_trial_failures": 2,
            "rating_variants": 1,
            "multiple_stages": 2,
            "affected_variants": 2,
            "additional_variants": 1,
        }
