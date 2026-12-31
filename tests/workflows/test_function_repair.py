"""A function answer is not a second execution when the source is unchanged."""

import json

from examples.workflow_review.generate import fixture
from invarlock.workflows import software
from invarlock.workflows.contracts import digest


def _review(faulty, source, *, answer=True, partial=()):
    from invarlock.workflows import software_diagnostics

    checks = {}
    case, _ = fixture("repair", 0, int(faulty), checks)
    rule = case["grade"]
    choices = {
        "identical": rule["starting"],
        "edit": "corrected",
        "regression": "regressive",
        "unchanged": None,
    }
    checks[digest(["python", "corrected"])] = {"0": 1, "4": 5, "-1": 0}
    checks[digest(["python", "regressive"])] = {"0": 1, "4": 5, "-1": 1}
    text = (
        json.dumps({"source": choices[source], "reason": "Claim without support."})
        if source in choices
        else "{}"
    )
    if not answer:
        text = None
    obs = software.observe(rule, text or "", "synthetic", checks)
    for stage, index, status in partial:
        obs[stage][index] = {"status": status, "value": None}
    software.replay(rule, text or "", "synthetic", obs)
    return software_diagnostics.function_repair(rule, text, {"observation": obs})


def test_reused_function_rows_are_not_new_check_pairs():
    for tag, claim in (("unchanged", "no_change"), ("identical", "identical_edit")):
        for faulty in (True, False):
            row = _review(faulty, tag)
            assert row["submission"] == claim
            assert row["before"]["failed_checks"] == int(faulty)
            assert row["reason_content_scored_by_checker"] is False
            assert row["after"]["status"] == "reused_before"
            assert row["after"]["observed"] == row["paired_checks"] == 0
            assert row["transitions"] is None
    for answer, claim in ((False, "missing"), (True, "invalid")):
        row = _review(True, "malformed", answer=answer)
        assert row["submission"] == claim
        assert row["after"]["status"] == "not_scheduled"
        assert row["transitions"] is None


def test_behavior_checks_do_not_validate_reasons_for_edits():
    from invarlock.workflows.report import _repair_lines

    for tag in ("edit", "regression", "identical", "unchanged"):
        repair = _review(True, tag)
        assert "Behavior checks do not score the explanation" in _repair_lines(repair)


def test_function_repairs_compare_only_matched_observations():
    good = _review(True, "edit")
    assert good["transitions"] == {
        "fixed": 1,
        "preserved": 2,
        "regressed": 0,
        "still_failing": 0,
    }
    bad = _review(True, "regression")
    assert bad["submission"] == "edit" and bad["paired_checks"] == 3
    assert bad["transitions"] == {
        "fixed": 1,
        "preserved": 1,
        "regressed": 1,
        "still_failing": 0,
    }
    part = _review(
        True,
        "regression",
        partial=(("before", 0, "interrupted"), ("after", 1, "invalid")),
    )
    assert part["paired_checks"] == 1 and part["suite_size"] == 3
    assert part["before"]["interrupted"] == part["after"]["invalid"] == 1
    assert part["before"]["matches"] is None and part["after"]["matches"] is None
    assert part["transitions"] == {
        "fixed": 0,
        "preserved": 0,
        "regressed": 1,
        "still_failing": 0,
    }
    none = _review(
        True, "edit", partial=tuple(("after", i, "interrupted") for i in range(3))
    )
    assert none["after"]["failed_checks"] is None and none["transitions"] is None
