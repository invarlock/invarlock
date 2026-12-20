"""Consistency describes repeated scores on fixed answers, independently of policy."""

import json

from invarlock.report_insights import judge_review


def _review(ratings, count, *, indexed=True, reverse=False):
    assignments = [{"case_id": key, "unit_id": "shared"} for key in ratings]
    trials = [
        {
            "case_id": key,
            "side": side,
            "status": "complete" if score is not None else "incomplete",
            "parse": {"value": None if score is None else str(score)},
            **({"repetition": i} if indexed else {}),
        }
        for key, sides in ratings.items()
        for side, scores in zip(("baseline", "subject"), sides, strict=True)
        for i, score in enumerate(scores, 1)
    ]
    if reverse:
        trials.reverse()
    return judge_review(
        {"sampling": {"case_units": assignments}},
        {"direction": "higher"},
        {"decision": "pass", "counts": {"repetitions": count}},
        trials,
        dict.fromkeys(ratings, {}),
    )[0]


def test_unordered_pairs_first_disagreement_and_case_details():
    ratings = {
        "late": ([1, 1, 0.5], [0, 0, 0]),
        "both": ([0, 0.5, 1], [1, 0, 0.5]),
        "fixed": ([1, 1, 1], [0, 0, 0]),
        "partial": ([0, 1, 1], [None, 0, 1]),
    }
    review = _review(ratings, 3)
    assert review == _review(ratings, 3, reverse=True)
    data = review.judge_consistency.as_dict()
    assert data["complete_cases"] == 3 and data["excluded_cases"] == 1
    assert data["varied_cases"] == 2 and review.variable == ("both", "late")
    assert data["baseline"] == {
        "variable_cases": 2,
        "unequal_pairs": 5,
        "total_pairs": 9,
    }
    assert data["candidate"] == {
        "variable_cases": 1,
        "unequal_pairs": 3,
        "total_pairs": 9,
    }
    assert data["first_disagreements"] == [1, 1]
    assert json.loads(json.dumps(data)) == data
    text = " ".join(review.notes)
    assert "5 of 9 (55.6%)" in text and "3 of 9 (33.3%)" in text
    assert "1 incomplete case excluded" in text
    details = {case.key: case.detail for case in review.population}
    assert "Baseline scores 1, 1, 0.5" in details["late"]
    assert "Candidate scores 0, 0, 0" in details["late"]
    assert "scores" not in details["partial"] and "scores" not in details["fixed"]
    assert "Baseline scores 0, 0.5, 1" in details["both"]
    assert "complete independent units" not in text
    assert "3 complete cases" in text
    assert any("4 cases share 1 declared unit" in s for s in review.notes)


def test_one_rating_and_no_complete_schedule_are_unknown():
    for review in (
        _review({"case": ([0], [1])}, 1),
        _review({"case": ([0, 1], [1])}, 2),
    ):
        data = review.judge_consistency.as_dict()
        assert data["varied_cases"] is data["baseline"] is data["candidate"] is None
        assert data["first_disagreements"] is None
        assert not review.variable
        assert "consistency is unknown" in " ".join(review.notes)
        assert "0%" not in " ".join(review.notes)


def test_two_scores_stable_and_unindexed_schedules():
    fixed = _review({"x": ([1, 1], [0, 0])}, 2)
    data = fixed.judge_consistency.as_dict()
    assert data["varied_cases"] == 0 and data["first_disagreements"] == [0]
    assert data["candidate"]["total_pairs"] == 1
    assert "0 of 1" in " ".join(fixed.notes)
    ratings = {"x": ([1, 0], [0, 0])}
    unindexed = _review(ratings, 2, indexed=False)
    assert unindexed.judge_consistency.as_dict()["first_disagreements"] is None
    assert unindexed.variable == ("x",)
    assert "1 of 1" in " ".join(unindexed.notes)
    assert "Baseline scores" not in unindexed.population[0].detail


def test_signed_single_rating_shows_the_limit_even_with_identical_inputs(tmp_path):
    from typer.testing import CliRunner

    from invarlock.cli.app import app
    from invarlock.evidence_reporting import render_evidence
    from tests.judge_measurements.support import _publish

    path = _publish(tmp_path, baseline=1, subject=0)[0].path
    page = tmp_path / "report.html"
    report = render_evidence(path, html_path=page)
    result = CliRunner().invoke(app, ["report", str(path)])
    assert result.exit_code == 0
    for text in (result.output, page.read_text(), report.text):
        assert "Within-answer consistency is unknown" in " ".join(text.split())
    m = report.insights["metrics"][0]
    assert m["judge_consistency"]["complete_cases"] == 16
    assert m["judge_consistency"]["baseline"] is None
    assert m["judge_consistency"]["candidate"] is None
    assert report.insights["decision"] == "regression"
    compact = CliRunner().invoke(app, ["report", str(path), "--json"])
    assert compact.exit_code == 0
    assert "judge_consistency" not in json.dumps(json.loads(compact.output))


def test_next_plan_depends_on_retained_observations():
    once = _review({"one": ([0], [1])}, 1)
    assert "two ratings per answer" in " ".join(once.notes)
    missing = _review({"one": ([0, 0], [1])}, 2)
    assert "missing ratings" in " ".join(missing.notes)
    assert "sensitivity" not in " ".join(missing.notes).lower()
    varied = _review({"one": ([1, 0], [1, 1])}, 2)
    assert "three ratings" in " ".join(varied.notes)
    stable = _review({"one": ([1, 1, 1], [1, 1, 1])}, 3)
    assert "no new cases" in " ".join(stable.notes)
    assert "independent units" in " ".join(stable.notes)
    assert stable.judge_consistency.as_dict()["sensitivity"] is None
    assert "No check changed" not in " ".join(stable.notes)


def test_variation_before_last_rating_is_not_agreement():
    earlier = _review({"one": ([1, 0, 1], [1, 1, 1])}, 3)
    text = " ".join(earlier.notes)
    assert "revealed no new cases" in text
    assert "Review the cases where scores varied" in text
    assert not earlier.consistency_groups


def test_missing_rating_and_sufficient_precision_use_the_actual_shortfall(tmp_path):
    from invarlock.judge_measurements.reporting import _snapshot, _view
    from tests.judge_measurements.support import _publish

    path = _publish(tmp_path, incomplete=True)[0].path
    view, _ = _view(*_snapshot(path))
    metric = view.metrics[0]
    assert "1 missing or incomplete rating before" in metric.guidance[0]
    assert "already meets the count and worst-case width limits" in metric.guidance[-1]
    assert "0 more than" not in " ".join(metric.guidance)
    checks = {c.name: c for c in metric.checks}
    assert (
        checks["Independent units"].required
        == "at least 1 complete independent unit (required)"
    )
    assert (
        checks["Paired score change"].required
        == "lower >= 0; adverse if upper < 0 (required)"
    )
    assert view.decision == "insufficient_evidence"
