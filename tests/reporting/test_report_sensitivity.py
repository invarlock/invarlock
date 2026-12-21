"""Judge schedule sensitivity is descriptive and preserves the full replay."""

import hashlib
from decimal import Inexact, localcontext
from fractions import Fraction

import pytest

from invarlock.judge_measurements.analysis import decode_analysis_policy
from invarlock.judge_measurements.contracts import canonical_payload
from invarlock.report_ratings import JudgeConsistency, RatingPairs
from invarlock.report_sensitivity import Sensitivity, sensitivity
from tests.judge_measurements.support import _analyze, _bundle, _fixture, _retain


def _retained(scores, *, groups=None, **changes):
    plan, data = _bundle(
        repetitions=len(scores(0, "baseline")), **({"groups": groups} if groups else {})
    )
    values = {}
    for trial in data["trials"]:
        case, side = trial["case_id"], trial["side"]
        i = int(case.removeprefix("case-"))
        value = scores(i, side)[trial["repetition"] - 1]
        rating = "correct" if value else "incorrect"
        response = canonical_payload({"rating": rating})
        trial["attempts"][0]["response"].update(
            text=response.decode(), sha256=hashlib.sha256(response).hexdigest()
        )
        trial["parse"].update(rating=rating, value=str(value))
        values.setdefault((case, side), []).append(Fraction(value))
    _retain(data)
    policy = _fixture("analysis_policy.json")
    policy.update(
        plan_sha256=data["plan_sha256"],
        minimum_units=1,
        maximum_interval_width="2",
        allowed_degradation="0",
    )
    policy.update(changes)
    return plan, policy, data, values


def _inputs(scores, **options):
    plan, policy, data, values = _retained(scores, **options)
    result = _analyze(plan, data, decode_analysis_policy(policy, plan=plan))
    return plan, policy, result.to_dict(), values


def test_unequal_units_and_nonterminating_means_keep_the_recorded_precision():
    def scores(i, side):
        if side == "baseline":
            return (0, 0, 0)
        return [(1, 1, 1), (0, 0, 0), (0, 1, 1)][i]

    inputs = _inputs(scores, groups=("a", "a", "b"), minimum_units=3)
    with localcontext() as context:
        context.prec = 2
        context.traps[Inexact] = True
        result = sensitivity(*inputs)
    assert result == Sensitivity(
        effect_min="0.500000000000000",
        effect_max="0.750000000000000",
        changed_checks=(),
        prefix_changed_checks=(),
        last_changed_checks=(),
        prefix_effects=("0.250000000000000", "0.500000000000000", "0.583333333333333"),
    )


def test_only_subject_check_moves_when_the_paired_effect_is_always_zero():
    inputs = _inputs(
        lambda i, side: (0, 1, 1), allowed_degradation="1", subject_bound="0.5"
    )
    result = sensitivity(*inputs)
    assert result.effect_min == result.effect_max == "0E-15"
    assert result.changed_checks == result.prefix_changed_checks == ("subject_bound",)
    assert result.last_changed_checks == ()
    assert inputs[2]["decision"] == "insufficient_evidence"


@pytest.mark.parametrize("direction", ["higher", "lower"])
def test_last_repetition_changes_the_paired_check_in_either_direction(direction):
    bad = int(direction == "lower")
    inputs = _inputs(
        lambda i, side: (bad,) * 3 if side == "baseline" else (1 - bad, 1 - bad, bad),
        direction=direction,
    )
    result = sensitivity(*inputs)
    assert result.changed_checks == result.last_changed_checks == ("paired_effect",)
    assert result.prefix_changed_checks == ("paired_effect",)
    assert result.prefix_effects[-1] == inputs[2]["effect_interval"]["mean"]
    assert result.prefix_effects[0].startswith("-") == (direction == "lower")


@pytest.mark.parametrize(
    "subject,omitted,shorter",
    [((1, 0, 0), (), ("paired_effect",)), ((0, 1, 1), ("paired_effect",), ())],
)
def test_prefix_and_omission_checks_are_distinct(subject, omitted, shorter):
    inputs = _inputs(lambda i, side: (0, 0, 0) if side == "baseline" else subject)
    result = sensitivity(*inputs)
    assert result.changed_checks == omitted
    assert result.prefix_changed_checks == shorter
    summary = JudgeConsistency(
        3, 16, 0, 16, RatingPairs(0, 0, 48), RatingPairs(16, 32, 48), sensitivity=result
    )
    message = " ".join(summary.notes())
    assert ("At least one omission changed" in message) == bool(omitted)
    assert ("Keeping only the first ratings changed" in message) == bool(shorter)
    assert result.last_changed_checks == ()


def test_two_repetitions_can_move_both_checks_even_for_an_advisory_metric():
    inputs = _inputs(
        lambda i, side: (0, 0) if side == "baseline" else (1, 0),
        subject_bound="0.5",
        maximum_interval_width="1",
        decision_role="advisory",
        allowed_degradation="1",
    )
    assert inputs[2]["gates"][0]["reasons"] == ["maximum_interval_width_exceeded"]
    result = sensitivity(*inputs)
    assert (
        result.changed_checks
        == result.last_changed_checks
        == ("paired_effect", "subject_bound")
    )
    assert result.prefix_effects == ("1.000000000000000", "0.500000000000000")
    assert (
        result.effect_min == "0E-15" and result.effect_max == result.prefix_effects[0]
    )


def test_single_rating_cannot_be_omitted():
    assert sensitivity(*_inputs(lambda i, side: (1,), groups=("one",))) is None


def test_missing_or_unbound_inputs_cannot_produce_subset_claims():
    plan, policy, analysis, values = _inputs(lambda i, side: (1, 0), groups=("one",))
    assert sensitivity(plan, policy, analysis, values) is not None
    unbound = {**policy, "plan_sha256": "0" * 64}
    assert sensitivity(plan, unbound, analysis, values) is None
    for bad in (
        {},
        {**values, ("other", "subject"): [Fraction(0)]},
        {**values, ("case-0", "subject"): [Fraction(0)]},
        {**values, ("case-0", "subject"): [Fraction(1, 2), Fraction(1, 2)]},
        {**values, ("case-0", "subject"): [Fraction(1), Fraction(1)]},
    ):
        assert sensitivity(plan, policy, analysis, bad) is None
    for change in (
        {"gates": []},
        {"counts": {**analysis["counts"], "incomplete_trials": 1}},
        {"subject_interval": None},
        {"decision": "pass"},
        {"effect_interval": {**analysis["effect_interval"], "lower": "0"}},
    ):
        assert sensitivity(plan, policy, {**analysis, **change}, values) is None


def test_replayed_report_separates_new_disagreements_from_decision_changes(tmp_path):
    import json

    from typer.testing import CliRunner

    from invarlock.cli.app import app
    from invarlock.evidence_reporting import render_evidence
    from invarlock.judge_measurements.reporting import _snapshot, _view
    from invarlock.report_links import filters
    from tests.judge_measurements.support import KEY, _runs, publish_judge_evidence

    def scores(i, side):
        if side == "baseline":
            return (0, 0, 0)
        return {0: (0, 0, 1), 1: (0, 1, 0), 2: (1, 1, 1)}.get(i, (0, 0, 0))

    plan, policy, data, _ = _retained(scores, allowed_degradation="1")
    baseline, subject = _runs(plan)
    path = publish_judge_evidence(
        tmp_path / "evidence",
        plan=plan,
        measurements=data,
        baseline_run=baseline,
        subject_run=subject,
        analysis_policy=policy,
        signing_key=KEY,
        signer_identity="example-signer",
    ).path
    publication, artifacts = _snapshot(path)
    original = canonical_payload(artifacts)
    view, _ = _view(publication, artifacts)
    assert canonical_payload(artifacts) == original
    review = view.metrics[0].cases
    assert view.decision == publication.analysis_result.to_dict()["decision"]
    page = tmp_path / "report.html"
    insights = tmp_path / "insights.json"
    report = render_evidence(path, html_path=page, insights_path=insights)
    observed = report.insights["metrics"][0]["judge_consistency"]
    assert (
        observed == json.loads(insights.read_bytes())["metrics"][0]["judge_consistency"]
    )
    assert observed["sensitivity"]["changed_checks"] == []
    assert observed["sensitivity"]["prefix_changed_checks"] == []
    assert observed["first_disagreements"] == [1, 1]
    assert (
        observed["same_inputs"] == 16
        and observed["same_inputs_with_different_scores"] == 3
    )
    result = CliRunner().invoke(app, ["report", str(path)])
    assert result.exit_code == 0
    for text in (report.text, page.read_text(), result.output):
        text = " ".join(text.split())
        assert "Rating 3 revealed 1 more case" in text
        assert "No check changed" in text
        assert "keep 3 ratings" in text
        assert "16 of 16" in text
    groups = filters(review, view)
    rows = review.population
    for label, expected in (
        ("First disagreement at rating 3", {"case-0"}),
        ("Same inputs with different scores", {"case-0", "case-1", "case-2"}),
    ):
        assert {rows[i].key for i in groups[label]} == expected
        assert f'#cases-1?g={list(groups).index(label) + 1}"' in page.read_text()
    assert _snapshot(path)[1] == artifacts
    assert "<h4>Judge consistency</h4>" in page.read_text()
    assert "<dt>First disagreement</dt>" in page.read_text()
    assert "**First disagreement**" in report.text
    assert "**Next plan**" in report.text


def _review(scores, **options):
    from invarlock.report_insights import judge_review

    plan, policy, data, _ = _retained(scores, **options)
    full = _analyze(plan, data, decode_analysis_policy(policy, plan=plan))
    return judge_review(
        plan,
        policy,
        full.to_dict(),
        data["trials"],
        {c["case_id"]: {} for c in plan["answer_bindings"]},
    )[0]


def test_equal_scores_on_identical_inputs_do_not_create_a_false_case_link():
    review = _review(lambda i, s: (1, 1))
    assert not review.consistency_groups and not review.variable
    assert review.judge_consistency.same_inputs_with_different_scores == 0
    assert "Scores differed" not in " ".join(review.notes)
    assert "no check changed" in " ".join(review.notes).lower()


@pytest.mark.parametrize(
    "values,changed",
    [
        ((0, 1, 1), "candidate bound"),
        ((1, 1, 0), "paired change"),
    ],
)
def test_report_distinguishes_checks_that_change(values, changed):
    same = changed == "candidate bound"
    review = _review(
        lambda i, side: values if same or side == "subject" else (0, 0, 0),
        **({"allowed_degradation": "1", "subject_bound": "0.5"} if same else {}),
    )
    text = " ".join(review.notes)
    assert f"changed the result for {changed}" in text
    assert "Review the variable scores" in text
    assert "No check changed" not in text
    assert "keep 3 ratings" not in text


def test_identical_inputs_can_disagree_across_internally_stable_sides():
    review = _review(lambda i, side: (1, 1) if side == "baseline" else (0, 0))
    summary = review.judge_consistency
    assert summary.varied_cases == 0
    assert summary.same_inputs_with_different_scores == 16
    assert "Review the different scores on matching inputs" in summary.next_plan()
    assert "Agreement here" not in summary.next_plan()
    assert "Baseline scores 1, 1 · Candidate scores 0, 0" in review.cases[0].detail
    assert not review.variable
    assert len(review.consistency_groups) == 1
    assert len(review.consistency_groups[0].members) == 16
