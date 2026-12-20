"""Captured summaries report retained numbers without inventing counts or policy."""

from copy import deepcopy

import pytest

from invarlock import captured_reporting, record_reporting
from invarlock.evaluation_comparison.comparison import compare_runs
from invarlock.evaluation_records.templates import example_project
from tests import _support_likelihood as nll
from tests._evaluation_support import build_pack, pack_json


def binary_comparison():
    baseline, subject, policy = example_project("classification")
    policy["metrics"] = policy["metrics"][:1]
    policy["slices"] = []
    snapshot = build_pack(baseline, subject, policy)
    return snapshot, pack_json(snapshot, "report"), policy


def test_recorded_score_headline_preserves_the_direction_of_a_small_change():
    from invarlock.report_presentation import render_html, render_markdown

    baseline, subject, policy = example_project("judge")
    policy["metrics"] = policy["metrics"][:1]
    policy["slices"] = []
    for run, score in ((baseline, 0.90002), (subject, 0.90001)):
        for row in run["records"]:
            row["scores"]["quality"] = score
    snapshot = build_pack(baseline, subject, policy)
    report = pack_json(snapshot, "report")
    before = deepcopy(report)
    view = record_reporting._view(report, snapshot)
    metric = view.metrics[0]
    assert metric.decision == "pass"
    assert (metric.baseline, metric.candidate) == ("0.90002 score", "0.90001 score")
    assert "0.90001 score, compared with 0.90002 score" in view.summary
    assert "interval for the change runs from -1e-05 to -1e-05 score" in view.summary
    for output in (render_markdown(view), render_html(view)):
        assert "0.9 score" not in output
    assert report == before


@pytest.mark.parametrize("losses", [0, 1])
def test_accuracy_rounding_does_not_turn_a_near_perfect_run_into_a_perfect_one(losses):
    _, comparison, _ = binary_comparison()
    metric = comparison["metrics"][0]
    metric.update(
        count=50_000,
        baseline_mean=49_999 / 50_000,
        subject_mean=(49_999 - losses) / 50_000,
        delta=-losses / 50_000,
    )
    view = record_reporting._metric_views(comparison, {})[0]
    assert view.baseline == "99.998%"
    assert view.candidate == ("99.996%" if losses else "99.998%")


def test_recorded_headline_does_not_round_a_failed_score_up_to_the_floor():
    baseline, subject, policy = example_project("judge")
    policy["metrics"] = policy["metrics"][:1]
    policy["slices"] = []
    for row in subject["records"]:
        row["scores"]["quality"] = 0.79999
    snapshot = build_pack(baseline, subject, policy)
    report = pack_json(snapshot, "report")
    view = record_reporting._view(report, snapshot)
    assert view.decision == "regression"
    assert "0.79999 score" in view.summary
    assert "must be at least 0.8 score" in view.summary


def test_single_metric_summary_includes_values_interval_and_bound_requirements():
    snapshot, comparison, _ = binary_comparison()
    view = record_reporting._view(comparison, snapshot)
    metric = view.metrics[0]
    assert (
        f"the candidate's {metric.display_name} was {metric.candidate}, compared with {metric.baseline} for the baseline, a change of {metric.change}."
        in view.summary
    )
    assert "The 95% interval for the change runs from" in view.summary
    assert f"Across {metric.count} usable pairs" in view.summary
    assert ";" not in view.summary
    assert "All configured checks passed" not in view.summary
    assert "Matches:" not in view.summary
    assert "The policy requires the interval to stay at or above" in view.summary
    assert "The candidate score must be at least 80%" in view.summary
    assert "No absolute minimum score" not in view.summary
    assert metric.interval.neutral == 0
    assert metric.interval.threshold_direction == "minimum"
    assert metric.interval.method == "Newcombe hybrid score"


def test_absent_floor_claim_requires_supplied_bound_policy():
    baseline, subject, policy = example_project("classification")
    policy["metrics"] = policy["metrics"][:1]
    policy["slices"] = []
    policy["metrics"][0].pop("subject_minimum")
    snapshot = build_pack(baseline, subject, policy)
    comparison = pack_json(snapshot, "report")
    bound = record_reporting._view(comparison, snapshot)
    unbound = record_reporting._view(comparison, None)
    assert "No absolute minimum score is required by this policy." in bound.summary
    assert "No absolute minimum score" not in str(unbound)
    assert unbound.metrics[0].interval.threshold_direction is None


def test_summary_aggregates_scopes_without_adding_overlapping_pair_counts():
    snapshot, comparison, _ = binary_comparison()
    comparison["metrics"] = [
        {**comparison["metrics"][0], "slice": scope, "decision": decision}
        for scope, decision in (
            ("overall", "pass"),
            ("west", "regression"),
            ("east", "insufficient_evidence"),
        )
    ]
    metrics = record_reporting._metric_views(comparison, {})
    summary = record_reporting._captured_summary(metrics)
    assert summary.startswith(f"{metrics[1].display_name} (west):")
    assert "policy thresholds are unavailable" in summary
    assert (
        "3 metric / scope results: 1 passed, 1 did not meet policy, and 1 needs more evidence."
        in summary
    )
    assert "overlapping slice counts must not be added together" in summary


@pytest.mark.parametrize(
    "mutation",
    [
        None,
        "missing",
        "nonbinary",
        "aggregation",
        "rounded_mean",
        "out_of_range",
        "unavailable",
        "huge_count",
        "inexact_count",
    ],
)
def test_match_counts_require_complete_binary_mean_with_exact_integer_arithmetic(
    mutation,
):
    _, comparison, _ = binary_comparison()
    metric = comparison["metrics"][0]
    metric.update(
        kind="exact_match", count=400, baseline_mean=0.05, subject_mean=0.06, delta=0.01
    )
    if mutation == "missing":
        metric["missing_ids"] = ["case-missing"]
        metric["decision"] = "insufficient_evidence"
    elif mutation == "nonbinary":
        metric["kind"] = "recorded"
    elif mutation == "aggregation":
        metric["aggregation"] = "median"
    elif mutation == "rounded_mean":
        metric["baseline_mean"] = 0.050001
    elif mutation == "out_of_range":
        metric["subject_mean"] = 1.1
    elif mutation == "unavailable":
        metric["baseline_mean"] = None
    elif mutation == "huge_count":
        metric["count"] = 10**400
    elif mutation == "inexact_count":
        metric["count"] = 2**53 + 1
    before = deepcopy(comparison)
    view = record_reporting._metric_views(comparison, {})[0]
    match_notes = [note for note in view.notes if note.startswith("Matches:")]
    assert match_notes == (
        [] if mutation else ["Matches: baseline 20 of 400; candidate 24 of 400."]
    )
    assert view.baseline_detail == ("" if mutation else "20 of 400 matched")
    assert view.candidate_detail == ("" if mutation else "24 of 400 matched")
    assert "required" not in view.count_detail
    assert comparison == before


def test_sdk_supplied_comparison_check_runs_before_shared_assembly(monkeypatch):
    snapshot, comparison, _ = binary_comparison()
    comparison["metrics"][0]["reasons"] = ["changed after binding"]

    def forbidden(*args, **kwargs):
        raise AssertionError("unbound comparison reached shared presentation")

    monkeypatch.setattr(record_reporting, "_assemble_view", forbidden)
    with pytest.raises(
        record_reporting.EvaluationRecordsError, match="differs from supplied evidence"
    ):
        record_reporting._view(comparison, snapshot)


def test_cli_scope_validation_runs_before_shared_assembly(monkeypatch):
    snapshot, _, _ = binary_comparison()
    manifest, inputs, signer = captured_reporting.load_payloads(snapshot)
    inputs["report"]["metrics"].clear()

    def forbidden(*args, **kwargs):
        raise AssertionError("missing scopes reached shared presentation")

    monkeypatch.setattr(captured_reporting, "_assemble_view", forbidden)
    with pytest.raises(
        captured_reporting.CapturedReportError, match="contains no metrics"
    ):
        captured_reporting._view(manifest, inputs, signer)


@pytest.mark.parametrize("decision", ["regression", "insufficient_evidence"])
def test_single_metric_nonpass_summary_preserves_explanation(decision):
    _, comparison, _ = binary_comparison()
    comparison["metrics"][0].update(
        decision=decision, reasons=["Recorded requirement was not met"]
    )
    metric = record_reporting._metric_views(comparison, {})[0]
    summary = record_reporting._captured_summary((metric,))
    assert summary.startswith(metric.explanation)
    assert "Matches:" not in summary


@pytest.mark.parametrize("with_policy", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_count_sublabels_preserve_included_and_usable_pairs_and_policy_scope(
    with_policy, missing
):
    _, comparison, policy = binary_comparison()
    metric = comparison["metrics"][0]
    metric["missing_ids"] = ["one-missing"] if missing else []
    if missing:
        metric["decision"] = "insufficient_evidence"
    count = metric["count"]
    configured = (
        {item["name"]: item for item in policy["metrics"]} if with_policy else {}
    )
    rendered = record_reporting._metric_views(comparison, configured)[0]
    assert rendered.count == str(count - int(missing))
    assert rendered.count_detail.startswith(
        f"{int(missing)} missing · {count} included"
    )
    if with_policy:
        minimum = policy["metrics"][0]["minimum_count"]
        assert rendered.count_detail.endswith(f"≥ {minimum} required")
    else:
        assert "required" not in rendered.count_detail
    if missing:
        assert rendered.baseline_detail == rendered.candidate_detail == ""


def test_nll_sublabels_do_not_invent_match_counts():
    configured = nll.policy()
    comparison = compare_runs(
        nll.run([nll.row()]), nll.run([nll.row(logprob=-3)]), configured
    )
    rendered = record_reporting._metric_views(
        comparison, {"nll": configured["metrics"][0]}
    )[0]
    assert rendered.baseline == "2 nats / byte"
    assert rendered.baseline_detail == rendered.candidate_detail == ""
    assert rendered.count_detail == "0 missing · 1 included · ≥ 1 required"
    assert "matched" not in str(rendered)


@pytest.mark.parametrize("scope", ["overall", "west"])
def test_nll_summary_describes_ratio_without_calling_it_a_delta(scope):
    configured = nll.policy()
    comparison = compare_runs(
        nll.run([nll.row()]), nll.run([nll.row(logprob=-3)]), configured
    )
    comparison["metrics"][0]["slice"] = scope
    metrics = record_reporting._metric_views(
        comparison, {"nll": configured["metrics"][0]}
    )
    summary = record_reporting._captured_summary(metrics, comparison)
    assert "Across 1 usable pair" in summary
    assert (
        "the candidate's NLL was 1.5 nats / byte, compared with 2 nats / byte for the baseline"
        in summary
    )
    assert "a candidate-to-baseline ratio of 0.75" in summary
    assert "The 95% interval for the ratio runs from" in summary
    assert "at or below 1.1." in summary
    assert "a change of 0.75" not in summary
    assert ("within the west slice" in summary) is (scope == "west")


@pytest.mark.parametrize("missing", [0, 1, 40])
def test_unavailable_summary_explains_usable_pairs_without_inventing_scores(missing):
    baseline, subject, policy = example_project("classification")
    policy["metrics"] = policy["metrics"][:1]
    policy["slices"] = []
    # A complete schedule can still be insufficient for the configured count.
    policy["metrics"][0]["minimum_count"] = 50
    for row in subject["records"][:missing]:
        row["output"] = None
        row["error"] = "capture failed"
    snapshot = build_pack(baseline, subject, policy)
    comparison = pack_json(snapshot, "report")
    before = dict(snapshot.files)
    view = record_reporting._view(comparison, snapshot)
    assert "There are fewer paired records than the policy requires." in view.summary
    assert f"unavailable across {40 - missing} usable pairs" in view.summary
    assert "No change estimate or uncertainty interval is available." in view.summary
    assert "The policy requires at least 50 included pairs." in view.summary
    if missing:
        assert f"Of 40 included pairs, {missing}" in view.summary
        assert "missing result" in view.summary
    else:
        assert "have missing results" not in view.summary
    assert "a change of" not in view.summary
    assert "was 0" not in view.summary
    assert snapshot.files == before


def test_missing_nll_summary_marks_ratio_unavailable_without_implying_zero():
    configured = nll.policy()
    missing = nll.row()
    del missing["likelihood"]
    comparison = compare_runs(nll.run([nll.row()]), nll.run([missing]), configured)
    metrics = record_reporting._metric_views(
        comparison, {"nll": configured["metrics"][0]}
    )
    summary = record_reporting._captured_summary(metrics, comparison)
    assert "unavailable across 0 usable pairs" in summary
    assert "Of 1 included pair, 1 has a missing result." in summary
    assert "No ratio estimate or uncertainty interval is available." in summary
    assert "ratio of 0" not in summary


def test_multi_summary_names_first_failed_check_without_ranking_metric_units():
    from dataclasses import replace

    from invarlock.report_presentation import CheckView, MetricView

    passing = MetricView(
        "accuracy", "overall", "pass", "80%", "90%", "+10 pp", "400", "Passed"
    )
    failed = replace(
        passing,
        name="quality",
        decision="regression",
        explanation="Recorded explanation.",
        checks=(CheckView("Allowed change", "-26.11 pp", ">= -20 pp", False),),
    )
    later = replace(
        failed,
        name="latency",
        checks=(CheckView("Maximum latency", "999 ms", "<= 100 ms", False),),
    )
    summary = record_reporting._captured_summary((passing, failed, later))
    assert summary.startswith("quality (overall): Recorded explanation.")
    assert "worst" not in summary
    incomplete = replace(
        passing,
        decision="insufficient_evidence",
        checks=(),
        explanation="Recorded explanation.",
    )
    assert record_reporting._captured_summary((passing, incomplete)).startswith(
        "accuracy (overall): Recorded explanation."
    )
    assert record_reporting._captured_summary((passing, passing)).startswith(
        "2 metric / scope results: 2 passed"
    )


@pytest.mark.parametrize(
    "scores,maximum,expected",
    [
        (
            (-4.4, -4.4),
            1.05,
            "The observed NLL ratio exceeded the policy limit. Lower NLL is better.",
        ),
        (
            (-2, -6),
            1.05,
            "The observed NLL ratio was within the policy limit, but its uncertainty interval extended beyond it.",
        ),
        (
            (-3.6, -3.6),
            0.8,
            "The observed NLL ratio exceeded the policy limit. Lower NLL is better.",
        ),
    ],
)
def test_nll_opening_explains_failed_bound_instead_of_repeating_status(
    scores, maximum, expected
):
    configured = nll.policy()
    configured["metrics"][0]["ratio_max"] = maximum
    comparison = compare_runs(
        nll.run([nll.row("a"), nll.row("b")]),
        nll.run([nll.row("a", scores[0]), nll.row("b", scores[1])]),
        configured,
    )
    before = deepcopy(comparison)
    metrics = record_reporting._metric_views(
        comparison, {"nll": configured["metrics"][0]}
    )
    assert metrics[0].decision == "regression"
    summary = record_reporting._captured_summary(metrics, comparison)
    assert summary.startswith(expected)
    assert "The policy was not met" not in summary
    assert "candidate-to-baseline ratio of" in summary
    assert comparison == before


@pytest.mark.parametrize(
    "direction,estimate",
    [("minimum", -3), ("minimum", 1), ("maximum", 3), ("maximum", -1)],
)
def test_scalar_opening_respects_direction_and_does_not_call_every_failure_a_loss(
    direction, estimate
):
    from dataclasses import replace

    from invarlock.report_presentation import CheckView, IntervalView

    _, comparison, _ = binary_comparison()
    base = record_reporting._metric_views(comparison, {})[0]
    interval = IntervalView(
        -4, 4, estimate, 0, "Interval", "score", threshold_direction=direction
    )
    metric = replace(
        base,
        decision="regression",
        interval=interval,
        checks=(CheckView("Allowed change", "bound", "limit", False),),
    )
    opening = record_reporting._captured_opening(metric)
    within = estimate >= 0 if direction == "minimum" else estimate <= 0
    assert ("within the policy limit" in opening) == within
    assert ("outside the range" in opening) != within
    assert "loss" not in opening
    assert "The policy was not met" not in opening


@pytest.mark.parametrize("ratio", [0.99999, 1.0, 1.0004, 1.0000000000000002])
def test_captured_tiny_ratio_preserves_change_and_interval(ratio):
    from invarlock.report_presentation import render_html, render_markdown

    configured = nll.policy()
    configured["metrics"][0]["ratio_max"] = 1.0
    snapshot = build_pack(
        nll.run([nll.row()]), nll.run([nll.row(logprob=-4 * ratio)]), configured
    )
    comparison = pack_json(snapshot, "report")
    before = deepcopy(comparison)
    view = record_reporting._view(comparison, snapshot)
    metric = view.metrics[0]
    text = "1" if ratio == 1 else str(ratio)
    assert metric.decision == ("pass" if ratio <= 1 else "regression")
    assert metric.change == text + " ratio"
    assert (metric.baseline == metric.candidate) == (ratio == 1)
    assert f"candidate-to-baseline ratio of {text}." in view.summary
    assert f"ratio runs from {text} to {text}." in view.summary
    assert f"[{text}, {text}] ratio." in render_markdown(view)
    assert f"Estimate {text} ratio." in render_html(view)
    assert comparison == before
