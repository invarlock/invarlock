"""Simple readings preserve scoring units, uncertainty and missing evidence."""

from dataclasses import replace
from pathlib import Path

import pytest

from invarlock.client_review import _view
from invarlock.client_review_presentation import _score_chart, brief
from invarlock.report_presentation import (
    AuthoredReview,
    CheckView,
    IntervalView,
    MetricView,
    ReportView,
    ScoreView,
)
from invarlock.report_reading import (
    observed_change,
    range_reading,
    score_caption,
    score_scale,
    suggested_action,
)

ROOT = Path(__file__).resolve().parents[2]


def metric(**changes):
    value = MetricView(
        name="Word match",
        scope="overall",
        decision="pass",
        baseline="5%",
        candidate="6%",
        change="+1 pp",
        count="400",
        explanation="Recorded comparison",
        scores=ScoreView("accuracy", 0.05, 0.06, "higher"),
        interval=IntervalView(
            -1.444, 3.526, 1, -2, "Paired interval", "pp", "minimum", 0
        ),
    )
    return replace(value, **changes)


def test_low_accuracy_uses_full_scale_without_invented_match_counts():
    value = metric()
    chart = _score_chart(value)
    assert score_scale(value) == 1
    assert "width:5.000000%" in chart and "width:6.000000%" in chart
    assert "0–100%" in chart
    assert "matched" not in chart  # A rounded mean does not supply integer counts.
    assert "includes no change" in range_reading(value)
    assert "does not establish an improvement" in range_reading(value)
    assert observed_change(value) == "+1 percentage point"


@pytest.mark.parametrize(
    "kind, unit, percent, expected",
    [
        ("accuracy", "score", True, ("99.999%", "100%")),
        ("rubric", "score", False, ("0.99999 score", "1 score")),
        ("loss", "nats / byte", False, ("0.99999 nats / byte", "1 nats / byte")),
    ],
)
def test_score_labels_do_not_round_away_a_change(kind, unit, percent, expected):
    scores = ScoreView(kind, 0.99999, 1, "lower" if kind == "loss" else "higher")
    assert scores.labels(unit, percentage=percent) == expected


def test_narrow_change_range_stays_distinct_from_the_policy_limit():
    interval = IntervalView(
        0.90001, 0.90003, 0.90002, 0.90004, "Paired interval", "score", "minimum", 0
    )
    value = metric(interval=interval, scores=ScoreView("score", 0, 0.90002, "higher"))
    assert interval.display(interval.lower) == "0.90001"
    assert interval.display(interval.upper) == "0.90003"
    for concise in (True, False):
        text = range_reading(value, concise=concise)
        assert "+0.90001 to +0.90003 score" in text
        assert "+0.90004 score" in text
    assert "+0.90001 to +0.90003 score" in range_reading(
        value, include_requirement=False
    )


@pytest.mark.parametrize(
    "scores",
    [
        None,
        ScoreView("score", 0.2, 0.3, "higher"),
        ScoreView("accuracy", None, 0.3, "higher"),
        ScoreView("accuracy", 0.2, float("nan"), "higher"),
        ScoreView("accuracy", 0.2, float("inf"), "higher"),
        ScoreView("accuracy", -0.2, 0.3, "higher"),
        ScoreView("accuracy", 0.2, 1.1, "higher"),
        ScoreView("loss", 0, 0, "lower"),
    ],
)
def test_unavailable_or_unknown_scale_uses_text(scores):
    value = metric(scores=scores)
    assert score_scale(value) is None
    assert _score_chart(value) == ""


def test_loss_has_zero_origin_and_relative_change_without_quality_claim():
    value = metric(
        scores=ScoreView("loss", 0.5, 0.55, "lower"),
        interval=IntervalView(
            1.08, 1.12, 1.1, 1.05, "Resampling", "ratio", "maximum", 1
        ),
        decision="regression",
        checks=(CheckView("Maximum NLL ratio", "1.12", "<= 1.05", False),),
    )
    assert score_scale(value) == 0.55
    assert observed_change(value) == "+10% loss"
    reading = range_reading(value)
    assert "Loss change range: +8 to +12%" in reading
    assert "upper end at most +5%" in reading
    assert "quality" not in reading
    assert "observed change is outside" in suggested_action(value)
    within = replace(value, interval=replace(value.interval, estimate=1.02))
    assert "observed score alone is not enough" in suggested_action(within)


def test_judge_rubric_is_never_rendered_as_accuracy():
    value = metric(
        scores=ScoreView("rubric", 0.2, 0.3, "higher"),
        baseline="0.2 score",
        candidate="0.3 score",
        change="+0.1 score",
        interval=IntervalView(
            -0.1, 0.3, 0.1, -0.2, "Bounded effect", "score", "minimum", 0
        ),
    )
    assert score_scale(value) == 1
    assert "not a percentage of correct answers" in score_caption(value)
    assert "0–1" in _score_chart(value)
    assert "percentage points" not in range_reading(value)
    assert observed_change(value) == "+0.1 score"


@pytest.mark.parametrize(
    "name,phrase",
    [
        ("Complete paired results", "missing results"),
        ("Schedule completeness", "missing results"),
        ("Independent units", "independent evidence"),
        ("Interval width", "too wide or unavailable"),
        ("Subject minimum", "candidate's task quality"),
        ("Baseline accuracy", "reference version"),
        ("Policy thresholds", "unavailable or unmet checks"),
    ],
)
def test_actions_follow_the_unresolved_check(name, phrase):
    value = metric(
        decision="insufficient_evidence",
        checks=(CheckView(name, "Unavailable", "Required", None),),
    )
    assert phrase in suggested_action(value)
    assert "approve" not in suggested_action(value)


def test_missing_and_tiny_ranges_do_not_turn_into_certainty_or_zero():
    assert observed_change(metric(change="Unavailable")) == "Unavailable"
    assert "No change range is available" in range_reading(metric(interval=None))
    value = metric(
        interval=IntervalView(
            -0.000001, 0.000001, 0, -0.01, "Paired", "pp", "minimum", 0
        )
    )
    assert "-1e-06 to +1e-06" in range_reading(value)
    assert "unavailable in this view" in range_reading(
        replace(value, interval=replace(value.interval, upper=float("nan")))
    )


@pytest.mark.parametrize("family", ["native", "captured", "judge", "combined"])
def test_validated_families_supply_semantics_and_fallback_links(tmp_path, family):
    if family == "native":
        path = ROOT / "examples/acceptance-handoff/golden/evidence"
        expected = {"accuracy"}
    elif family == "captured":
        path = (
            ROOT / "examples/captured-results/references/mistral-7b-likelihood/evidence"
        )
        expected = {"loss"}
    elif family == "judge":
        from tests.judge_measurements.support import _publish

        path = _publish(tmp_path)[0].path
        expected = {"rubric"}
    else:
        from tests.evidence_sets.support import fixture

        path = fixture(tmp_path)[0]
        expected = {"accuracy", "rubric"}
    view, _, digest = _view(path)
    assert {m.scores.kind for m in view.metrics} == expected
    view = replace(
        view,
        review=AuthoredReview(
            "Authored review",
            "Owner",
            (),
            "Review the result",
            "Pending owner decision",
            (),
            "Review the checks",
        ),
    )
    for html in (True, False):
        result = brief(view, digest=digest, html=html)
        assert "An application-specific interpretation was not supplied" in result
        assert "Pending owner decision" in result
        assert "Not performed for this recipient" in result
        for i in range(1, len(view.metrics) + 1):
            assert f"technical-report.html#metric-result-{i}" in result


def test_bounded_brief_does_not_silently_hide_additional_results():
    view = ReportView(
        "Review",
        "Custom",
        "pass",
        "summary",
        (metric(),) * 7,
        (),
        review=AuthoredReview(
            "Authored", "Owner", (), "Review", "Pending", (), "Review"
        ),
    )
    for html in (True, False):
        result = brief(view, digest="sha256:abc", html=html)
        assert "Showing 6 of 7" in result
        assert "technical-report.html#metric-result-6" in result
        assert "technical-report.html#metric-result-7" not in result


def test_unknown_scores_do_not_invent_units_or_release_authority():
    assert "recorded units" in score_caption(metric(scores=None))
    action = suggested_action(metric())
    assert "intended use" in action and "before making a release decision" in action


@pytest.mark.parametrize("threshold,direction", [(None, None), (1.0, None)])
def test_range_without_a_defined_requirement_does_not_invent_one(threshold, direction):
    value = metric(
        interval=IntervalView(0.1, 0.2, 0.15, threshold, "Range", "score", direction)
    )
    text = range_reading(value)
    assert "Change range: +0.1 to +0.2 score." == text
    assert "Required" not in text and "Failure margin" not in text


def test_finite_loss_ratio_that_overflows_percent_conversion_stays_unavailable():
    value = metric(
        change="Recorded ratio: 1e308",
        scores=ScoreView("loss", 1.0, 1e308, "lower"),
        interval=IntervalView(1e308, 1e308, 1e308, None, "Range", "ratio", None, 1),
    )
    assert "unavailable to unavailable%" in range_reading(value)
    assert observed_change(value) == "Recorded ratio: 1e308"


def test_change_limit_is_not_the_whole_decision():
    from invarlock.report_presentation import render_html, render_markdown
    from invarlock.report_reading import change_boundary

    value = metric(
        decision="fail",
        checks=(
            CheckView("Allowed change", "-1.444 pp", ">= -2 pp", True),
            CheckView("Subject minimum", "6%", ">= 50%", False),
        ),
    )
    assert change_boundary(value)[-1] == ("Inside limit", "0.556 pp")
    view = ReportView("Review", "Captured", "fail", "Minimum missed", (value,), ())
    for output in (render_html(view), render_markdown(view)):
        assert "Policy not met" in output and "Inside limit" in output
        assert "Candidate minimum" in output
    assert "The interval includes no change" in render_html(view)


@pytest.mark.parametrize("passed", [True, False, None])
def test_boundary_requires_resolved_consistent_check_and_display_precision(passed):
    from invarlock.report_reading import change_boundary

    check = CheckView("Allowed change", "value", "limit", passed)
    value = metric(checks=(check,))
    assert bool(change_boundary(value)) is (passed is True)
    for interval in (
        None,
        replace(value.interval, threshold=None),
        replace(value.interval, lower=-2.0000001),
        replace(value.interval, upper=float("inf")),
        replace(value.interval, estimate=float("nan")),
        replace(value.interval, lower=5),
    ):
        assert not change_boundary(replace(value, interval=interval))
    assert not change_boundary(replace(value, checks=(check, check)))


def test_tied_limit_and_judge_precision_are_distinct():
    from invarlock.report_reading import change_boundary

    value = metric(
        checks=(CheckView("Allowed change", "-2", ">= -2", True),),
        interval=IntervalView(-2, 4, 1, -2, "Range", "pp", "minimum", 0),
    )
    assert change_boundary(value)[-1] == ("At limit", "0 pp")
    assert not change_boundary(
        replace(value, scores=ScoreView("rubric", 0.1, 0.2, "higher"))
    )


def test_unavailable_required_check_precedes_advisory_and_keeps_result_number():
    from invarlock.report_presentation import render_html, render_markdown

    advisory = metric(name="Advice", required=False, decision="insufficient_evidence")
    required = metric(
        name="Required",
        checks=(CheckView("Policy thresholds", "Unavailable", "Policy", None),),
    )
    view = ReportView(
        "Review", "Mixed", "pass", "Retained status", (advisory, required), ()
    )
    for output in (render_html(view), render_markdown(view)):
        assert output.index("Result 2: Required") < output.index("Result 1: Advice")
        assert "advisory" in output and "Policy thresholds" in output
        assert "No failed or unresolved" not in output


def test_only_complete_literal_matches_get_reconciled_case_ids():
    from copy import deepcopy

    from invarlock.client_review_presentation import _case_links
    from invarlock.report_cases import with_match_changes

    m = metric()
    view = ReportView(
        "Example", "captured", "pass", "", (m, replace(m, scope="slice")), assurance=()
    )
    rows = [
        {
            "id": f"<case-{i:02}>",
            "output": "private answer",
            "expected": "private answer",
        }
        for i in range(23)
    ]
    inputs = {
        "baseline": {"records": list(reversed(rows))},
        "subject": {"records": [dict(row, output="different answer") for row in rows]},
        "policy": {"metrics": [{"name": m.name, "kind": "exact_match"}]},
        "report": {
            "metrics": [
                {
                    "name": m.name,
                    "slice": "overall",
                    "count": len(rows),
                    "missing_ids": [],
                    "aggregation": "mean",
                    "baseline_mean": 1,
                    "subject_mean": 0,
                }
            ]
        },
    }
    overall, sliced = with_match_changes(view, inputs).metrics
    assert sliced.match_changes is None
    changes = overall.match_changes
    assert changes and (changes.lost, changes.gained) == (23, 0)
    assert changes.lost_ids == tuple(row["id"] for row in rows[:20])
    links = _case_links(overall)
    assert "First 20 of 23" in links and "&lt;case-00&gt;" in links
    assert "<case-" not in links and "answer" not in links
    for field, changed in (
        ("policy", {"kind": "normalized_match"}),
        ("policy", {"configuration": {"lowercase": True}}),
        ("report", {"missing_ids": ["<case-00>"]}),
        ("report", {"baseline_mean": 0}),
        ("report", {"subject_mean": 1}),
        ("report", {"count": 22}),
        ("report", {"aggregation": "median"}),
        ("subject", {"expected": "changed"}),
        ("subject", {"output": None}),
        ("subject", {"error": "failed"}),
        ("subject", {"id": "<case-01>"}),
    ):
        altered = deepcopy(inputs)
        altered[field]["records" if field == "subject" else "metrics"][0].update(
            changed
        )
        assert with_match_changes(view, altered) == view


def test_decision_plot_keeps_the_limit_and_falls_back_when_geometry_is_ambiguous():
    from invarlock.client_review_presentation import _quick_result

    value = metric(checks=(CheckView("Allowed change", "-1.444", ">= -2", True),))
    result = _quick_result(value, multiple=False)
    assert 'class="plot inside"' in result
    assert "Minimum -2 pp" in result and "Change +1 pp" in result
    assert 'class="excluded" style="left:0;right:94.0000%"' in result
    assert "Lower bound -1.444 pp" in result
    assert result.count("Inside limit 0.556 pp") == 1
    assert "No improvement established" in result

    near = replace(
        value,
        decision="fail",
        checks=(CheckView("Allowed change", "-2.0000001", ">= -2", False),),
        interval=replace(value.interval, lower=-2.0000001),
    )
    result = _quick_result(near, multiple=False)
    assert 'class="plot ' not in result
    assert "Failure margin" in result and "-2.0000001" in result
    missing = _quick_result(replace(value, interval=None), multiple=False)
    assert 'class="plot ' not in missing and "No change range is available" in missing


def test_retained_match_map_accounts_for_every_pair_and_bounds_output():
    from invarlock.client_review_presentation import _case_grid, _quick_result

    view, _, _ = _view(
        ROOT / "examples/hosted-service/references/mistral-7b-http/evidence"
    )
    m = view.metrics[0]
    changes = m.match_changes
    assert changes and (changes.both_matched, changes.both_missed) == (11, 367)
    html = _quick_result(m, multiple=False)
    assert '<details class="policy-detail print-open">' in html
    assert html.index("An improvement remains uncertain.") < html.index(
        "See the interval"
    )
    assert html.index("See the interval") < html.index("Inside limit")
    assert "-1.444" in html and "+3.526" in html
    blocked = _quick_result(replace(m, decision="fail"), multiple=False)
    assert 'class="policy-detail' not in blocked and 'class="plot ' in blocked
    assert "Both matched" in html and "Both missed" in html
    assert 'class="tiles" aria-hidden="true"' in html
    for category, count in (
        ("lost", 9),
        ("gained", 13),
        ("shared", 11),
        ("missed", 367),
    ):
        assert f'<span class="{category}">' + "<i></i>" * count + "</span>" in html
    large = replace(m, match_changes=replace(changes, both_missed=1000000))
    text = _quick_result(large, multiple=False)
    assert "1,000,000" in text and 'class="tiles"' not in text
    assert len(text) < len(html)
    assert 'class="tiles"' not in _case_grid(replace(m, match_changes=None))


def test_native_pair_counts_come_from_the_retained_contingency_table():
    view, _, _ = _view(ROOT / "examples/acceptance-handoff/golden/evidence")
    pairs = view.metrics[0].match_changes
    assert pairs and (pairs.both_matched, pairs.both_missed) == (50, 0)


def test_maximum_limit_shades_high_values_and_keeps_other_blockers():
    from invarlock.client_review_presentation import _quick_result

    value = metric(
        decision="fail",
        interval=IntervalView(1, 4, 3, 2, "Paired interval", "pp", "maximum", 0),
        checks=(
            CheckView("Allowed change", "4", "<= 2", False),
            CheckView("Minimum count", "400", ">= 500", False),
        ),
    )
    result = _quick_result(value, multiple=False)
    assert 'class="excluded" style="left:50.0000%;right:0"' in result
    assert "Maximum +2 pp" in result and "Allowed change" in result
    assert "Upper bound +4 pp" in result
    assert result.count("Outside limit 2 pp") == 1
    assert "Minimum count" in result and "Not met" in result


@pytest.mark.parametrize(
    ("lost", "gained", "widths"),
    [(9, 13, (34.6154, 50)), (5, 0, (50, 0)), (0, 2, (0, 50)), (0, 0, None)],
)
def test_match_bars_use_one_scale_for_both_sides(lost, gained, widths):
    from invarlock.client_review_presentation import _case_links
    from invarlock.report_presentation import MatchChanges

    result = _case_links(metric(match_changes=MatchChanges(lost, gained)))
    assert f"{lost} matches lost" in result and f"{gained} matches gained" in result
    if widths:
        assert 'class="balance" aria-hidden="true"' in result
        assert f"width:{widths[0]:.4f}%" in result
        assert f"width:{widths[1]:.4f}%" in result
    else:
        assert 'class="balance"' not in result


def test_limit_without_a_neutral_reference_and_zero_span():
    from invarlock.client_review_presentation import _quick_result

    value = metric(
        interval=IntervalView(1, 2, 1, 1, "Paired interval", "pp", "minimum"),
        checks=(CheckView("Allowed change", "1", ">= 1", True),),
    )
    result = _quick_result(value, multiple=False)
    assert 'class="plot inside"' in result
    assert 'class="origin"' not in result
    assert "Minimum +1 pp" in result

    tied = replace(value, interval=replace(value.interval, upper=1))
    result = _quick_result(tied, multiple=False)
    assert 'class="plot ' not in result
    assert "Change +1 pp" in result
    assert "Lower bound ≥ +1 pp required." in result
    assert "At limit 0 pp" in result


def test_empty_review_and_missing_check_details_preserve_uncertainty_and_scope():
    review = AuthoredReview(
        "Review", "Owner", (), "Wait", "Pending", (), "Check the inputs"
    )
    view = ReportView(
        "Comparison",
        "captured",
        "insufficient_evidence",
        "Incomplete inputs",
        (),
        (),
        review=review,
        owner_facts=(("Intended use", "Internal only"),),
    )
    empty = brief(view, digest="sha256:abc", html=True)
    assert "No metric results supplied." in empty
    assert "Internal only" in empty and "More evidence needed" in empty
    assert "Policy satisfied" not in empty

    incomplete = metric(
        decision="insufficient_evidence",
        checks=(),
        interval=None,
        explanation="Missing <reference> for this pair",
        count="0",
        baseline="Unavailable",
        candidate="Unavailable",
        change="Unavailable",
    )
    full = brief(
        replace(view, metrics=(incomplete,)),
        digest="sha256:abc",
        html=True,
        full=True,
    )
    assert "Missing &lt;reference&gt; for this pair" in full
    assert "No individual checks supplied." in full
    assert "No change range is available" in full
    assert "Policy satisfied" not in full


@pytest.mark.parametrize(
    ("lost", "gained", "expected"),
    [
        (9, 13, "4 more matches."),
        (2, 1, "1 fewer match."),
        (2, 2, "The match count held steady."),
    ],
)
def test_describe_observed_turnover_without_claiming_improvement(
    lost, gained, expected
):
    from invarlock.report_presentation import MatchChanges
    from invarlock.report_reading import observation

    value = metric(
        scores=ScoreView("accuracy", 0.05, (20 + gained - lost) / 400, "higher"),
        interval=IntervalView(
            -1.444,
            3.526,
            (gained - lost) / 4,
            -2,
            "Paired interval",
            "pp",
            "minimum",
            0,
        ),
        checks=(CheckView("Allowed change", "-1.444", ">= -2", True),),
        match_changes=MatchChanges(lost, gained),
    )
    assert observation(value) == expected
    assert observation(replace(value, checks=())) == ""
    assert observation(replace(value, scores=None)) == ""
    assert (
        observation(replace(value, scores=ScoreView("rubric", 0.5, 0.7, "higher")))
        == ""
    )
    assert (
        observation(replace(value, scores=ScoreView("accuracy", 0.5, None, "higher")))
        == ""
    )


@pytest.mark.parametrize(
    ("estimate", "expected"),
    [
        (1.08, "Prediction loss rose 8%."),
        (0.95, "Prediction loss fell 5%."),
        (1, "No change in measured loss."),
        (-1, ""),
    ],
)
def test_loss_reading_requires_a_relative_scale(estimate, expected):
    from invarlock.report_reading import observation

    interval = IntervalView(
        0.92, 1.09, estimate, 1.05, "Resampling interval", "ratio", "maximum", 1
    )
    value = metric(
        scores=ScoreView("loss", 0.5, 0.5 * estimate, "lower"),
        interval=interval,
        checks=(CheckView("Maximum NLL ratio", "1.09", "<= 1.05", False),),
    )
    assert observation(value) == expected
    assert observation(replace(value, interval=replace(interval, neutral=None))) == ""


@pytest.mark.parametrize(
    ("estimate", "expected"),
    [
        (1, "Accuracy rose 1 pp."),
        (-0.3, "Accuracy fell 0.3 pp."),
        (0, "No change in measured accuracy."),
    ],
)
def test_accuracy_headline_never_infers_match_totals_from_displayed_percentages(
    estimate, expected
):
    from invarlock.report_reading import observation

    value = metric(
        scores=ScoreView("accuracy", 0.05, 0.05 + estimate / 100, "higher"),
        interval=IntervalView(
            -1.44, 3.53, estimate, -2, "Paired interval", "pp", "minimum", 0
        ),
        checks=(CheckView("Allowed change", "-1.44", ">= -2", True),),
    )
    assert observation(value) == expected
