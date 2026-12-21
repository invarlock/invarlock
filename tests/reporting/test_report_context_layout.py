"""Comparison context remains visible and safe across shared report formats."""

from itertools import product

import pytest

from invarlock.report_presentation import ReportView, render_html, render_markdown


@pytest.mark.parametrize(
    "subjects,context,changes", list(product((False, True), repeat=3))
)
def test_context_layout_is_optional_and_precedes_results(subjects, context, changes):
    view = ReportView(
        title="Comparison",
        family="Captured results",
        decision="fail",
        summary="A recorded regression.",
        metrics=(),
        assurance=(("Replay", "Not performed"),),
        subjects=(("Baseline", "model-a"),) if subjects else (),
        context=(("Task", "routing"),) if context else (),
        changes=("System instruction added.",) if changes else (),
    )
    from invarlock.report_presentation import decision_reading

    for render in (render_html, render_markdown):
        output = render(view)
        assert decision_reading(view.decision) in output
        assert ("What was compared" in output) == any((subjects, context, changes))
        assert ("Recorded changes" in output) == changes
        if subjects:
            assert "model-a" in output
            if render is render_markdown:
                assert output.index("Recorded policy result") < output.index(
                    "What was checked"
                )
                assert output.index("Not performed") < output.index("model-a")
        if context:
            assert "routing" in output
        if changes:
            assert "System instruction added." in output
        if any((subjects, context, changes)):
            comparison_heading = (
                "What was compared</h2>"
                if render is render_html
                else "## What was compared"
            )
            assert output.index("What was checked") < output.index(comparison_heading)
            assert output.index("Scope and limitations") < output.index(
                comparison_heading
            )
            assert output.index("Next decision") < output.index(comparison_heading)


def test_untrusted_context_is_escaped_in_both_formats():
    unsafe = '<script>alert("x")</script> [click](https://example.org)'
    view = ReportView(
        title="Comparison",
        family="Native",
        decision="pass",
        summary="Result",
        metrics=(),
        assurance=(),
        subjects=((unsafe, unsafe),),
        context=((unsafe, unsafe),),
        changes=(unsafe,),
    )
    for render in (render_html, render_markdown):
        output = render(view)
        assert "<script>" not in output
        assert "&lt;script&gt;" in output
    assert "[click](https://example.org)" not in render_markdown(view)


@pytest.mark.parametrize("target", ["../brief.html", "https://example.org/brief.html"])
def test_handoff_links_must_stay_in_the_local_package(target):
    view = ReportView(
        "Comparison",
        "Captured",
        "pass",
        "Result",
        (),
        (),
        handoff_links=(("Review", "review.html"), ("Brief", target)),
    )
    for render in (render_html, render_markdown):
        with pytest.raises(
            ValueError, match="handoff links must name local package files"
        ):
            render(view)


@pytest.mark.parametrize("control", ["\x1b[2J\x1b[H", "\x9b2J", "\x00", "\x07", "\r"])
def test_context_cannot_emit_terminal_controls(control):
    from io import StringIO

    from rich.console import Console
    from rich.markdown import Markdown

    view = ReportView(
        title="Comparison",
        family="Captured",
        decision="fail",
        summary="Result",
        metrics=(),
        assurance=(),
        context=(("Model", "safe" + control + "FAKE_PASS"),),
    )
    markdown = render_markdown(view)
    stream = StringIO()
    Console(file=stream, force_terminal=False).print(Markdown(markdown))
    for output in (render_html(view), markdown, stream.getvalue()):
        assert control not in output
    assert "FAKE_PASS" in stream.getvalue()


def test_expanded_json_cannot_emit_terminal_controls():
    control = "\x9b2J"
    view = ReportView(
        title="Comparison",
        family="Captured",
        decision="fail",
        summary="Result",
        metrics=(),
        assurance=(),
        technical={"metric": "safe" + control + "FAKE_PASS"},
    )
    markdown = render_markdown(view, include_details=True)
    assert control not in markdown
    assert "safe\\u009b2JFAKE_PASS" in markdown


@pytest.mark.parametrize(
    "outcome", ["pass", "regression", "insufficient_evidence", "unknown"]
)
def test_standalone_opening_prioritizes_outcome_and_assurance_over_empty_context(
    outcome,
):
    from invarlock.report_presentation import MetricView, decision_label

    view = ReportView(
        "Comparison",
        "Captured",
        outcome,
        "Saved summary",
        (MetricView("Quality", "All", outcome, "1", "1", "0", "1", "Reason"),),
        (("Inventory", "Checked locally"), ("Recipient verification", "Not performed")),
        subjects=(("Baseline", "Model A"),),
    )
    html = render_html(view)
    assert html.index('id="decision">' + decision_label(outcome)) < html.index(
        "What was checked"
    )
    assert (
        html.index("Not performed") < html.index("Model A") < html.index("Not supplied")
    )
    for target in ("review-context", "results-and-requirements"):
        assert f'href="#{target}"' in html
        assert html.count(f'id="{target}"') == 1
    assert html.index("Not performed") < html.index("Checked locally")


def test_opening_exposes_scores_and_limits_before_optional_explanation(tmp_path):
    from pathlib import Path

    from invarlock.evidence_reporting import render_evidence

    output = tmp_path / "review.html"
    pack = (
        Path(__file__).resolve().parents[2]
        / "examples/acceptance-handoff/golden/evidence"
    )
    render_evidence(pack, html_path=output)
    html = output.read_text()
    start = html.index('<dl class="scores-at-a-glance">')
    end = html.index('<details class="decision-notes">')
    for label in ("Baseline", "Candidate", "Change", "Lower bound", "Inside limit"):
        assert label in html[start:end]
    assert "What was checked" in html[end:]
    assert html.count('<figure class="boundary ') == 1
    assert html.index("Both scored 50 out of 50.") < start
    assert "This alone does not establish" not in html
    assert "Recipient" in html or "recipient" in html
    assert "release" in html[:start]


@pytest.mark.parametrize("appendix", [False, True])
def test_only_passed_checks_are_folded_and_all_values_remain_available(appendix):
    from invarlock.report_presentation import CheckView, MetricView

    checks = (
        CheckView("Pair count", "50", ">= 40", True),
        CheckView("Quality", "81%", ">= 90%", False),
        CheckView("Missing result", "Unknown", "Known", None),
    )
    metric = MetricView(
        "Quality",
        "overall",
        "fail",
        "90%",
        "81%",
        "-9 pp",
        "50",
        "Too low",
        checks=checks,
    )
    view = ReportView(
        "Comparison",
        "Captured",
        "fail",
        "Check the scores",
        (metric,),
        (),
        handoff_links=(("Brief", "brief.html"),) if appendix else (),
    )
    html = render_html(view)
    visible, passed = html.split('<details class="passed-checks">')
    assert "Quality</th>" in visible and "Missing result</th>" in visible
    assert "Pair count</th>" not in visible
    assert "<summary>Passed checks (1)</summary>" in passed
    assert "Pair count</th>" in passed.split("</details>")[0]
    assert html.count('id="decision-checks"') == int(appendix)
    if appendix:
        assert "1 of 3 checks passed · 1 failed · 1 unavailable" in visible
        assert visible.index("1 unavailable") < visible.index('href="#decision-checks"')


def test_appendix_without_checks_omits_the_count_and_jump():
    from tests.reporting._support_review import metric

    view = ReportView(
        "Comparison",
        "Captured",
        "pass",
        "Recorded result",
        (metric(),),
        (),
        handoff_links=(("Brief", "brief.html"),),
    )
    html = render_html(view)
    assert 'class="check-overview"' not in html
    assert 'href="#decision-checks"' not in html
    for output in (html, render_markdown(view)):
        assert "Decision check details were not supplied" in output


def test_only_a_fully_explained_change_failure_can_fold_its_score_narrative():
    from dataclasses import replace

    from invarlock.report_presentation import CheckView, IntervalView, MetricView

    change = CheckView("Allowed change", "-4 pp", ">= -2 pp", False, reason_id="change")
    metric = MetricView(
        "Accuracy",
        "overall",
        "regression",
        "90%",
        "87%",
        "-3 pp",
        "50",
        "The change exceeds the limit.",
        checks=(change,),
        interval=IntervalView(-4, -2.5, -3, -2, "95% CI", "pp", "minimum", 0),
    )
    view = ReportView(
        "Report", "Captured", "regression", "Full numeric explanation", (metric,), ()
    )
    html = render_html(view)
    lead, disclosure = html.split('<details class="decision-notes">')
    assert "Outside limit" in lead and metric.explanation in lead
    assert "Review action" in lead
    assert view.summary in disclosure.split("</details>")[0]
    for other in (
        replace(metric, interval=None),
        replace(metric, required=False),
        replace(metric, checks=(change, CheckView("Floor", "87%", "90%", False))),
        replace(metric, checks=(change, CheckView("Missing", "?", "Yes", None))),
    ):
        expanded = render_html(replace(view, metrics=(other,)))
        assert '<details class="decision-notes">' not in expanded
        assert view.summary in expanded
