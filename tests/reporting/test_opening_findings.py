"""Other observations must not displace a current comparison's case links."""

import re
from dataclasses import replace
from io import StringIO

import pytest
from rich.console import Console
from typer.testing import CliRunner

from invarlock.cli.app import app
from invarlock.cli.report_summary import print_summary
from invarlock.client_review_presentation import brief
from invarlock.evidence_reporting import render_evidence
from invarlock.report_cases import _literal_cases
from invarlock.report_data import bind_report
from invarlock.report_insights import review_cases, scored_case
from invarlock.report_outputs import OutputDiff
from invarlock.report_presentation import (
    MatchChanges,
    MetricView,
    ReportView,
    ScoreView,
    render_html,
)
from tests.reporting.handoff import pending_review
from tests.reporting.test_judge_rating_changes import A, B, _review
from tests.reporting.test_report_trajectory import GGUF, HARNESS, INSPECT
from tests.reporting.test_review_followup import index


def _opening(html):
    hero = html.split('<h2 id="decision">', 1)[1]
    return hero.partition('<aside class="assurance"')[0]


def _cli(view):
    output = StringIO()
    print_summary(Console(file=output, width=160), view)
    return output.getvalue()


def _check_cli(text, details):
    text = " ".join(text.split())
    before, step, _ = text.partition("Next step:")
    assert step and before.startswith("Recorded policy result")
    for detail in details:
        assert detail in before and text.count(detail) == 1


@pytest.mark.parametrize(
    "current, prior, recurring",
    [
        (GGUF, "11 of 37 earlier losses recovered", "2 of 10 regressions"),
        (HARNESS, "Count these cases once", "13 of 37 regressions"),
    ],
)
def test_earlier_pack_preserves_current_diagnostic_and_case_link(
    tmp_path, current, prior, recurring
):
    html = tmp_path / "current.html"
    render_evidence(current, html_path=html)
    original = _opening(html.read_text())
    link = re.search(r"<a [^>]*Recurring answer[^>]*>Inspect cases</a>", original)
    assert link and recurring in original
    compared = tmp_path / "compared.html"
    result = CliRunner().invoke(
        app,
        [
            "report",
            str(current),
            "--compare-with",
            str(INSPECT),
            "--html",
            str(compared),
        ],
    )
    assert result.exit_code == 0, result.output
    page = compared.read_text()
    opening = _opening(page)
    for detail in (prior, recurring, link.group()):
        assert opening.count(detail) == 1
    _, original_groups, _ = index(html.read_text())
    _, compared_groups, _ = index(page)
    assert compared_groups[: len(original_groups)] == original_groups
    _check_cli(result.output, (prior, recurring))


def test_judge_keeps_recurring_answer_and_mixed_metric_findings_in_opening():
    review = _review(
        dict.fromkeys("abc", ([1, 1], [0, 0])),
        {"a": (A, B), "b": (B, A), "c": (B, A)},
        outputs=dict.fromkeys("bc", OutputDiff("Answer 2", "Answer 1", ())),
    )
    judge = MetricView(
        "Judge",
        "overall",
        "pass",
        "1",
        "0",
        "-1",
        "3",
        "",
        cases=review,
        scores=ScoreView("rubric", 1, 0, "higher"),
    )
    other = MetricView(
        "Quality",
        "overall",
        "pass",
        "0",
        "1",
        "+1",
        "3",
        "",
        cases=review_cases([scored_case(key, 0, 1, True) for key in "abc"]),
    )
    view = bind_report(
        ReportView("Review", "Combined", "pass", "Summary", (judge, other), ()), "x", ()
    )
    leads = (
        review.rating_summary,
        review.transitions[0],
        view.case_comparisons[0].summary,
    )
    technical = _opening(render_html(view))
    client = brief(pending_review(view), digest="x", html=True).split("<article>", 1)[0]
    for detail in leads:
        assert technical.count(detail) == client.count(detail) == 1
    assert "Inspect lower ratings" in technical and "Inspect cases" in technical
    assert 'href="#case-review"' in technical

    links = re.findall(r'href="(#cases-1\?g=\d+)"', technical)
    assert len(set(links)) == 2
    for link in links:
        assert f'href="technical-report.html{link}"' in client
    _check_cli(_cli(view), leads)


def test_judge_preserves_scoring_sensitivity_with_one_targeted_link():
    rows, notes, highlight = _literal_cases(
        {"a": ("a", "a", "a."), "b": ("a", "z", "a!"), "c": ("b", "b", "b")},
        MatchChanges(1, 0, both_matched=1, both_missed=1),
    )
    cases = review_cases(rows, notes=notes, highlight=highlight)
    quality = MetricView(
        "Quality", "overall", "pass", "2", "1", "-1", "3", "", cases=cases
    )
    single = ReportView("Test", "Single", "pass", "Summary", (quality,), ())
    link = re.search(
        r"<a [^>]*Trailing punctuation[^>]*>Inspect cases</a>",
        _opening(render_html(single)),
    )
    assert link and highlight
    ratings = _review(
        dict.fromkeys("abc", ([1, 1], [0, 0])), dict.fromkeys("abc", (A, B))
    )
    judge = replace(quality, name="Judge", cases=ratings)
    combined = bind_report(replace(single, metrics=(quality, judge)), "x", ())
    assert combined.case_comparisons
    opening = _opening(render_html(combined))
    assert opening.count(link.group()) == 1
    assert opening.count(highlight) == opening.count(ratings.rating_summary) == 1
    _check_cli(_cli(combined), (highlight, ratings.rating_summary))


def test_cli_omits_only_the_group_already_shown_in_the_opening():
    rows = [scored_case(str(i), 1, int(i >= 3), True) for i in range(10)]
    metadata = {
        str(i): {
            "category": "short" if i < 4 else "long",
            "topic": "x" if i < 5 else "y",
        }
        for i in range(10)
    }
    cases = review_cases(rows, metadata=metadata)
    metric = MetricView(
        "Quality", "overall", "pass", "1", "0.7", "-0.3", "10", "", cases=cases
    )
    view = ReportView("Test", "Single", "pass", "Summary", (metric,), ())
    first, second = cases.concentrations
    text = _cli(view)
    _check_cli(text, (first.description,))
    assert second.description in text
