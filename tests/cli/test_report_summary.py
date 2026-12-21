"""Keep recorded outcomes, independent trust and release decisions distinct."""

from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from invarlock.cli import app
from invarlock.cli.evaluation_output import print_captured_metrics
from invarlock.cli.report_summary import print_summary
from invarlock.report_insights import CaseReview, Concentration
from invarlock.report_presentation import CaseComparison, MetricView, ReportView

PACK = (
    Path(__file__).resolve().parents[2] / "examples/acceptance-handoff/golden/evidence"
)


def test_report_opens_with_policy_and_keeps_the_complete_file(tmp_path):
    md = tmp_path / "report.md"
    result = CliRunner().invoke(app, ["report", str(PACK), "--markdown", str(md)])
    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("Recorded policy result: Policy satisfied")
    assert "InvarLock comparison report" in result.stdout
    assert "release approval" in result.stdout
    lead = "Both scored 50 out of 50."
    assert result.stdout.index(lead) < result.stdout.index("Inside limit")
    assert md.read_text().index(lead) < md.read_text().index("Inside limit")
    assert "Next step" in result.stdout
    assert "--explain" in result.stdout
    assert "Evidence identities" not in result.stdout
    assert "Evidence identities" in md.read_text()


def test_verify_without_anchors_suggests_independent_inputs():
    result = CliRunner().invoke(app, ["verify", str(PACK)])
    assert result.exit_code == 2
    assert "independent policy is required" in result.stdout
    assert "--trust-profile" in result.stdout and "--policy" in result.stdout
    assert "PASS" not in result.stdout


def test_summary_prioritizes_unresolved_results_and_neutralizes_controls():
    out = StringIO()
    scores = tuple(
        MetricView("Accuracy", "overall", state, "1", "1", "0", "1", "review")
        for state in ("pass", "fail")
    )
    view = ReportView(
        "Title",
        "Family",
        "fail",
        "Summary\nPASS\x1b[32m",
        scores,
        (),
        decision_scope="Component checks only",
    )
    print_summary(Console(file=out, width=80), view)
    text = out.getvalue()
    assert text.index("2. Accuracy") < text.index("1. Accuracy")
    assert r"Summary\u000aPASS\u001b[32m" in text
    assert "Component checks only" in text


def test_terminal_shows_the_comparison_once_and_keeps_the_reason_on_failure():
    source = (
        PACK.parents[2] / "captured-results/references/mistral-7b-likelihood/evidence"
    )
    for pack, explanation, detail in (
        (PACK, "Inside limit", "matched the expected answer"),
        (source, "Lower NLL is better", "Across 400 usable pairs"),
    ):
        result = CliRunner().invoke(app, ["report", str(pack)])
        assert result.exit_code == 0, result.output
        output = " ".join(result.stdout.split())
        assert detail not in output
        assert explanation in output
        assert output.index("Next step") < output.index("Evidence signer")
        assert "95%" in output and "Candidate" in output
        full = CliRunner().invoke(app, ["report", str(pack), "--explain"])
        assert full.exit_code == 0, full.output
        assert detail in " ".join(full.stdout.split())


def test_summary_selects_linked_change_counts_by_path_in_display_order():
    linked = CaseComparison(
        "linked",
        "Earlier and current exact matches",
        "Earlier losses recovered.",
        "Keep each decision separate.",
        5,
        groups=(
            ("New gain", ()),
            ("Matched throughout", ("a",)),
            ("Earlier gain persisted", ("b", "c")),
            ("New loss", ("d",)),
            ("Earlier gain reversed", ("e",)),
        ),
        previous_digest="earlier",
    )
    view = ReportView(
        "Title", "Family", "pass", "Summary", (), (), case_comparisons=(linked,)
    )
    out = StringIO()
    print_summary(Console(file=out, width=120), view)
    assert (
        "Earlier gain reversed 1 · Earlier gain persisted 2 · New loss 1 · New gain 0"
        in out.getvalue()
    )
    assert "Matched throughout" not in out.getvalue()


def test_narrow_terminal_keeps_each_label_with_its_score():
    metric = MetricView("Quality", "all", "pass", "80%", "88%", "+8 pp", "50", "OK")
    view = ReportView("Title", "Family", "pass", "Summary", (metric,), ())
    out = StringIO()
    print_summary(Console(file=out, width=32), view)
    assert "Baseline 80%\nCandidate 88%\nChange +8 pp" in out.getvalue()


@pytest.mark.parametrize(
    "lost,total,short,opening",
    [
        (2, 4001, "0.05%", "0.05%"),
        (2000, 2001, "99.95%", "99.95%"),
        (2001, 2001, "100.0%", "100.00%"),
    ],
)
@pytest.mark.parametrize(
    "highlight", ["", "Ignoring trailing punctuation reverses the observed change."]
)
def test_summary_reserves_group_rate_endpoints_for_exact_counts(
    lost, total, short, opening, highlight
):
    group = Concentration("category=A", lost, 0, total, (), "Largest net loss")
    review = CaseReview(
        "Cases",
        2 * total,
        (),
        concentrations=(group,),
        overall_rate=lost / (2 * total),
        highlight=highlight,
    )
    metric = MetricView(
        "Quality", "all", "pass", "1", "1", "0", str(review.total), "OK", cases=review
    )
    view = ReportView("Title", "Family", "pass", "Summary", (metric,), ())
    out = StringIO()
    print_summary(Console(file=out, width=160), view)
    text = out.getvalue()
    assert text.count(group.description) == 1
    before, _, after = text.partition("Next step:")
    if highlight:
        assert f"{group.description} ({short})" in after
    else:
        assert f"{group.description} ({opening} vs " in before


def test_captured_terminal_sorts_unresolved_first_without_mutating_records():
    out = StringIO()
    metrics = tuple(
        {
            "name": name,
            "slice": "overall",
            "decision": decision,
            "usable_count": 10,
            "missing_count": 0,
            "reasons": [],
        }
        for name, decision in (
            ("Steady", "pass"),
            ("Adverse", "regression"),
            ("Sparse", "insufficient_evidence"),
        )
    )
    print_captured_metrics(Console(file=out, width=80, color_system=None), metrics)
    result = out.getvalue()
    assert result.index("Adverse") < result.index("Sparse") < result.index("Steady")
    assert metrics[0]["name"] == "Steady"
