"""Check case overlap on retained, direction-aware observations."""

from __future__ import annotations

import json
from dataclasses import replace

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from typer.testing import CliRunner

from invarlock.cli.app import app
from invarlock.evidence_reporting import render_evidence
from invarlock.report_analysis import Case
from invarlock.report_insights import CaseReview
from invarlock.report_presentation import MetricView
from tests._evaluation_support import build_pack, example_project, write_snapshot


def test_report_distinguishes_tradeoffs_and_shared_losses(tmp_path):
    a, b, policy = example_project("judge")
    # Quality is higher-is-better, latency is lower-is-better. Slice results
    # overlap the overall rows and the loss-first sort differs by metric.
    for i, row in enumerate(b["records"]):
        row["scores"].update(
            quality=0.65 if i < 6 else 1.0,
            latency_ms=100 if i < 3 else 140 if i < 7 else 120,
        )
    pack = tmp_path / "evidence"
    write_snapshot(pack, build_pack(a, b, policy, key=Ed25519PrivateKey.generate()))
    report = render_evidence(pack, case_ids=("case-2",))
    (comparison,) = report.insights["case_comparisons"]
    assert comparison["kind"] == "metrics"
    assert comparison["record_count"] == 40
    assert comparison["excluded"] == 0
    assert comparison["groups"] == {
        "Opposite directions": ["case-0", "case-1", "case-2", "case-6"],
        "Multiple declines": ["case-3", "case-4", "case-5"],
    }
    html, data = tmp_path / "report.html", tmp_path / "insights.json"
    result = CliRunner().invoke(
        app,
        ["report", str(pack), "--html", str(html), "--insights", str(data)],
        terminal_width=160,
    )
    assert result.exit_code == 0, result.output
    for output in (report.text, result.output, html.read_text()):
        text = " ".join(output.split())
        assert "4 of 40 cases improved on one metric and declined on another" in text
        assert "3 declined on multiple metrics" in text
        assert "Synthetic judge case" not in text
    assert json.loads(data.read_bytes())["case_comparisons"] == [comparison]
    assert html.read_text().count("Opposite directions") >= 3
    assert "case_comparisons" not in json.loads(report.as_json())


def _metric(name, *rows):
    return MetricView(
        name,
        "overall",
        "pass",
        "",
        "",
        "",
        "",
        "",
        measurement_key=name,
        cases=CaseReview("", len(rows), rows[:1], retained=rows),
    )


def test_complete_cases_only_no_duplicate_scores_or_slice_recounting():
    from invarlock.report_comparisons import metric_comparison

    decline = Case("z", "Regressed", "1", "0", delta=-1)
    gain = Case("z", "Gained", "0", "1", delta=1)
    other = decline._replace(key="a")
    first = _metric("first", decline, other)
    second = _metric("second", other._replace(outcome="Missing", delta=None), gain)
    comparison = metric_comparison((first, second))
    assert comparison.record_count == 1
    assert comparison.excluded == 1
    assert "1 of 1 case" in comparison.summary
    assert dict(comparison.groups)["Opposite directions"] == ("z",)
    assert "1 excluded" in comparison.note
    assert metric_comparison((first, replace(first, name="alias"))) is None
    assert metric_comparison((first, replace(second, scope="other"))) is None
    assert metric_comparison((first, _metric("bad", gain, gain))) is None
    assert metric_comparison((first, _metric("empty"))) is None
    assert metric_comparison((first, _metric("other", other._replace(key="x")))) is None
    assert (
        metric_comparison((first, _metric("unscored", Case("z", "Changed", "", ""))))
        is None
    )
    steady = gain._replace(outcome="Both missed", delta=0)
    assert metric_comparison((first, _metric("steady", steady))) is None


def test_two_declines_and_one_improvement_share_one_case_without_counting_aliases():
    from invarlock.report_comparisons import metric_comparison
    from invarlock.report_presentation import ScoreView

    decline = Case("k", "Lost", "match", "miss", delta=-1)
    gain = Case("k", "Improved", "0", "1", delta=1)
    deterministic = _metric("exact", decline)
    second = replace(_metric("token", decline), scoring_key=("normalized_match", "{}"))
    judge = replace(
        _metric("Judge", gain),
        scores=ScoreView("rubric", 0, 1, "higher"),
        scope="Fixed benchmark",
    )
    scoring_alias = replace(second, name="same again", measurement_key="")
    assert metric_comparison((second, scoring_alias)) is None
    result = metric_comparison((deterministic, second, scoring_alias, judge))
    assert result.metrics == ("exact", "token", "Judge")
    assert result.record_count == 1
    assert "Groups can overlap." in result.note
    assert dict(result.groups) == {
        "Opposite directions": ("k",),
        "Multiple declines": ("k",),
    }
    shared = metric_comparison((deterministic, second))
    assert shared.summary == "1 of 1 case declined on multiple metrics."


def test_handoff_preserves_the_same_case_diagnostics(tmp_path):
    from invarlock.client_review import build_client_review
    from tests.reporting.handoff import context
    from tests.reporting.test_case_diagnostics import changed_pack

    pack, handoff = tmp_path / "pack", tmp_path / "handoff"
    write_snapshot(pack, changed_pack())
    summary = render_evidence(pack).insights["case_comparisons"][0]["summary"]
    build_client_review(pack, context_path=context(tmp_path), output=handoff)
    for output in ("technical-report.html", "review.html", "review.md"):
        assert summary in (handoff / output).read_text()


def test_ambiguous_scoring_direction_does_not_depend_on_policy_order(tmp_path):
    a, b, policy = example_project("judge")
    quality, latency = policy["metrics"]
    inverted = dict(quality, name="error", direction="lower")
    policy["slices"] = []
    b["records"][0]["scores"].update(quality=0.88, latency_ms=121)
    b["records"][1]["scores"].update(quality=0.92, latency_ms=119)
    for i, metrics in enumerate(
        ((quality, inverted, latency), (inverted, quality, latency))
    ):
        policy["metrics"] = list(metrics)
        pack = tmp_path / str(i)
        write_snapshot(pack, build_pack(a, b, policy))
        report = render_evidence(pack)
        assert "case_comparisons" not in report.insights
        assert len(report.insights["metrics"]) == 3


def test_only_participating_metric_filters_include_comparisons():
    from invarlock.report_data import bind_report
    from invarlock.report_links import filters
    from invarlock.report_presentation import ReportView

    first = _metric("exact", Case("x", "Lost", "match", "miss", delta=-1))
    second = _metric("other", Case("x", "Improved", "0", "1", delta=1))
    output = _metric("text", Case("x", "Changed", "—", "—"))
    view = bind_report(
        ReportView("T", "F", "pass", "", (first, second, output), ()), "D", ()
    )
    first, second, output = view.metrics
    assert filters(first.cases, view)["Opposite directions"] == (0,)
    assert filters(second.cases, view)["Opposite directions"] == (0,)
    assert "Opposite directions" not in filters(output.cases, view)
