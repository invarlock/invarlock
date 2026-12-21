"""Read-only case investigations from complete evidence to a targeted retest."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from invarlock.cli.app import app
from invarlock.engine import render_evidence
from invarlock.evaluation_records.templates import example_project
from invarlock.evidence_reporting import EvidenceReportError
from tests._evaluation_support import build_pack, write_snapshot

ROOT = Path(__file__).parents[2]
HOSTED = ROOT / "examples/hosted-service/references/mistral-7b-http/evidence"
NATIVE = ROOT / "examples/acceptance-handoff/golden/evidence"


def test_setup_has_actionable_default_outcomes(tmp_path):
    runner = CliRunner()
    root = tmp_path / "demo"
    assert runner.invoke(app, ["evaluate", "--init", str(root)]).exit_code == 0
    evaluation = runner.invoke(
        app, ["evaluate", str(root / "request.yaml"), "--unsigned"]
    )
    assert evaluation.exit_code == 0, evaluation.output
    evidence = root / "artifacts/evidence"
    verify = runner.invoke(app, ["verify", str(evidence)])
    assert verify.exit_code == 2
    assert "unsigned" in verify.stdout.splitlines()[0].lower()
    assert (
        "invarlock report" in verify.stdout and "--trust-profile" not in verify.stdout
    )
    output = runner.invoke(app, ["report", str(evidence)])
    assert output.exit_code == 0
    assert "regressed" in output.stdout and "improved" in output.stdout
    assert "Regression test shortlist" in output.stdout and "Latency" in output.stdout
    assert "category=exception" in output.stdout


@pytest.mark.parametrize("kind", ["classification", "extraction"])
def test_reconciled_cases_and_binding(kind, tmp_path):
    a, b, p = example_project(kind)
    for r in b["records"][:4]:
        r["output"] = (
            "unexpected secret"
            if kind == "classification"
            else {"amount": -1, "currency": "USD"}
        )
    root = tmp_path / "pack"
    write_snapshot(root, build_pack(a, b, p))
    base = render_evidence(root)
    output = tmp_path / "data.json"
    review = render_evidence(root, insights_path=output, case_ids=("case-2",))
    data = json.loads(output.read_text())
    assert data == review.insights == base.insights
    assert data["evidence_digest"] == review.pack_manifest_digest
    assert data["decision"] == ("regression" if kind == "classification" else "pass")
    assert data["metrics"][0]["counts"]["Regressed"] == 4
    assert {c["id"] for c in data["retest"]} == {f"case-{i}" for i in range(4)}
    assert "unexpected secret" not in output.read_text()
    assert "Selected cases" in review.text and "case-2" in review.text
    with pytest.raises(EvidenceReportError, match="already exists"):
        render_evidence(root, insights_path=output)
    with pytest.raises(EvidenceReportError, match="outside"):
        render_evidence(root, insights_path=root / "invalid.json")
    collision = tmp_path / "collision"
    with pytest.raises(EvidenceReportError):
        render_evidence(root, html_path=collision, insights_path=collision)
    assert not collision.exists()


def test_identity_and_export_are_in_default_review(tmp_path):
    runner = CliRunner()
    page = tmp_path / "report.html"
    info = tmp_path / "findings.json"
    output = runner.invoke(
        app, ["report", str(HOSTED), "--html", str(page), "--insights", str(info)]
    )
    assert output.exit_code == 0, output.output
    text = page.read_text()
    assert "Mistral-7B-Instruct" in text.split('id="decision"')[0]
    assert "Mistral-7B-Instruct" in output.stdout
    assert "Download retest" in text and "Download cases" in text
    assert "ultrasound" not in info.read_text()
    assert len(json.loads(info.read_text())["retest"]) == 5


def test_select_case_beyond_preview_and_keep_full_results(tmp_path):
    first = render_evidence(NATIVE)
    last = first.insights["metrics"][0]["cases"][-1]["id"]
    page = tmp_path / "report.html"
    result = render_evidence(NATIVE, case_ids=(last,), html_path=page)
    assert "Selected cases" in page.read_text() and last in result.text
    assert first.insights == result.insights
    for values in [(last, last), ("absent",), ("x",) * 51]:
        with pytest.raises(EvidenceReportError):
            render_evidence(NATIVE, case_ids=values)


@pytest.mark.parametrize(
    ("kind", "config", "reference", "wrong"),
    [
        ("token_f1", None, "small red boat", "red boat"),
        ("json_exact", {}, {"name": "sample"}, {"name": "other"}),
        ("numeric_tolerance", {"absolute": 0.2}, 3, 4),
    ],
)
def test_builtin_case_direction_requires_both_aggregates(
    kind, config, reference, wrong
):
    from invarlock.report_cases import _reconciled
    from tests._evaluation_support import pack_json

    a, b, p = example_project("classification")
    spec = p["metrics"][0]
    spec["kind"] = kind
    if config is not None:
        spec["configuration"] = config
    for run in (a, b):
        for r in run["records"]:
            r.update(expected=reference, output=reference)
    b["records"][0]["output"] = wrong
    pack = build_pack(a, b, p)
    result = pack_json(pack, "report")["metrics"][0]
    left, right = ({r["id"]: r for r in side["records"]} for side in (a, b))
    rows = _reconciled(spec, result, left, right)
    assert rows and rows[0].outcome == "Regressed" and rows[1].outcome == "Unchanged"
    for invalid in (
        {"baseline_mean": 0},
        {"subject_mean": 0},
        {"aggregation": "median"},
        {"missing_ids": ["case-0"]},
        {"scoring_assurance": "recorded"},
    ):
        assert _reconciled(spec, {**result, **invalid}, left, right) is None
    if kind == "token_f1":
        assert (
            _reconciled(
                {**spec, "configuration": {"unicode_version": "0.0.0"}},
                result,
                left,
                right,
            )
            is None
        )
    for change in ({"input": "different"}, {"expected": "other"}, {"error": "failed"}):
        assert (
            _reconciled(
                spec, result, left, {**right, "case-0": {**right["case-0"], **change}}
            )
            is None
        )


def test_full_population_survives_large_index_selection():
    from invarlock.report_data import bind_report, insights, selected_cases
    from invarlock.report_insights import review_cases, scored_case
    from invarlock.report_presentation import MetricView, ReportView

    rows = [
        scored_case(f"item-{i:05}", 1, 0 if i < 3 else 1, True) for i in range(5002)
    ]
    cases = review_cases(rows)
    metric = MetricView("M", "overall", "pass", "1", "1", "0", "5002", "", cases=cases)
    view = bind_report(
        ReportView("T", "F", "pass", "", (metric,), ()), "digest", ("item-05001",)
    )
    assert len(cases.cases) == 5000 and cases.cases[-1].key == "item-04999"
    assert selected_cases(view)[0][1].key == "item-05001"
    all_rows = insights(view)["metrics"][0]
    assert all_rows["counts"] == {"Regressed": 3, "Unchanged": 4999}
    assert (
        len(all_rows["cases"]) == 5002 and all_rows["cases"][-1]["id"] == "item-05001"
    )


def test_selected_cases_follow_requested_order_within_each_metric():
    from invarlock.report_data import bind_report, selected_cases
    from invarlock.report_insights import review_cases, scored_case
    from invarlock.report_presentation import MetricView, ReportView

    def metric(name, keys):
        rows = [scored_case(key, 1, 1, True) for key in keys]
        return MetricView(
            name, "overall", "pass", "1", "1", "0", "3", "", cases=review_cases(rows)
        )

    metrics = (
        MetricView("Summary", "overall", "pass", "1", "1", "0", "8", ""),
        metric("Alpha", ["a", "b", "shared"]),
        metric("Unrelated", ["x", "y", "z"]),
        metric("Beta", ["c", "d", "shared"]),
    )
    view = ReportView("T", "F", "pass", "", metrics, ())
    bound = bind_report(view, "digest", ("d", "shared", "a"))
    assert [(name, row.key) for name, row in selected_cases(bound)] == [
        ("Alpha", "shared"),
        ("Alpha", "a"),
        ("Beta", "d"),
        ("Beta", "shared"),
    ]
    with pytest.raises(ValueError, match="unavailable"):
        bind_report(view, "digest", ("a", "missing", "d"))


def test_precision_and_common_sources_are_descriptive():
    from invarlock.report_analysis import (
        precision_hint,
        rate_range,
        source_findings,
    )
    from invarlock.report_insights import scored_case

    assert "400 pairs (300 more)" in precision_hint(100, 2, 1, minimum=10)
    assert "50,000" in precision_hint(100, 100, 0.1, minimum=10)
    assert not precision_hint(100, 1, 2, minimum=10)
    assert not precision_hint(0, None, None, minimum=10)
    assert rate_range(5, 10) == pytest.approx((0.23659, 0.76341), abs=0.00001)
    rows = [scored_case(k, 1, int(k == "c"), True) for k in "abc"]
    meta = {
        k: {"source_cluster_id": "one" if k != "c" else "two", "dialogue_id": k}
        for k in "abc"
    }
    (finding,) = source_findings(rows, meta)
    note = finding.text
    assert "66.67% by case, 50.00%" in note and "1 of 2 sources" in note
    assert not source_findings(rows + [scored_case("d", None, 1, True)], meta)


def test_group_and_judge_exports_share_the_bound_evidence(tmp_path):
    from tests.evidence_sets.support import fixture

    root, _ = fixture(tmp_path)
    for path, key in ((root, "index_sha256"), (root / "judge", "evidence_digest")):
        target = tmp_path / (key + ".json")
        result = render_evidence(path, insights_path=target, case_ids=("case-2",))
        info = json.loads(target.read_bytes())
        assert info == result.insights
        assert info["evidence_digest"] == json.loads(result.as_json())[key]
        assert info["metrics"] and any(m["cases"] for m in info["metrics"])
        assert "private" not in target.read_text()


def test_group_links_are_limited_to_losses_present_in_the_index():
    from dataclasses import replace

    from invarlock.report_insights import review_cases, scored_case
    from invarlock.report_links import filters, lead_link
    from invarlock.report_presentation import MetricView, ReportView

    rows = [scored_case(str(i), 1, int(i >= 3), True) for i in range(10)]
    meta = {str(i): {"category": "short" if i < 4 else "long"} for i in range(10)}
    cases = review_cases(rows, metadata=meta)
    metric = MetricView(
        "Quality", "overall", "pass", "1", "0.7", "-0.3", "10", "", cases=cases
    )
    view = ReportView("T", "F", "pass", "", (metric,), ())
    assert filters(cases, view)["category=short · losses"] == (0, 1, 2)
    link = lead_link(view, cases.findings[0])
    assert "category" not in link.split('href="')[1].split('"')[0]
    assert 'aria-label="Inspect cases · category=short · losses · 3 cases"' in link
    assert "#cases-1?g=" in lead_link(view, cases.findings[0])
    assert lead_link(view, "no matching finding") == ""
    for preview in ((), (("category=short", (3,)),)):
        assert "category=short · losses" not in filters(
            replace(cases, groups=preview), view
        )


def test_repeated_output_links_follow_the_full_population_in_a_tie():
    from invarlock.report_insights import review_cases, scored_case
    from invarlock.report_links import filters
    from invarlock.report_outputs import OutputDiff
    from invarlock.report_presentation import ReportView

    rows = [scored_case(key, 1, 0, True) for key in reversed("abcdefg")]
    # The first destination wins the tie, but another transition repeats twice.
    changes = {
        key: OutputDiff(before, after, ())
        for key, before, after in (
            ("g", "C", "Y"),
            ("f", "C", "Y"),
            ("e", "D", "Y"),
            ("d", "C", "X"),
            ("c", "B", "X"),
            ("b", "A", "X"),
        )
    }
    cases = review_cases(rows, outputs=changes, limit=1)
    groups = filters(cases, ReportView("T", "F", "pass", "", (), ()))
    assert cases.transitions[0].endswith("same answer · X.")
    assert "C → Y" in cases.transitions[1]
    assert groups["Recurring answer"] == (1, 2, 3)
    assert groups["Frequent transition"] == (5, 6)
