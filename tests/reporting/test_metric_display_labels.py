"""Display labels never replace the metric and scope identities they describe."""

from copy import deepcopy
from dataclasses import replace
from xml.etree.ElementTree import fromstring

import pytest

from invarlock import record_reporting
from invarlock.evaluation_records.templates import example_project
from invarlock.record_reporting import _captured_summary, render_junit
from invarlock.report_presentation import (
    MetricView,
    ReportView,
    display_label,
    render_html,
    render_markdown,
)
from tests._evaluation_support import build_pack, pack_json
from tests.reporting.test_captured_summary import binary_comparison


@pytest.mark.parametrize(
    ("raw", "display"),
    [
        ("grounded_qa-judge-quality", "Grounded QA judge quality"),
        ("west_coast", "West coast"),
        ("nll_per_utf-8_byte", "NLL per UTF-8 byte"),
        ("api_http_f1", "API HTTP F1"),
        ("UTF-8", "UTF-8"),
        ("nll_per_utf_8_byte", "NLL per UTF-8 byte"),
        ("utf_quality", "Utf quality"),
        ("f1", "F1"),
        ("nll", "NLL"),
        ("Grounded QA: judge quality", "Grounded QA: judge quality"),
        ("F1 / API HTTP", "F1 / API HTTP"),
        ("All paired records", "All paired records"),
        ("org/model-7b", "org/model-7b"),
        ("pass_at_1", "Pass at 1"),
        ("quality_v2", "Quality v2"),
        ("cohort_2", "Cohort 2"),
        ("sha256:abcdef", "sha256:abcdef"),
        ("<img src=x onerror=alert(1)>", "<img src=x onerror=alert(1)>"),
    ],
)
def test_conservative_metric_labels_preserve_prose_acronyms_and_identifiers(
    raw, display
):
    assert display_label(raw) == display


def _view(*names):
    return ReportView(
        title="Comparison",
        family="Captured records",
        decision="pass",
        summary="Recorded result.",
        metrics=tuple(
            MetricView(name, "west_coast", "pass", "80%", "90%", "+10 pp", "20", "")
            for name in names
        ),
        assurance=(),
        context=(("Requested model", "org/model-7b"), ("Run", "baseline_run-v1")),
        technical={"source": "external_evaluator", "rubric": "exact_match-only"},
    )


def test_single_metric_labels_and_raw_identifiers_are_available_in_both_formats():
    view = _view("grounded_qa-judge-quality")
    original = deepcopy(view)
    for output in (render_html(view), render_markdown(view)):
        assert "Grounded QA judge quality" in output
        assert "West coast" in output
        assert "Recorded metric and scope identifiers" in output
        assert "grounded_qa-judge-quality" in output
        assert "west_coast" in output
        assert "org/model-7b" in output
        assert "baseline_run-v1" in output
    assert view == original
    assert view.metrics[0].name == "grounded_qa-judge-quality"
    assert view.metrics[0].scope == "west_coast"


def test_display_collisions_keep_distinct_groups_and_result_links():
    view = _view("grounded_qa", "grounded-qa")
    html = render_html(view)
    for index in (1, 2):
        assert f'id="metric-group-{index}"' in html
        assert f'href="#metric-group-{index}"' in html
        assert f'id="metric-result-{index}"' in html
    assert html.count('class="metric-group"') == 2
    for output in (html, render_markdown(view)):
        assert "grounded_qa" in output and "grounded-qa" in output
        assert "Grounded QA" in output


@pytest.mark.parametrize("failed", ["west-coast", "west_coast"])
def test_captured_reports_identify_the_failed_slice_when_labels_coincide(failed):
    baseline, subject, policy = example_project("classification")
    categories = {"west_coast": "routine", "west-coast": "exception"}
    policy["slices"] = [
        {"name": name, "where": {"category": category}}
        for name, category in categories.items()
    ]
    for row in subject["records"]:
        if row["metadata"]["category"] == categories[failed]:
            row["output"] = "incorrect"
    metric = policy["metrics"][0]
    metric.pop("subject_minimum")
    metric.update(
        name="answer_quality", maximum_regression=0.75, maximum_interval_width=1
    )
    policy["metrics"] = [metric]
    snapshot = build_pack(baseline, subject, policy)
    comparison = pack_json(snapshot, "report")
    original = deepcopy(comparison)

    for evidence in (snapshot, None):
        view = record_reporting._view(comparison, evidence)
        assert view.summary.startswith(f"Answer quality ({failed})")
        assert [
            (m.display_scope, m.decision) for m in view.metrics if m.decision != "pass"
        ] == [(failed, "regression")]
        html, markdown = render_html(view), render_markdown(view)
        for name in categories:
            assert f"<h4>{name}</h4>" in html
            assert f"## Answer quality: {name}" in markdown
    assert comparison == original


def test_metric_identifiers_survive_collisions_in_navigation_and_details():
    baseline, subject, policy = example_project("classification")
    metric = policy["metrics"][0]
    names = [
        "grounded_qa",
        "grounded-qa",
        "Grounded QA",
        "api",
        "API",
        "answer_quality",
    ]
    policy["metrics"] = [dict(metric, name=name) for name in names]
    policy["slices"][0]["name"] = "review_cases"
    snapshot = build_pack(baseline, subject, policy)
    comparison = pack_json(snapshot, "report")
    view = record_reporting._view(comparison, snapshot)
    html, markdown = render_html(view), render_markdown(view)
    for index, label in enumerate([*names[:-1], "Answer quality"], 1):
        assert f'href="#metric-group-{index}">{label} <span>' in html
        assert f'id="metric-group-{index}" tabindex="-1">{label}</h3>' in html
        assert f"<summary>{label} configuration preview</summary>" in html
        assert f"## {label}: Review cases" in markdown
    cases = fromstring(render_junit(comparison)).findall("testcase")
    assert {(c.get("name"), c.get("classname")) for c in cases} == {
        (name, scope) for name in names for scope in ("overall", "review_cases")
    }


def test_opening_keeps_the_name_of_the_stricter_metric():
    baseline, subject, policy = example_project("classification")
    for row in subject["records"][:10]:
        row["output"] = "incorrect"
    metric = policy["metrics"][0]
    policy["metrics"] = [
        dict(metric, name="answer_grade", subject_minimum=0.5, maximum_regression=0.6),
        dict(metric, name="answer-grade"),
    ]
    policy["slices"] = []
    snapshot = build_pack(baseline, subject, policy)
    view = record_reporting._view(pack_json(snapshot, "report"), snapshot)
    assert [(m.display_name, m.decision) for m in view.metrics] == [
        ("answer-grade", "regression"),
        ("answer_grade", "pass"),
    ]
    assert view.summary.startswith("answer-grade (overall)")
    assert view.metrics[0].evidence_source.endswith("/metrics/1")


def test_metric_labels_and_identifier_details_remain_escaped():
    raw = '<script>alert("x")</script>_quality'
    view = _view(raw)
    html = render_html(view)
    assert "<script>alert(" not in html
    assert "&lt;script&gt;" in html
    markdown = render_markdown(view)
    assert raw not in markdown.split("```json")[0]
    assert "&lt;script&gt;" in markdown


def test_captured_summaries_use_display_labels_but_junit_keeps_raw_names():
    _, comparison, _ = binary_comparison()
    comparison["metrics"][0]["name"] = "grounded_qa-judge-quality"
    comparison["metrics"][0]["slice"] = "west_coast"
    original = deepcopy(comparison)
    view = _view("grounded_qa-judge-quality")
    assert "candidate's Grounded QA judge quality" in _captured_summary(
        view.metrics, comparison
    )
    assert "within the West coast slice" in _captured_summary(view.metrics, comparison)
    adverse = replace(view.metrics[0], decision="regression")
    assert _captured_summary((adverse, view.metrics[0])).startswith(
        "Grounded QA judge quality (West coast): No explanation was supplied"
    )
    case = fromstring(render_junit(comparison)).find("testcase")
    assert case.get("name") == "grounded_qa-judge-quality"
    assert case.get("classname") == "west_coast"
    assert comparison == original


def test_long_invalid_identifier_is_rejected_without_excessive_backtracking():
    import subprocess
    import sys

    # Start the five-second watchdog after interpreter startup and imports.
    # Keep a separate outer bound in case the child stalls before that point.
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import faulthandler; "
            "from invarlock.report_presentation import display_label; "
            "label = 'f1_' * 2000 + '!'; "
            "faulthandler.dump_traceback_later(5, exit=True); "
            "assert display_label(label) == label; "
            "faulthandler.cancel_dump_traceback_later()",
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
