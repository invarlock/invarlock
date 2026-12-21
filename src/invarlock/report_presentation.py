"""Shared, non-authoritative presentation of explicit comparison facts.

Builders retain each evidence family's own validation and trust rules. These
views never authorize a signer, replay a score, or change a stored decision.
"""

from __future__ import annotations

import json
from typing import Any

from invarlock._report.context import _comparison_view as _comparison_view
from invarlock._report.context import comparison_label as comparison_label
from invarlock._report.formatting import display_explanation as display_explanation
from invarlock._report.formatting import display_label as display_label
from invarlock._report.formatting import escape as escape
from invarlock._report.formatting import markdown_text as markdown_text
from invarlock._report.formatting import number as number
from invarlock._report.formatting import terminal_text as terminal_text
from invarlock._report.formatting import visible_controls as visible_controls
from invarlock._report.formatting import xml_text as xml_text
from invarlock._report.handoff import _handoff_footer as _handoff_footer
from invarlock._report.handoff import _handoff_links as _handoff_links
from invarlock._report.handoff import _record_link as _record_link
from invarlock._report.handoff import _review_navigation as _review_navigation
from invarlock._report.html_assets import (
    _APPENDIX_STYLE,
    _MULTI_RESULT_STYLE,
    _STANDALONE_STYLE,
    _report_script,
)
from invarlock._report.html_assets import _BRAND_MARK as _BRAND_MARK
from invarlock._report.html_assets import _CSS as _CSS
from invarlock._report.html_assets import _REVIEW_NAV_STYLE as _REVIEW_NAV_STYLE
from invarlock._report.html_assets import _REVIEW_STYLE as _REVIEW_STYLE
from invarlock._report.html_metrics import _boundary_html as _boundary_html
from invarlock._report.html_metrics import _check_groups as _check_groups
from invarlock._report.html_metrics import _interval as _interval
from invarlock._report.html_metrics import _metric_html, _results_overview
from invarlock._report.html_metrics import _score_parts as _score_parts
from invarlock._report.html_review import (
    _appendix_header,
    _appendix_support,
    _standalone_intro,
)
from invarlock._report.html_review import _comparison_context as _comparison_context
from invarlock._report.html_review import _findings_html as _findings_html
from invarlock._report.html_review import (
    _opening_findings_html as _opening_findings_html,
)
from invarlock._report.html_review import _summary_html as _summary_html
from invarlock._report.interpretation import UNSIGNED_ACTION as UNSIGNED_ACTION
from invarlock._report.interpretation import _evidence_sections
from invarlock._report.interpretation import _findings as _findings
from invarlock._report.interpretation import _interval_reading as _interval_reading
from invarlock._report.interpretation import _interval_summary as _interval_summary
from invarlock._report.interpretation import _result_counts as _result_counts
from invarlock._report.interpretation import _review_action as _review_action
from invarlock._report.interpretation import _status as _status
from invarlock._report.interpretation import _tone as _tone
from invarlock._report.interpretation import decision_label as decision_label
from invarlock._report.interpretation import decision_reading as decision_reading
from invarlock._report.markdown import render_markdown as render_markdown
from invarlock._report.views import AnswerGroup as AnswerGroup
from invarlock._report.views import AuthoredReview as AuthoredReview
from invarlock._report.views import CaseComparison as CaseComparison
from invarlock._report.views import CheckView as CheckView
from invarlock._report.views import IntervalView as IntervalView
from invarlock._report.views import MatchChanges as MatchChanges
from invarlock._report.views import MetricView as MetricView
from invarlock._report.views import ReportView as ReportView
from invarlock._report.views import ScoreView as ScoreView
from invarlock.report_distributions import display_precision as display_precision
from invarlock.report_insights import CaseReview as CaseReview
from invarlock.report_resources import Resource as Resource


def _detail_content(data: Any) -> str:
    # Preview text is intentionally not necessarily JSON: bounded walkers may
    # insert elision markers. Escape it directly rather than parsing it.
    if (
        isinstance(data, dict)
        and data.get("preview_only") is True
        and isinstance(data.get("text"), str)
    ):
        note = str(
            data.get("note", "Bounded preview; full values remain in the evidence.")
        )
        limits = data.get("limits", {})
        return (
            "<p>"
            + escape(note)
            + "</p><pre>"
            + escape(data["text"])
            + '</pre><p class="scope">Preview limits: '
            + escape(
                json.dumps(limits, ensure_ascii=False, sort_keys=True, allow_nan=False)
            )
            + "</p>"
        )
    return (
        "<pre>"
        + escape(
            json.dumps(
                data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
            )
        )
        + "</pre>"
    )


def render_html(view: ReportView) -> str:
    """Render escaped fields with optional offline navigation and case filters."""
    from invarlock import report_explorer
    from invarlock.report_reading import can_summarize_change

    e = escape
    multiple_results = len(view.metrics) > 1
    groups: dict[str, list[tuple[int, MetricView]]] = {}
    labels = {}
    for result_index, metric in enumerate(view.metrics, 1):
        groups.setdefault(metric.name, []).append((result_index, metric))
        labels[metric.name] = metric.display_name

    appendix = bool(view.handoff_links and not view.review)
    explorer = any(report_explorer.interactive(view, m) for m in view.metrics)
    style = "".join(
        (
            _CSS,
            _APPENDIX_STYLE if appendix else _STANDALONE_STYLE,
            _REVIEW_NAV_STYLE if view.handoff_links else "",
            _MULTI_RESULT_STYLE if multiple_results else "",
            ".comparison-id{margin:3px 0;font-size:14px;font-weight:600;overflow-wrap:anywhere}",
            report_explorer.STYLE if explorer else "",
        )
    )
    style = "".join(line.strip() for line in style.splitlines()).replace(";}", "}")
    script, script_policy = _report_script(enabled=len(groups) > 1 or explorer)
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none';{script_policy}\">",
        f'<title>{e(decision_label(view.decision))} · {e(view.title)}</title><style>{style}</style></head><body><main id="top">',
        f'<header class="masthead">{_BRAND_MARK} InvarLock<span class="family">{e(view.family)}</span></header>',
        _review_navigation(
            view, "technical-report.html" if appendix else "review.html"
        ),
    ]
    compact = not appendix and can_summarize_change(view)
    parts.append(
        _appendix_header(view) if appendix else _standalone_intro(view, compact=compact)
    )
    if multiple_results or not appendix:
        parts.append(
            '<div class="section-heading"><h2 id="results-and-requirements">Results and requirements</h2></div>'
        )
    if multiple_results:
        parts.append(_results_overview(view.metrics))
        if len(groups) > 1:
            parts.append(
                '<div class="metric-controls"><nav class="metric-navigation" aria-label="Metric results">'
                + "".join(
                    f'<a href="#metric-group-{index}">{e(labels[name])} <span>{len(group)} scope result{"s" if len(group) != 1 else ""}</span></a>'
                    for index, (name, group) in enumerate(groups.items(), 1)
                )
                + '</nav><button class="metric-display-toggle" type="button" hidden>Show all metrics</button></div>'
            )
    for group_index, (metric_name, group) in enumerate(groups.items(), 1):
        if multiple_results:
            parts.append(
                f'<section id="metric-panel-{group_index}" class="metric-group" aria-labelledby="metric-group-{group_index}"><div class="section-heading"><h3 id="metric-group-{group_index}" tabindex="-1">{e(labels[metric_name])}</h3><a href="#results-overview-heading">Back to overview</a></div>'
            )
        parts.extend(
            _metric_html(view, index, metric, appendix=appendix, compact=compact)
            for index, metric in group
        )
        if multiple_results:
            parts.append("</section>")
    if appendix:
        parts.append(report_explorer.html(view))
        parts.append(_appendix_support(view))
    parts += [
        _evidence_details(view, labels),
        _handoff_footer(view),
        '<footer class="footer">InvarLock · Evidence report. The report may round numbers for display. The evidence bundle preserves the recorded values. This report is not an independent acceptance receipt.</footer></main>',
        f"<script>{script}</script>" if script else "",
        "</body></html>\n",
    ]
    return "".join(parts)


def _evidence_details(view: ReportView, labels: dict[str, str]) -> str:
    e = escape
    parts = [
        '<div class="section-heading"><h2>Evidence details</h2></div><p class="scope">The review, checks and methods print automatically. Open individual records below to print them too.</p>'
    ]
    if view.identity:
        parts.append(
            '<details><summary>Comparison and policy identities</summary><div class="detail-content"><dl class="identity-list">'
        )
        parts.extend(
            f"<div><dt>{e(k)}</dt><dd><code>{e(v)}</code></dd></div>"
            for k, v in view.identity
        )
        parts.append("</dl></div></details>")
    if view.technical_note:
        parts.append(f'<p class="scope">{e(view.technical_note)}</p>')
    for heading, data in _evidence_sections(view, include_details=True):
        parts.append(
            f'<details class="evidence-detail"><summary>{e(heading)}</summary><div class="detail-content">{_detail_content(data)}</div></details>'
        )
    for _, data in view.details:
        if not isinstance(data, dict) or not isinstance(data.get("metrics"), list):
            continue
        for item in data["metrics"]:
            if not isinstance(item, dict):
                continue
            preview = item.get("configuration")
            if (
                isinstance(preview, dict)
                and preview.get("preview_only") is True
                and isinstance(preview.get("text"), str)
            ):
                name = str(item.get("name", "Metric"))
                parts.append(
                    f'<details class="evidence-detail"><summary>{e(labels.get(name, display_label(name)))} configuration preview</summary><div class="detail-content">{_detail_content(preview)}</div></details>'
                )
    return "".join(parts)
