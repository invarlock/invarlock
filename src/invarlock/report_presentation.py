"""Shared, non-authoritative presentation of explicit comparison facts.

Builders retain each evidence family's own validation and trust rules. These
views never authorize a signer, replay a score, or change a stored decision.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator
from typing import Any, Literal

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
from invarlock._report.interpretation import (
    _DECISION_CONTEXT,
    _MISSING_ASSURANCE,
    _MISSING_CHECKS,
    _MISSING_LIMITATIONS,
    _NEXT_DECISION,
    _UNSIGNED_DECISION,
    _change_summary,
    _evidence_sections,
    _interpretation_note,
    _interval_label,
    _recommendation,
    _review_sections,
)
from invarlock._report.interpretation import UNSIGNED_ACTION as UNSIGNED_ACTION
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


def _interval_reading_html(view: IntervalView) -> str:
    result = '<details><summary>How to read this comparison</summary><div class="detail-content interval-reading"><dl>'
    result += "".join(
        f"<dt>{escape(label)}</dt><dd>{escape(text)}</dd>"
        for label, text in _interval_reading(view)
    )
    result += "</dl></div></details>"
    if view.basis:
        result += (
            '<details class="interval-basis"><summary>How this interval was calculated</summary><div class="detail-content">'
            + "".join(f"<p>{escape(text)}</p>" for text in view.basis)
            + "</div></details>"
        )
    return result


def _interval(view: IntervalView) -> str:
    values = [view.lower, view.upper, view.estimate]
    if view.threshold is not None:
        values.append(view.threshold)
    if view.neutral is not None:
        values.append(view.neutral)
    # Normalize before subtraction so extreme finite bounds remain drawable.
    scale = max(1.0, *(abs(value) for value in values))
    first, last = min(values) / scale, max(values) / scale
    padding = (last - first) * 0.12 or max(abs(first) * 0.1, 0.01)
    low, high = first - padding, last + padding

    def project(normalized: float) -> float:
        return 30 + (normalized - low) / (high - low) * 580

    def x(value: float) -> float:
        return project(value / scale)

    ticks = [first] if first == last else [first, first / 2 + last / 2, last]
    desired_step = (last - first) * (scale / 4)
    if desired_step > 0:
        magnitude = 10.0 ** math.floor(math.log10(desired_step))
        if magnitude > 0:
            # A subnormal power of ten may round down enough to put
            # the factor slightly above ten. Keep the largest tick size.
            factor = desired_step / magnitude
            step = (
                next((value for value in (1, 2, 5) if value >= factor), 10)
                * magnitude
                / scale
            )
            first_tick, last_tick = math.floor(low / step), math.ceil(high / step)
            axis_low, axis_high = first_tick * step, last_tick * step
            if (
                math.isfinite(axis_low * scale)
                and math.isfinite(axis_high * scale)
                and axis_low < axis_high
                and axis_low <= first <= last <= axis_high
            ):
                low, high = axis_low, axis_high
                ticks = [index * step for index in range(first_tick, last_tick + 1)]
    description = f"{_interval_summary(view)}. Estimate {view.display(view.estimate, signed=view.neutral == 0)} {view.unit}."
    graphics = []
    legend = ""
    allowed_legend = ""
    neutral_legend = ""
    if view.threshold is not None:
        description += f" Policy threshold {view.display(view.threshold)} {view.unit}."
        position = x(view.threshold)
        direction = view.threshold_direction
        if direction in {"minimum", "maximum"}:
            left, right = (
                (position, 610.0) if direction == "minimum" else (30.0, position)
            )
            graphics.append(
                f'<rect class="allowed" x="{left:.2f}" y="18" width="{right - left:.2f}" height="42"/>'
            )
            allowed_legend = '<span class="chart-key"><i class="allowed-key" aria-hidden="true"></i>Allowed change region</span>'
            description += f" Shading marks values at or {'above' if direction == 'minimum' else 'below'} the threshold."
        legend = "Policy threshold"
        graphics.append(
            f'<line class="threshold" x1="{position:.2f}" x2="{position:.2f}" y1="10" y2="66"/>'
        )
    if view.neutral is not None:
        position = x(view.neutral)
        graphics.append(
            f'<line class="neutral" x1="{position:.2f}" x2="{position:.2f}" y1="18" y2="60"/>'
        )
        neutral_legend = "No change"
        description += f" No change: {number(view.neutral)} {view.unit}."
    # Keep the neutral tick when full labels would overlap or put "1"
    # at a different position from the no-change marker.
    if view.neutral is not None and any(
        len(number(t * scale)) > 7 or view.display(t * scale) != number(t * scale)
        for t in ticks
    ):
        ticks = [view.neutral / scale]
    labels = []
    for tick in ticks:
        value = tick * scale
        position = project(tick)
        graphics.append(
            f'<line class="tick" x1="{position:.2f}" x2="{position:.2f}" y1="60" y2="67"/>'
        )
        labels.append(
            f'<span style="left:{position / 640 * 100:.2f}%">{escape(number(value))}</span>'
        )

    def annotation(value: float, text: str, kind: str) -> str:
        percent = x(value) / 640 * 100
        anchor = "start" if percent < 22 else "end" if percent > 78 else "middle"
        return (
            f'<span class="chart-label {kind} {anchor}" style="left:{percent:.2f}%">'
            + escape(text)
            + "</span>"
        )

    # Stack the labels when the bounds need to share a label or require
    # extra digits. A single centered label can cover the limit or estimate.
    stack_labels = x(view.upper) - x(view.lower) < 180 or any(
        view.display(v) != number(v) for v in values
    )
    annotations = []
    if view.threshold is not None:
        operator = {"minimum": "≥ ", "maximum": "≤ "}.get(
            view.threshold_direction or "", ""
        )
        limit = f"Limit {operator}{view.display(view.threshold)} {view.unit}".strip()
        annotations.append(
            f'<div class="limit-label">{escape(limit)}</div>'
            if stack_labels
            else annotation(view.threshold, limit, "limit-label")
        )
    if stack_labels:
        endpoints = f"{view.display(view.lower)} to {view.display(view.upper)}"
        annotations.append(
            f'<div class="bound-label">Interval {escape(endpoints)}</div>'
        )
        bounds = ""
    else:
        bounds = annotation(
            view.lower, view.display(view.lower), "bound-label"
        ) + annotation(view.upper, view.display(view.upper), "bound-label")
    return (
        '<figure class="interval"><div class="chart-annotations" aria-hidden="true">'
        + "".join(annotations)
        + '</div><div class="interval-plot"><svg viewBox="0 0 640 72" role="img" aria-label="'
        + escape(description, quote=True)
        + '">'
        + "".join(graphics)
        + '<line class="axis" x1="30" x2="610" y1="60" y2="60"/>'
        + f'<line class="range" x1="{x(view.lower):.2f}" x2="{x(view.upper):.2f}" y1="38" y2="38"/>'
        + f'<circle class="estimate" cx="{x(view.estimate):.2f}" cy="38" r="6"/>'
        + '</svg><div class="interval-bounds" aria-hidden="true">'
        + bounds
        + '</div></div><div class="axis-labels" aria-hidden="true">'
        + "".join(labels)
        + "</div>"
        + '<figcaption><span class="chart-key"><i class="estimate-key" aria-hidden="true"></i>Estimate'
        + '</span><span class="chart-key"><i class="interval-key" aria-hidden="true"></i>'
        + escape(_interval_label(view))
        + "</span>"
        + (
            ' <span class="chart-key"><i class="threshold-key" aria-hidden="true"></i>'
            + escape(legend.strip())
            + "</span>"
            if legend
            else ""
        )
        + (
            '<span class="chart-key"><i class="neutral-key" aria-hidden="true"></i>'
            + escape(neutral_legend)
            + "</span>"
            if neutral_legend
            else ""
        )
        + allowed_legend
        + "</figcaption></figure>"
    )


def _boundary_html(
    metric: MetricView, *, mode: Literal["plot", "summary", "values"] = "plot"
) -> str:
    from invarlock.report_reading import boundary_reading, change_boundary

    rows = change_boundary(metric)
    interval = metric.interval
    if not rows or not interval or interval.threshold is None:
        return ""
    tone = (
        "outside"
        if any(c.reason_id == "change" and c.passed is False for c in metric.checks)
        else "inside"
    )
    values = (
        '<dl class="change-boundary">'
        + "".join(
            f"<div><dt>{escape(k)}</dt><dd>{escape(v)}</dd></div>" for k, v in rows
        )
        + "</dl></figure>"
    )
    figure = f'<figure class="boundary {tone}">'
    if mode == "values":
        return figure + values
    caption = _interval_summary(interval, compact=True)
    if (
        metric.scores
        and metric.scores.kind == "loss"
        and interval.unit == "ratio"
        and interval.neutral == 1
    ):
        label = interval.label.replace(
            "paired-schedule ratio resampling interval", "paired resampling interval"
        )
        lower, upper = (interval.lower - 1) * 100, (interval.upper - 1) * 100
        digits = display_precision(lower, upper, digits=4)
        caption = (
            f"{label} for loss change · {lower:+.{digits}g}% to {upper:+.{digits}g}%"
        )
    opening = (
        f"{figure}<figcaption><strong>{boundary_reading(metric)}</strong>"
        f"<span>{escape(caption)}</span></figcaption>"
    )
    # A linear, per-result scale. The text remains authoritative at subpixel gaps.
    points = [interval.lower, interval.upper, interval.estimate, interval.threshold]
    if interval.neutral is not None:
        points.append(interval.neutral)
    start = min(points)
    span = max(points) - start
    if mode == "summary" or not all(map(math.isfinite, [*points, span])) or span == 0:
        return opening + values

    def position(value: float) -> float:
        return 5 + 90 * ((value - start) / span)

    lo, hi = position(interval.lower), position(interval.upper)
    zero = (
        f'<i class="zero" style="left:{position(interval.neutral):.4f}%"></i>'
        if interval.neutral is not None and interval.neutral != interval.threshold
        else ""
    )
    return (
        opening + f'<div class="boundary-track" aria-hidden="true">{zero}'
        f'<i class="cut" style="left:{position(interval.threshold):.4f}%"></i>'
        f'<i class="band" style="left:{lo:.4f}%;width:{hi - lo:.4f}%"></i>'
        f'<i class="point" style="left:{position(interval.estimate):.4f}%"></i></div>'
        '<div class="boundary-key" aria-hidden="true"><span class="point">Estimate</span>'
        '<span class="band">Interval</span><span class="cut">Policy limit</span>'
        + (
            '<span class="zero">No change</span>'
            if zero
            else "<span>Limit equals no change</span>"
            if interval.neutral == interval.threshold
            else ""
        )
        + "</div>"
        + values
    )


def _results_overview(metrics: tuple[MetricView, ...]) -> str:
    expanded = " open" if any(metric.decision != "pass" for metric in metrics) else ""
    parts = [
        f'<details id="all-results" class="overview-disclosure"{expanded}><summary>Compare all metric and scope results</summary><div class="detail-content">',
        '<section class="results-overview" aria-labelledby="results-overview-heading"><div class="section-heading"><h2 id="results-overview-heading" tabindex="-1">All results at a glance</h2><p>Each row is one metric and scope; overlapping scopes are not additional independent cases.</p></div>',
        '<div class="scroll overview-scroll" tabindex="0" role="region" aria-label="All metric and scope results"><table class="overview-table"><caption>Recorded results and checks needing attention</caption><thead><tr>',
        '<th scope="col">Metric / scope</th><th scope="col">Decision</th><th scope="col">Baseline</th><th scope="col">Candidate</th><th scope="col">Change</th><th scope="col">Evidence count</th><th scope="col">Checks needing attention</th></tr></thead><tbody>',
    ]
    for index, metric in enumerate(metrics, 1):
        attention = "".join(
            f'<li class="check-{"fail" if check.passed is False else "unknown"}">{escape(check.display_name)}: {_status(check)}</li>'
            for check in metric.checks
            if check.passed is not True
        )
        checks = (
            f'<ul class="overview-checks">{attention}</ul>'
            if attention
            else "No failed or unavailable checks"
            if metric.checks
            else "Check details unavailable"
        )
        parts.append(
            f'<tr><th scope="row"><a href="#metric-result-{index}">{escape(metric.display_name)}<span class="scope">{escape(metric.display_scope)}</span></a></th>'
            + f'<td><span class="badge {_tone(metric.decision)}">{escape(decision_label(metric.decision))}</span></td>'
            + "".join(
                f'<td data-label="{label}">{escape(value)}</td>'
                for label, value in (
                    ("Baseline", metric.baseline),
                    ("Candidate", metric.candidate),
                    ("Change", metric.change),
                    ("Evidence", f"{metric.count} · {metric.count_label}"),
                )
            )
            + f"<td>{checks}</td></tr>"
        )
    parts.append("</tbody></table></div></section></div></details>")
    return "".join(parts)


def _comparison_context(view: ReportView) -> str:
    context = _comparison_view(view)
    rows = context.rows
    parts = [
        '<section class="panel" aria-labelledby="comparison-context"><h2 id="comparison-context">What was compared</h2>'
    ]
    if rows:
        parts.append(
            '<table class="comparison-table"><thead><tr><th scope="col">Recorded field</th><th scope="col">Baseline</th><th scope="col">Candidate</th></tr></thead><tbody>'
        )
        for label, baseline, subject, changed in rows:
            style = ' class="different"' if changed else ""
            annotation = (
                '<span class="different-label">Differs</span>' if changed else ""
            )
            parts.append(
                f'<tr{style}><th scope="row">{escape(label)}{annotation}</th><td data-side="Baseline"><span class="side-label" aria-hidden="true">Baseline</span>{escape(baseline)}</td><td data-side="Subject"><span class="side-label" aria-hidden="true">Candidate</span>{escape(subject)}</td></tr>'
            )
        parts.append("</tbody></table>")
    if context.matching or context.additional:
        if rows:
            parts.append(
                f'<details class="shared-context"><summary>Additional recorded context ({len(context.matching) + len(context.additional)})</summary><div class="detail-content">'
            )
        for label, note, entries in context.field_sections():
            parts.append(f'<h3 class="context-heading">{label}</h3>')
            if note:
                parts.append(f'<p class="scope">{note}</p>')
            parts.append('<dl class="context-list">')
            parts.extend(
                f"<dt>{escape(name)}</dt><dd>{escape(value)}</dd>"
                for name, value in entries
            )
            parts.append("</dl>")
        if rows:
            parts.append("</div></details>")
    if view.changes:
        parts.append(
            '<ul class="change-notes" aria-label="Recorded changes">'
            + "".join(f"<li>{escape(note)}</li>" for note in view.changes)
            + "</ul>"
        )
    parts.append("</section>")
    return "".join(parts)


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


def _summary_html(view: ReportView) -> str:
    """Emphasize supplied display values without interpreting summary markup."""
    if len(view.metrics) != 1:
        return escape(view.summary)
    metric = view.metrics[0]
    values = {metric.display_name, metric.baseline, metric.candidate, metric.change}
    if metric.interval:
        values.update(
            metric.interval.display(value)
            for value in (
                metric.interval.lower,
                metric.interval.upper,
                metric.interval.estimate,
                metric.interval.threshold,
            )
            if value is not None
        )
    tokens = sorted((value for value in values if value), key=len, reverse=True)
    if not tokens:
        return escape(view.summary)
    pattern = re.compile(
        r"(?<![\w.+-])("
        + "|".join(re.escape(value) for value in tokens)
        + r")(?![\w%]|\.\d)"
    )
    return "".join(
        "<strong>" + escape(part) + "</strong>" if index % 2 else escape(part)
        for index, part in enumerate(pattern.split(view.summary))
    )


def _review_context_html(view: ReportView) -> str:
    if view.review:
        review = view.review
        return (
            '<section class="review-context" aria-labelledby="review-context"><h2 id="review-context">Decision context</h2>'
            f'<p class="eyebrow">{escape(review.label)}</p>'
            f"<p><strong>Owner decision.</strong> {escape(review.decision)}</p>"
            f'<p class="scope">{escape(review.byline)}</p>'
            "</section>"
            f'<p class="change-summary"><strong>Change context.</strong> {escape(_change_summary(view))}</p>'
        )
    return (
        '<section class="review-context" aria-labelledby="review-context"><h2 id="review-context">Decision context</h2>'
        + (
            '<dl class="review-subjects">'
            + "".join(
                f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>"
                for label, value in view.subjects
            )
            + "</dl>"
            if view.subjects
            else ""
        )
        + '<details><summary>Decision scope and ownership</summary><div class="detail-content"><ul class="context-status">'
        + "".join(
            f"<li>{item}</li>"
            for item in (() if view.critical_facts else _DECISION_CONTEXT)
        )
        + '</ul><p class="scope">The recorded task, cases and requirements define the evaluated scope. A policy result does not supply a business recommendation.</p></div></details></section>'
        + f'<p class="change-summary"><strong>Change context.</strong> {escape(_change_summary(view))}</p>'
    )


def _findings_html(view: ReportView) -> str:
    from invarlock.report_links import result_links
    from invarlock.report_reading import suggested_action

    findings, note = _findings(view)
    heading = '<section class="panel findings"><h2>Findings to review</h2>'
    counts = (
        f'<p class="result-counts">{_result_counts(view)}</p>'
        if len(view.metrics) > 1
        else ""
    )
    if not findings:
        return f"{heading}<p>{note}</p>{counts}</section>"
    case_links = result_links(view)
    return (
        f"{heading}<p>{note}</p>{counts}<ul>"
        + "".join(
            f'<li><span class="finding-status {_tone(metric.decision)}">{escape(decision_label(metric.decision))}</span> <a href="#metric-result-{index}">Result {index}: {escape(metric.display_name)} · {escape(metric.display_scope)}</a> ({"required" if metric.required else "advisory"}) — {escape(metric.display_explanation)}<p><strong>Suggested follow-up.</strong> {escape(suggested_action(metric))}{case_links.get(index, "")}</p></li>'
            for index, metric in findings
        )
        + '</ul><p><a href="#results-and-requirements">Supporting evidence: results and decision checks</a></p></section>'
    )


def _review_details_html(view: ReportView, *, include_findings: bool = True) -> str:
    e = escape
    parts = [_findings_html(view)] if include_findings else []
    for heading, rows in _review_sections(view):
        expanded = heading == "Owner scope and conditions"
        parts.append(
            (
                f'<section class="panel"><h2>{heading}</h2>'
                if expanded
                else f'<details><summary>{heading}</summary><div class="detail-content">'
            )
            + "".join(
                f'<dl class="fact-record"><dt>{e(k)}</dt><dd>{e(v)}</dd></dl>'
                for k, v in rows
            )
            + ("</section>" if expanded else "</div></details>")
        )
    if view.explanations:
        parts.append(
            '<details><summary>Case and operational explanations</summary><div class="detail-content">'
            + "".join(
                f"<p><strong>{e(k)}.</strong> {e(v)}</p>" for k, v in view.explanations
            )
            + "</div></details>"
        )
    return "".join(parts)


def _appendix_header(view: ReportView) -> str:
    e = escape
    findings, note = _findings(view)
    verification = dict(view.critical_facts).get(
        "Recipient verification", _MISSING_ASSURANCE
    )
    parts = [
        f'<div class="appendix-title"><h1>Technical appendix</h1><b class="{_tone(view.decision)}">{decision_label(view.decision)}</b></div>',
        f'<p class="scope"><strong>Recipient verification</strong> · {e(verification)}</p>',
    ]
    if view.unsigned:
        parts.append(
            f'<p class="scope"><strong>Unsigned local evidence</strong> · {UNSIGNED_ACTION}</p>'
        )
    if links := _insight_links(view):
        parts.append(
            f'<nav class="report-jumps" aria-label="Report sections">{links}</nav>'
        )
    for label, target in view.handoff_links:
        if target == "verification.receipt.json":
            parts.append(f'<p class="scope"><a href="{target}">{e(label)}</a></p>')
    if view.subjects:
        parts.append(
            '<details class="subjects"><summary>Baseline and candidate identities</summary>'
            '<div class="detail-content"><dl class="subject-pair">'
            + "".join(
                f"<div><dt>{e(k)}</dt><dd>{e(v)}</dd></div>" for k, v in view.subjects
            )
            + "</dl></div></details>"
        )
    if view.decision_scope:
        parts.append(f"<p>{e(view.decision_scope)}</p>")
    if len(view.metrics) != 1:
        parts.append(f"<h2>Findings to review</h2><p>{note}</p>")
        if findings:
            from invarlock.report_links import result_links

            case_links = result_links(view)
            parts.append('<ul class="exceptions">')
            for index, metric in findings:
                role = "required" if metric.required else "advisory"
                parts.append(
                    f'<li><a href="#metric-result-{index}">{e(metric.display_name)} / {e(metric.display_scope)}</a> ({role}) · {decision_label(metric.decision)}{case_links.get(index, "")}</li>'
                )
            parts.append("</ul>")
    else:
        parts.append(
            '<h2 class="visually-hidden" id="results-and-requirements">Findings to review</h2>'
        )
        checks = view.metrics[0].checks
        if checks:
            passed = sum(c.passed is True for c in checks)
            missing = sum(c.passed is None for c in checks)
            failed = len(checks) - passed - missing
            counts = [f"{passed} of {len(checks)} checks passed"]
            if failed:
                counts.append(f"{failed} failed")
            if missing:
                counts.append(f"{missing} unavailable")
            parts.append(
                '<div class="check-overview"><strong>'
                + " · ".join(counts)
                + '</strong><a class="check-jump" href="#decision-checks">Inspect decision checks</a></div>'
            )
    return "".join(parts)


def _comparison_details(view: ReportView) -> str:
    if not (view.context or view.subjects or view.changes):
        return ""
    return (
        '<details><summary>Compare recorded fields and changes</summary><div class="detail-content">'
        + _comparison_context(view)
        + "</div></details>"
    )


def _appendix_support(view: ReportView) -> str:
    e = escape
    sections = _review_details_html(view, include_findings=False)
    assurance = "".join(
        f'<dl class="fact-record"><dt>{e(k)}</dt><dd>{e(v)}</dd></dl>'
        for k, v in view.assurance
    )
    return (
        sections
        + '<details><summary>Verification and provenance</summary><div class="detail-content">'
        + (assurance or _MISSING_ASSURANCE)
        + "</div></details>"
        + '<details><summary>Scope and limitations</summary><div class="detail-content"><ul>'
        + "".join(
            f"<li>{e(v)}</li>" for v in (view.limitations or (_MISSING_LIMITATIONS,))
        )
        + "</ul></div></details>"
        + '<details><summary>Comparison and next steps</summary><div class="detail-content">'
        + f"<p>{e(view.summary)}</p><p>{e(_review_action(view))}</p>"
        + "".join(f"<p>{e(v)}</p>" for v in view.next_steps)
        + "</div></details>"
        + _comparison_details(view)
    )


def _score_parts(value: str, detail: str) -> tuple[str, str]:
    if value.endswith(" nats / byte") and not detail:
        return value.removesuffix(" nats / byte"), "nats / byte"
    return value, detail


def _metric_values(metric: MetricView, *, compact: bool) -> str:
    e = escape
    parts = []
    if compact:
        parts.append(
            '<details><summary>Score details</summary><div class="detail-content">'
        )
    parts.append(
        f'<p class="metric-explanation">{e(metric.display_explanation)}</p><dl class="values">'
    )
    change_detail = (
        _interval_summary(metric.interval, compact=True) if metric.interval else ""
    )
    for name, value, detail in [
        ("Baseline", metric.baseline, metric.baseline_detail),
        ("Candidate", metric.candidate, metric.candidate_detail),
        ("Change", metric.change, change_detail),
        (metric.count_label, metric.count, metric.count_detail),
    ]:
        value, detail = _score_parts(value, detail)
        sublabel = f"<small>{e(detail)}</small>" if detail else ""
        parts.append(
            f'<div class="value"><dt>{e(name)}</dt><dd>{e(value)}{sublabel}</dd></div>'
        )
    parts.append("</dl>")

    if compact:
        parts.append("</div></details>")
    return "".join(parts)


def _opening_scores(metric: MetricView, *, index: int | None = None) -> str:
    """Keep the named measure and units alongside the policy boundary."""

    def score(label: str, value: str, detail: str = "") -> str:
        value, detail = _score_parts(value, detail)
        if index is not None and not detail:
            for unit in ("score", "milliseconds"):
                if value.endswith(" " + unit):
                    value, detail = value.removesuffix(" " + unit), unit
                    break
        note = f"<small>{escape(detail)}</small>" if detail else ""
        return f"<div><dt>{label}</dt><dd>{escape(value)}{note}</dd></div>"

    role = "Required" if metric.required else "Advisory"
    name = escape(metric.display_name)
    if index is not None:
        name = f'<a href="#metric-result-{index}">{name} · {escape(metric.display_scope)}</a>'
    heading = (
        f'<p class="reading-label"><strong>{name}</strong>'
        f"<span>{role} · {escape(metric.count_label)} {escape(metric.count)}</span></p>"
    )
    if (
        metric.scores
        and metric.scores.baseline is None
        and metric.scores.candidate is None
        and metric.interval is None
    ):
        return heading
    return (
        heading
        + '<dl class="scores-at-a-glance">'
        + score("Baseline", metric.baseline, metric.baseline_detail)
        + score("Candidate", metric.candidate, metric.candidate_detail)
        + score("Change", metric.change)
        + "</dl>"
    )


def _opening_comparison(metric: MetricView, *, compact: bool, finding: str) -> str:
    from invarlock.report_reading import observation

    lead = observation(metric) if compact else ""
    headline = f'<p class="observation">{escape(lead)}</p>' if lead else ""
    pairs = metric.match_changes
    turnover = (
        f'<p class="turnover">Matches lost {pairs.lost:,} · Gained {pairs.gained:,}</p>'
        if pairs and (pairs.lost or pairs.gained)
        else ""
    )
    return (
        '<div class="opening-comparison"><div>'
        + headline
        + _opening_scores(metric)
        + turnover
        + finding
        + "</div>"
        + _boundary_html(metric)
        + "</div>"
    )


def _priority_result(view: ReportView, finding: str) -> str:
    """Point at the first unresolved requirement without changing result order."""
    from invarlock.report_reading import change_boundary, needs_review

    index, metric = min(
        enumerate(view.metrics, 1),
        key=lambda item: (not needs_review(item[1]), not item[1].required),
    )
    parts = [
        f'<p class="scope">{len(view.metrics)} results · {_result_counts(view)} · Scopes may overlap.</p>',
        '<div class="opening-comparison"><div>',
        _opening_scores(metric, index=index),
        finding,
        "</div>",
    ]
    checks = [
        check
        for check in metric.checks
        if check.passed is not True
        or check.reason_id in {"change", "quality", "baseline_quality"}
    ]
    if checks:
        parts.append(
            f'<div class="priority-checks"><strong>{escape(metric.display_name)} · {decision_label(metric.decision)}</strong><dl>'
        )
        for check in checks:
            label, observed, limit = (
                check.display_name,
                check.observed,
                "Required " + check.required,
            )
            # Use the same rounded bound and units as the chart unless they
            # would conceal a difference, or the full judge rule is needed.
            if (
                check.reason_id == "change"
                and (not metric.scores or metric.scores.kind != "rubric")
                and (boundary := change_boundary(metric))
            ):
                label, observed = boundary[0]
                limit = " ".join(boundary[1])
            parts.append(
                f"<div><dt>{escape(label)} · {_status(check)}</dt><dd>{escape(observed)} <span>{escape(limit)}</span></dd></div>"
            )
        parts.append("</dl></div>")
    return "".join(parts) + "</div>"


def _insight_links(view: ReportView) -> str:
    links = []
    if len(view.metrics) > 1:
        links.append('<a href="#all-results">Compare results</a>')
    if view.resources or any(m.cases or m.guidance for m in view.metrics):
        links.append('<a href="#case-review">Cases and resource use</a>')
    for index, metric in enumerate(view.metrics, 1):
        if metric.cases and metric.cases.shortlist:
            links.append(
                f'<a href="#case-shortlist-{index}">Regression test shortlist</a>'
            )
            break
    return "".join(links)


def _opening_findings_html(
    view: ReportView,
    findings: tuple[tuple[str, str], ...],
    *,
    companion: bool = False,
) -> str:
    from invarlock.report_links import lead_link

    if not findings:
        return ""
    rows = []
    links = set()
    for label, detail in findings:
        link = lead_link(view, detail, companion=companion)
        # Both comparison summaries lead to the same case review.
        rows.append(
            f"<strong>{escape(label)} · exploratory</strong> {escape(detail)}"
            + ("" if link in links else link)
        )
        links.add(link)
    style = "readout" if companion else "sensitivity"
    separator = "<br>" if companion else ""
    return f'<p class="{style}">' + separator.join(rows) + "</p>"


def _standalone_intro(view: ReportView, *, compact: bool) -> str:
    from invarlock import report_explorer
    from invarlock.report_links import MISSED, action_link, filters, jump

    e = escape
    identity = comparison_label(view)
    parts = [
        f'<div class="report-heading"><h1>{e(view.title) if view.review else "Model change review"}</h1><p>{"Client review" if view.review else e(view.title)}</p></div>',
        f'<p class="comparison-id"><bdi>{e(identity)}</bdi></p>' if identity else "",
        f'<p class="interpretation-note">{_interpretation_note(view)}</p>'
        if view.review or view.unsigned
        else '<p class="interpretation-note">Generated interpretation · Verify evidence and decide on release separately.</p>',
        _review_context_html(view) if view.review else "",
        f'<section class="hero {_tone(view.decision)}" aria-labelledby="decision"><div class="verdict"><p class="eyebrow">Recorded policy result</p><h2 id="decision">{e(decision_label(view.decision))}</h2>',
    ]
    if view.unsigned:
        parts.append(
            '<p class="scope"><strong>Unsigned local evidence</strong> · Inspect this copy locally.</p>'
        )
    finding = _opening_findings_html(view, report_explorer.opening_findings(view))
    label, step = _recommendation(view)
    recommendation = e(step)
    if not view.review:
        link = action_link(view, step)
        if link not in finding:
            recommendation += link
    action = f'<p class="review-action"><strong>{label}</strong> {recommendation}</p>'
    explanation = f'<p class="decision-summary">{_summary_html(view)}</p>'
    if not compact and (
        not view.metrics
        or not view.summary
        or view.decision
        not in {
            "fail",
            "regression",
            "insufficient_evidence",
        }
    ):
        explanation = (
            f'<p class="result-reading">{e(decision_reading(view.decision))}</p>'
            + explanation
        )
    if len(view.metrics) == 1:
        metric = view.metrics[0]
        parts.append(_opening_comparison(metric, compact=compact, finding=finding))
        if compact:
            if view.decision != "pass":
                parts.append(
                    f'<p class="result-reading">{e(metric.display_explanation)}</p>'
                )
            if (
                metric.quality_floor == "absent"
                and metric.scores
                and metric.scores.kind == "accuracy"
            ):
                pairs = metric.match_changes
                missed = (
                    pairs.lost + pairs.both_missed
                    if pairs and pairs.both_missed is not None
                    else 0
                )
                caveat = (
                    f"<strong>Candidate missed {missed:,} of {e(metric.count)}.</strong> "
                    if missed
                    else ""
                )
                missed_link = (
                    jump(1, filters(metric.cases, view), MISSED, "Inspect misses")
                    if missed and metric.cases
                    else ""
                )
                parts.append(
                    f'<p class="scope">{caveat}No minimum accuracy required.{missed_link}</p>'
                )
    elif len(view.metrics) > 1:
        parts.append(_priority_result(view, finding))
    parts.append(action)
    if compact or len(view.metrics) > 1:
        explanation = (
            '<details class="decision-notes"><summary>Comparison summary</summary>'
            f'<div class="detail-content">{explanation}</div></details>'
        )
    parts.append(explanation)
    if view.metrics:
        parts.append('<nav class="report-jumps" aria-label="Report sections">')
        parts.append(_insight_links(view))
        parts.append(
            '<a href="#results-and-requirements">Inspect checks</a>'
            '<a href="#review-context">View context</a></nav>'
        )
    parts.append('</div><aside class="assurance" aria-labelledby="assurance-heading">')
    parts.append('<h2 id="assurance-heading">What was checked</h2>')
    # Keep the trust boundary visible when the columns stack on small screens.
    recipient_labels = {
        "Independent recipient acceptance",
        "Independent recipient verification",
        "Recipient acceptance",
        "Recipient verification",
    }
    for recipient in (True, False):
        rows = [
            (k, v) for k, v in view.assurance if (k in recipient_labels) == recipient
        ]
        if not rows:
            continue
        # Keep unsigned, unavailable and failed checks in view, including on phones.
        parts.append('<dl class="recipient-status">' if recipient else "<dl>")
        parts.extend(f"<div><dt>{e(k)}</dt><dd>{e(v)}</dd></div>" for k, v in rows)
        parts.append("</dl>")
    if not view.assurance:
        parts.append(f"<p>{_MISSING_ASSURANCE}</p>")
    parts.append("</aside></section>")
    parts.append(report_explorer.html(view))
    if not view.review:
        parts.append(_review_context_html(view))
    parts.append(_review_details_html(view))
    support = [
        f'<section class="panel next-steps"><h2>Decision follow-up</h2><p>{e(view.review.next_action)}</p>'
        if view.review
        else f'<details class="next-steps"><summary>Next decision</summary><div class="detail-content"><p>{_UNSIGNED_DECISION if view.unsigned else _NEXT_DECISION}</p>'
    ]
    if view.next_steps and not view.review:
        support.append("<h3>Next steps</h3><ol>")
        support.extend(f"<li>{e(step)}</li>" for step in view.next_steps)
        support.append("</ol>")
    support.append("</section>" if view.review else "</div></details>")
    parts.append(
        '<details class="limits"><summary>Scope and limitations</summary><div class="detail-content"><ul>'
        + "".join(f"<li>{e(n)}</li>" for n in view.limitations)
        + "</ul></div></details>"
        if view.limitations
        else f'<section class="panel"><h2>Scope and limitations</h2><p>{_MISSING_LIMITATIONS}</p></section>'
    )
    parts.extend(support)
    if view.review:
        parts.append(
            '<details class="review-basis"><summary>Review rationale</summary><div class="detail-content">'
            + "".join(
                f"<p><strong>{e(label)}.</strong> {e(value)}</p>"
                for label, value in view.review.basis
            )
            + "</div></details>"
        )
    parts.append(_comparison_details(view))
    return "".join(parts)


def _check_groups(
    checks: tuple[CheckView, ...],
) -> Iterator[tuple[str, tuple[CheckView, ...]]]:
    """Keep failed and unknown checks in view. Only passes get a disclosure."""
    unresolved = tuple(check for check in checks if check.passed is not True)
    passed = tuple(check for check in checks if check.passed is True)
    if unresolved:
        yield "", unresolved
    if passed:
        yield f"Passed checks ({len(passed)})", passed


def _decision_checks(metric: MetricView, *, linked: bool) -> str:
    if not metric.checks:
        return f'<p class="missing-checks">{_MISSING_CHECKS}</p>'
    target = ' id="decision-checks"' if linked else ""
    parts = []
    for label, checks in _check_groups(metric.checks):
        if label:
            parts.append(
                f'<details class="passed-checks"><summary>{label}</summary><div class="detail-content">'
            )
        parts.append(
            f'<div{target} class="scroll" tabindex="0" role="region" aria-label="Decision checks"><table class="checks-table"><caption>Decision checks</caption><thead><tr><th scope="col">Check</th><th scope="col">Observed</th><th scope="col">Required</th><th scope="col">Result</th></tr></thead><tbody>'
        )
        target = ""
        parts.extend(_check_row(check) for check in checks)
        parts.append("</tbody></table></div>")
        if label:
            parts.append("</div></details>")
    return "".join(parts)


def _check_row(check: CheckView) -> str:
    e = escape
    tone = (
        "pass"
        if check.passed is True
        else "fail"
        if check.passed is False
        else "unknown"
    )
    detail = (
        f'<span class="check-detail">{e(check.explanation)}</span>'
        if check.explanation
        else ""
    )
    return f'<tr><th scope="row">{e(check.display_name)}{detail}</th><td data-label="Observed"><span class="check-label" aria-hidden="true">Observed</span>{e(check.observed)}</td><td data-label="Required"><span class="check-label" aria-hidden="true">Required</span>{e(check.required)}</td><td data-label="Result" class="check-{tone}"><span class="check-label" aria-hidden="true">Result</span>{_status(check)}</td></tr>'


def _interval_details(interval: IntervalView, *, compact: bool) -> str:
    detail = _interval(interval) + _interval_reading_html(interval)
    if not compact:
        return detail
    return (
        '<details><summary>Interval plot and method</summary><div class="detail-content">'
        + detail
        + "</div></details>"
    )


def _metric_html(
    view: ReportView, index: int, metric: MetricView, *, appendix: bool, compact: bool
) -> str:
    from invarlock.report_reading import needs_review, suggested_action

    e = escape
    multiple = len(view.metrics) > 1
    single_appendix = appendix and not multiple
    if multiple:
        heading = f"<h4>{e(metric.display_scope)}</h4>"
        context = f"Metric: {e(metric.display_name)}"
    else:
        heading = f"<h3>{e(metric.display_name)}</h3>"
        context = f"Scope: {e(metric.display_scope)}"
    badge = f'<span class="badge">{e(decision_label(metric.decision))}</span>'
    if single_appendix and metric.required and metric.decision == view.decision:
        badge = ""
    parts = [
        f'<section id="metric-result-{index}" tabindex="-1" class="metric {_tone(metric.decision)}"><div class="metric-lead"><div class="metric-heading"><div>{heading}<p class="scope">{context}</p></div>{badge}</div>',
        _metric_values(metric, compact=compact),
    ]
    if appendix:
        parts.append(_boundary_html(metric, mode="values"))
    parts.append("</div>")

    # In the appendix, decision checks and the supporting record precede the interval.
    interval = (
        _interval_details(metric.interval, compact=compact) if metric.interval else ""
    )
    if not appendix:
        if multiple:
            parts.append(_boundary_html(metric, mode="summary"))
        parts.append(interval)
    parts.append(_decision_checks(metric, linked=single_appendix))
    parts.append(
        f'<p class="scope">Result {index} · Supporting record: {_record_link(metric.evidence_source)}</p>'
    )
    if appendix:
        if needs_review(metric):
            parts.append(
                f'<p class="follow-up"><strong>Suggested follow-up.</strong> {e(suggested_action(metric))}</p>'
            )
        parts.append(interval)
    if metric.notes:
        parts.append(
            '<details><summary>Measurement notes</summary><div class="detail-content"><ul class="notes">'
            + "".join(f"<li>{e(n)}</li>" for n in metric.notes)
            + "</ul></div></details>"
        )
    parts.append("</section>")
    return "".join(parts)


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
