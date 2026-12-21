"""HTML for individual results, decision checks and interval charts."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Literal

from invarlock.report_distributions import display_precision

from .formatting import escape, number
from .handoff import _record_link
from .interpretation import (
    _MISSING_CHECKS,
    _interval_label,
    _interval_reading,
    _interval_summary,
    _status,
    _tone,
    decision_label,
)
from .views import CheckView, IntervalView, MetricView, ReportView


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


def _interval_details(interval: IntervalView, *, compact: bool) -> str:
    detail = _interval(interval) + _interval_reading_html(interval)
    if not compact:
        return detail
    return (
        '<details><summary>Interval plot and method</summary><div class="detail-content">'
        + detail
        + "</div></details>"
    )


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


def _interval_axis(values: list[float]) -> tuple[float, float, float, list[float]]:
    """Choose normalized limits and ticks, keeping a finite fallback for extremes."""
    # Normalize before subtraction so extreme finite bounds remain drawable.
    scale = max(1.0, *(abs(value) for value in values))
    first, last = min(values) / scale, max(values) / scale
    padding = (last - first) * 0.12 or max(abs(first) * 0.1, 0.01)
    low, high = first - padding, last + padding

    ticks = [first] if first == last else [first, first / 2 + last / 2, last]
    fallback = scale, low, high, ticks
    desired_step = (last - first) * (scale / 4)
    if not desired_step > 0:
        return fallback
    magnitude = 10.0 ** math.floor(math.log10(desired_step))
    if magnitude == 0:
        return fallback
    # A subnormal power of ten may round down enough to put
    # the factor slightly above ten. Keep the largest tick size.
    factor = desired_step / magnitude
    step = (
        next((value for value in (1, 2, 5) if value >= factor), 10) * magnitude / scale
    )
    first_tick, last_tick = math.floor(low / step), math.ceil(high / step)
    axis_low, axis_high = first_tick * step, last_tick * step
    if (
        math.isfinite(axis_low * scale)
        and math.isfinite(axis_high * scale)
        and axis_low < axis_high
        and axis_low <= first <= last <= axis_high
    ):
        return (
            scale,
            axis_low,
            axis_high,
            [index * step for index in range(first_tick, last_tick + 1)],
        )
    return fallback


def _interval(view: IntervalView) -> str:
    values = [view.lower, view.upper, view.estimate]
    if view.threshold is not None:
        values.append(view.threshold)
    if view.neutral is not None:
        values.append(view.neutral)
    scale, low, high, ticks = _interval_axis(values)

    def project(normalized: float) -> float:
        return 30 + (normalized - low) / (high - low) * 580

    def x(value: float) -> float:
        return project(value / scale)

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
