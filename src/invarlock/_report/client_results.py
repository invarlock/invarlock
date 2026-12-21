"""Metric cards and supporting checks shared by client review pages."""

from __future__ import annotations

import math
from typing import Literal

from invarlock.report_reading import (
    change_boundary,
    needs_review,
    observation,
    observed_change,
    range_reading,
    score_caption,
    score_scale,
    suggested_action,
)

from .formatting import escape
from .handoff import _record_link
from .html_metrics import _boundary_html, _check_groups, _score_parts
from .interpretation import _interval_summary, _status, _tone, decision_label
from .views import MetricView, ReportView


def _score_chart(metric: MetricView) -> str:
    scale = score_scale(metric)
    if scale is None:
        return ""
    scores = metric.scores
    assert scores is not None
    rows = []
    for label, raw, displayed, detail in (
        ("Baseline", scores.baseline, metric.baseline, metric.baseline_detail),
        ("Candidate", scores.candidate, metric.candidate, metric.candidate_detail),
    ):
        assert raw is not None
        rows.append(
            f'<div class="score-row"><span>{label}</span><span class="track" aria-hidden="true"><span class="bar {label.lower()}" style="width:{raw / scale * 100:.6f}%"></span></span>'
            f"<strong>{escape(displayed)}"
            + (
                f' <span class="score-detail">· {escape(detail)}</span>'
                if detail
                else ""
            )
            + "</strong></div>"
        )
    axis = (
        "0–100%"
        if scores.kind == "accuracy"
        else "0–1"
        if scores.kind == "rubric"
        else f"0–{scale:.4g} nats / byte"
    )
    return (
        '<div class="score-chart">'
        + "".join(rows)
        + f'<p class="scope">Observed scores · shared bar scale: {axis}.</p></div>'
    )


def _rows(values: tuple[tuple[str, str], ...]) -> str:
    return "".join(
        f'<dl class="fact-row"><dt>{escape(k)}</dt><dd>{escape(v)}</dd></dl>'
        for k, v in values
    )


def _case_links(metric: MetricView) -> str:
    changes = metric.match_changes
    if changes is None:
        return ""
    links = []
    for label, n, ids in (
        ("lost", changes.lost, changes.lost_ids),
        ("gained", changes.gained, changes.gained_ids),
    ):
        title = f"{n:,} {'match' if n == 1 else 'matches'} {label}"
        if not ids:
            links.append(f"<span>{title}</span>")
            continue
        note = (
            f"First {len(ids)} of {n:,} IDs in sorted order."
            if n > len(ids)
            else "All case IDs."
        )
        links.append(
            f"<details><summary>{title}</summary>"
            f'<p class="scope">{note} Based on literal matches to retained references.</p><ol>'
            + "".join(f"<li><bdi>{escape(key)}</bdi></li>" for key in ids)
            + "</ol></details>"
        )
    if changes.both_matched is not None and changes.both_missed is not None:
        links += [
            f"<span>Both matched <strong>{changes.both_matched:,}</strong></span>",
            f"<span>Both missed <strong>{changes.both_missed:,}</strong></span>",
        ]
        return '<div class="pairs">' + "".join(links) + "</div>"
    # Give the two counts the same scale, with zero at the midpoint.
    largest = max(changes.lost, changes.gained)
    if largest:
        links.insert(
            1,
            '<span class="balance" aria-hidden="true">'
            f'<i style="width:{changes.lost / largest * 50:.4f}%"></i>'
            f'<i style="width:{changes.gained / largest * 50:.4f}%"></i></span>',
        )
    return '<div class="pairs">' + "".join(links) + "</div>"


def _case_grid(metric: MetricView) -> str:
    """Show one square per paired case, never a sample or a rounded percentage."""
    changes = metric.match_changes
    if (
        not changes
        or changes.both_matched is None
        or changes.both_missed is None
        or not (changes.lost or changes.gained)
    ):
        return ""
    groups = (
        ("lost", changes.lost),
        ("gained", changes.gained),
        ("shared", changes.both_matched),
        ("missed", changes.both_missed),
    )
    total = sum(count for _, count in groups)
    # At most 40 columns by 10 rows so the marks remain distinct on a phone.
    if not 0 < total <= 400:
        return ""
    rows = math.ceil(total / 40)
    tiles = "".join(
        f'<span class="{category}">' + "<i></i>" * count + "</span>"
        for category, count in groups
    )
    return (
        '<figure class="case-grid"><div class="tiles" aria-hidden="true" '
        f'style="--rows:{rows};--size:{math.ceil(total / rows) * 13}px">{tiles}</div>'
        "<figcaption>One square per case, grouped by outcome.</figcaption></figure>"
    )


def _change_plot(
    metric: MetricView, boundary: tuple[tuple[str, str], ...], *, annotate: bool = False
) -> tuple[str, bool]:
    """Label the observation and policy limit on the same linear scale."""
    interval = metric.interval
    change = (
        metric.change if interval and interval.unit == "pp" else observed_change(metric)
    )
    observation = "Change " + change
    if metric.scores and metric.scores.kind == "loss" and change.endswith("% loss"):
        observation = "Loss " + change.removesuffix(" loss")
    fallback = f'<p class="text-change">{escape(observation)}</p>'
    if not boundary or not interval or interval.threshold is None:
        return fallback, False
    points = [interval.lower, interval.upper, interval.estimate, interval.threshold]
    if interval.neutral is not None:
        points.append(interval.neutral)
    start = min(points)
    span = max(points) - start
    if not all(map(math.isfinite, [*points, span])) or not span:
        return fallback, False

    def pct(value: float) -> float:
        return 6 + 88 * ((value - start) / span)

    minimum = interval.threshold_direction == "minimum"
    cut = pct(interval.threshold)
    excluded = (
        f"left:0;right:{100 - cut:.4f}%" if minimum else f"left:{cut:.4f}%;right:0"
    )
    origin = (
        f'<i class="origin" style="left:{pct(interval.neutral):.4f}%"></i>'
        if interval.neutral is not None and interval.threshold != interval.neutral
        else ""
    )
    failed = next(
        (c for c in metric.checks if c.reason_id == "change" and c.passed is False),
        None,
    )
    labels = ""
    if annotate:
        labels = f'<span class="key cut" style="left:clamp(2em,{cut:.4f}%,100% - 2em)">Limit</span>'
        if origin and interval.neutral is not None:
            labels += f'<span class="key zero" style="left:clamp(3em,{pct(interval.neutral):.4f}%,100% - 3em)">No change</span>'
    tone = "outside" if failed else "inside"
    limit_name = "Minimum" if minimum else "Maximum"
    reference = " ".join(boundary[0])
    check = f' role="group" aria-label="{escape(failed.name)}"' if failed else ""
    return (
        f'<div class="plot {tone}"{check}><div class="labels"><b>{escape(observation)}</b>'
        f"<span>{limit_name} {escape(boundary[1][1])}</span></div>"
        f'<div class="axis" aria-hidden="true"><i class="excluded" style="{excluded}"></i>{origin}{labels}'
        f'<i class="threshold" style="left:{cut:.4f}%"></i>'
        f'<i class="interval" style="left:{pct(interval.lower):.4f}%;width:{pct(interval.upper) - pct(interval.lower):.4f}%"></i>'
        f'<i class="point" style="left:{pct(interval.estimate):.4f}%"></i></div>'
        f'<div class="labels"><span>{escape(reference)}</span>'
        f"<strong>{escape(' '.join(boundary[-1]))}</strong></div></div>"
    ), True


def _includes_neutral(metric: MetricView) -> bool:
    i = metric.interval
    return i is not None and i.neutral is not None and i.lower <= i.neutral <= i.upper


def _score_pair(metric: MetricView) -> str:
    scores = metric.scores

    def score(label: str, value: str, detail: str) -> str:
        if scores and scores.kind == "loss":
            value, detail = _score_parts(value, detail)
        return f"<div><dt>{label}</dt><dd>{escape(value)}<small>{escape(detail)}</small></dd></div>"

    return (
        '<dl class="scores">'
        + score("Baseline", metric.baseline, metric.baseline_detail)
        + score("Candidate", metric.candidate, metric.candidate_detail)
        + "</dl>"
    )


def _score_guidance(metric: MetricView) -> tuple[str, str]:
    scores = metric.scores
    direction = (
        {"lower": "Lower is better.", "higher": "Higher is better."}.get(
            scores.direction, ""
        )
        if scores
        else ""
    )
    if scores and scores.kind == "rubric":
        direction = score_caption(metric)
    elif scores and scores.kind == "accuracy" and scores.direction == "higher":
        direction = ""
    if metric.quality_floor == "absent":
        floor = (
            "No minimum accuracy required."
            if scores and scores.kind == "accuracy"
            else ""
        )
    elif metric.quality_floor == "configured":
        floor = "An absolute score requirement also applies."
    else:
        floor = "Absolute score requirement unknown."
    return direction, floor


def _check_readout(
    metric: MetricView, boundary: tuple[tuple[str, str], ...], *, labelled: bool
) -> str:
    """Show the margin once, even when the plot already names a change failure."""
    e = escape
    margin = " ".join(boundary[-1]) if boundary and not labelled else ""
    checks = []
    change_failure = False
    for c in metric.checks:
        if c.passed is True:
            continue
        if c.reason_id == "change" and boundary and c.passed is False:
            change_failure = True
            # A labelled plot already names the failed check and its margin.
            if not labelled:
                checks.append(f"<strong>{e(c.display_name)}</strong> · {e(margin)}")
        else:
            checks.append(
                f"<strong>{e(c.display_name)}</strong> · {'Unavailable' if c.passed is None else 'Not met'} · {e(c.observed)} · Required {e(c.required)}"
            )
    if needs_review(metric) and not checks and not change_failure:
        checks.append(e(metric.display_explanation))
    detail = (
        f'<p class="readout">{e(margin)}</p>' if margin and not change_failure else ""
    )
    return detail + "".join(f'<p class="exception">{check}</p>' for check in checks)


def _owner_scores(
    metric: MetricView, score_pair: str, floor: str, *, has_boundary: bool
) -> tuple[str, str]:
    """Place the accuracy caveat beside missed answers or leave it in the readout."""
    changes = metric.match_changes
    assert changes is not None
    assert changes.both_missed is not None and changes.both_matched is not None
    missed = changes.both_missed + changes.lost
    total = missed + changes.both_matched + changes.gained
    explanation = ""
    if metric.quality_floor == "absent" and floor:
        rule = ""
        if (
            has_boundary
            and metric.interval
            and metric.interval.threshold_direction == "minimum"
            and metric.interval.unit == "pp"
            and metric.interval.threshold is not None
            and metric.interval.threshold < 0
        ):
            points = abs(metric.interval.threshold)
            unit = "point" if points == 1 else "points"
            rule = (
                f"The policy allows a decline of up to {points:.4g} percentage {unit}. "
            )
        explanation = f"<p>{rule}{floor}</p>"
        floor = ""
    comparison = (
        f'<div class="comparison owner-scores">{score_pair}<div>'
        f'<p class="misses">The candidate missed {missed:,} of {total:,}.</p>'
        f'{explanation}<a class="screen-only" href="changes.html">Inspect changed answers</a></div></div>'
    )
    return comparison, floor


def _quick_result(
    metric: MetricView,
    *,
    multiple: bool,
    mode: Literal["owner", "review", "policy"] = "review",
) -> str:
    e = escape
    role = "Required" if metric.required else "Advisory"
    tone = _tone(metric.decision)
    label = metric.display_name
    if metric.scope != "overall":
        label += f" / {metric.display_scope}"
    heading = decision_label(metric.decision)
    if multiple or not metric.required:
        heading = f"{role} · {heading}"

    headline = observation(metric) if not multiple else ""
    lead = f"<strong>{e(headline)}</strong> " if headline else ""
    boundary = change_boundary(metric)
    plot, labelled = _change_plot(metric, boundary, annotate=mode == "policy")
    reading = range_reading(metric, concise=True, include_requirement=not labelled)
    direction, floor = _score_guidance(metric)
    checks = _check_readout(metric, boundary, labelled=labelled)
    score_pair = _score_pair(metric)
    links = "" if mode == "policy" else _case_links(metric)
    grid = _case_grid(metric) if mode == "review" else ""
    changes = metric.match_changes
    policy_detail = ""
    owner_summary = (
        mode == "owner"
        and not multiple
        and changes is not None
        and bool(changes.groups)
    )
    if owner_summary and changes:
        comparison, floor = _owner_scores(
            metric, score_pair, floor, has_boundary=bool(boundary)
        )
    elif grid:
        comparison = f'<div class="case-map"><div>{score_pair}{links}</div>{grid}</div>'
        links = ""
    else:
        comparison = f'<div class="comparison">{score_pair}{plot}</div>'
    if grid or owner_summary:
        interval = metric.interval
        if labelled and interval and not needs_review(metric):
            policy_detail = (
                '<details class="policy-detail print-open">'
                "<summary>See the interval and policy limit</summary>"
                f'<div>{plot}<p class="readout">{e(_interval_summary(interval))}</p></div></details>'
            )
            reading = (
                "An improvement remains uncertain." if _includes_neutral(metric) else ""
            )
        else:
            comparison += plot
    return (
        f'<article><div class="test"><div class="line"><div><strong>{e(label)}</strong>'
        f"<small>{e(metric.count_label)} {e(metric.count)}</small></div>"
        f'<b class="{tone}"><span class="paper policy-label">Recorded policy result</span>{heading}</b></div>'
        + comparison
        + f'<p class="readout">{lead}{e(reading)} {e(direction)} {floor}</p>'
        + policy_detail
        + checks
        + links
        + "</div></article>"
    )


def _metric_detail(metric: MetricView) -> str:
    values = (
        ("Result", f"{metric.display_name} · {metric.display_scope}"),
        (metric.count_label, f"{metric.count} · {metric.count_detail}"),
    )
    return (
        _rows(values)
        + f"<p>{escape(score_caption(metric))}</p>"
        + _score_chart(metric)
        + _boundary_html(metric)
        + (
            f"<p><strong>Suggested follow-up.</strong> {escape(suggested_action(metric))}</p>"
            if needs_review(metric)
            else ""
        )
    )


def _supporting_record(view: ReportView, metrics: list[tuple[int, MetricView]]) -> str:
    """Keep exact checks with their evidence pointers, even in detached print."""
    expanded = any(needs_review(metric) for _, metric in metrics)
    parts = [
        '<details class="support print-open"'
        + (" open" if expanded else "")
        + "><summary>Test record and decision checks</summary><div>"
        '<section class="record"><h2>Test record</h2>',
        _rows(view.subjects),
    ]
    for index, metric in metrics:
        parts.append(
            f"<h3>Result {index} / {escape(metric.display_name)} / {escape(metric.display_scope)}</h3>"
        )
        parts.append(f"<p>{escape(metric.count_detail)}</p>")
        if metric.interval:
            parts.append(f"<p>{escape(_interval_summary(metric.interval))}</p>")
        margin = change_boundary(metric)
        if margin:
            parts.append(f"<p>{escape(' '.join(margin[-1]))}</p>")
        for label, checks in _check_groups(metric.checks):
            if label and expanded:
                parts.append(
                    f'<details class="print-open"><summary>{label}</summary><div>'
                )
            parts.append(
                '<table><thead><tr><th scope="col">Check</th><th scope="col">Observed</th><th scope="col">Required</th><th scope="col">Result</th></tr></thead><tbody>'
            )
            for check in checks:
                parts.append(
                    f'<tr><th scope="row">{escape(check.display_name)}</th><td>{escape(check.observed)}</td>'
                    f"<td>{escape(check.required)}</td><td>{_status(check)}</td></tr>"
                )
            parts.append("</tbody></table>")
            if label and expanded:
                parts.append("</div></details>")
        if not metric.checks:
            parts.append("<p>No individual checks supplied.</p>")
        parts.append(f'<p class="scope">{_record_link(metric.evidence_source)}</p>')
        parts.append(
            f'<p class="screen-only"><a href="technical-report.html#metric-result-{index}">Inspect result {index} in the technical appendix</a></p>'
        )
    parts.append(
        "<h3>What was checked</h3>"
        + _rows(view.assurance)
        + "</section></div></details>"
    )
    return "".join(parts)
