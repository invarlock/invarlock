"""Markdown report sections and optional evidence details."""

from __future__ import annotations

import json

from .context import _comparison_view, comparison_label
from .formatting import markdown_text, visible_controls
from .handoff import _MISSING_RECORD, _handoff_links
from .interpretation import (
    _DECISION_CONTEXT,
    _MISSING_ASSURANCE,
    _MISSING_CHECKS,
    _MISSING_LIMITATIONS,
    _NEXT_DECISION,
    _UNSIGNED_DECISION,
    _change_summary,
    _evidence_sections,
    _findings,
    _interpretation_note,
    _interval_label,
    _interval_reading,
    _recommendation,
    _result_counts,
    _review_sections,
    _status,
    decision_label,
    decision_reading,
)
from .views import MetricView, ReportView


def _markdown_fields(rows: tuple[tuple[str, str], ...]) -> list[str]:
    return [f"- **{markdown_text(k)}:** {markdown_text(v)}" for k, v in rows]


def _markdown_opening(view: ReportView, lead: str) -> list[str]:
    from invarlock import report_explorer
    from invarlock.report_reading import change_boundary, range_reading

    clean = markdown_text
    lines = [f"# {clean(view.title)}", ""]
    if view.handoff_links:
        lines += [_handoff_links(view, markdown=True), ""]
    if label := comparison_label(view):
        lines += [clean(label), ""]
    lines += [_interpretation_note(view), ""]

    # Authored context leads the decision. Generated context follows assurance.
    context = ["## Decision context", "", *_markdown_fields(view.subjects), ""]
    if review := view.review:
        context += [
            f"**{clean(review.label)}**",
            "",
            f"**Owner decision:** {clean(review.decision)}",
            "",
            clean(review.byline),
            "",
        ]
    elif not view.critical_facts:
        context.extend(f"- {item}" for item in _DECISION_CONTEXT)
    context += ["", f"**Change context:** {clean(_change_summary(view))}", ""]
    if review:
        lines += context

    lines.append(f"**Recorded policy result: {decision_label(view.decision)}**")
    if view.unsigned:
        lines += [
            "",
            "**Unsigned local evidence** · Recipient verification requires signed evidence.",
        ]
    lines.append("")
    if lead:
        reading = range_reading(
            view.metrics[0], concise=True, include_requirement=False
        )
        lines += [f"**{clean(lead)}**", "", clean(reading), ""]
    else:
        lines += [decision_reading(view.decision), "", clean(view.summary), ""]
    if len(view.metrics) == 1:
        lines.extend(
            f"- **{clean(k)}** {clean(v)}" for k, v in change_boundary(view.metrics[0])
        )
    label, step = _recommendation(view)
    lines += ["", f"**{label}:** {clean(step)}", ""]
    lines += report_explorer.markdown(view)
    lines += ["## What was checked", ""]
    lines += _markdown_fields(view.assurance) or [_MISSING_ASSURANCE]
    lines.append("")
    if not review:
        lines += context
    return lines


def _markdown_review(view: ReportView) -> list[str]:
    from invarlock.report_reading import suggested_action

    clean = markdown_text
    findings, note = _findings(view)
    lines = ["## Findings to review", "", note, ""]
    if view.metrics:
        lines += [_result_counts(view), ""]
    for index, metric in findings:
        role = "required" if metric.required else "advisory"
        lines.append(
            f"- {decision_label(metric.decision)} — Result {index}: "
            f"{clean(metric.display_name)} · {clean(metric.display_scope)} ({role}) — "
            f"{clean(metric.display_explanation)} Suggested follow-up: {clean(suggested_action(metric))} "
            f"Supporting record: {clean(metric.evidence_source or _MISSING_RECORD)}"
        )
    lines += [
        "",
        "Supporting evidence: the numbered results and decision checks below.",
        "",
    ]
    for heading, rows in _review_sections(view):
        lines += ["", f"## {heading}", ""]
        lines += _markdown_fields(rows)
    if view.explanations:
        lines += ["", "## Case and operational explanations", ""]
        lines += _markdown_fields(view.explanations)
    lines += ["", "## Scope and limitations", ""]
    lines.extend(f"- {clean(s)}" for s in (view.limitations or (_MISSING_LIMITATIONS,)))
    if view.review:
        lines += ["", "## Decision follow-up", "", clean(view.review.next_action), ""]
        lines += ["", "## Review rationale", ""]
        lines += _markdown_fields(view.review.basis)
    else:
        decision = _UNSIGNED_DECISION if view.unsigned else _NEXT_DECISION
        lines += ["", "## Next decision", "", decision, ""]
        if view.next_steps:
            lines += ["### Next steps", ""]
            lines.extend(f"{i}. {clean(s)}" for i, s in enumerate(view.next_steps, 1))
    return lines


def _markdown_comparison(view: ReportView) -> list[str]:
    if not (view.subjects or view.context or view.changes):
        return []
    clean = markdown_text
    lines = ["## What was compared", ""]
    context = _comparison_view(view)
    # Paired lists retain full identifiers in narrow Markdown terminals;
    # table cells can silently ellipsize long model and artifact names.
    for label, baseline, subject, changed in context.rows:
        difference = "Differs" if changed else "Same displayed text"
        lines += [
            "",
            f"### {clean(label)}: {difference}",
            "",
            f"- **Baseline:** {clean(baseline)}",
            f"- **Candidate:** {clean(subject)}",
        ]
    for heading, note, entries in context.field_sections():
        lines += ["", "### " + heading, ""]
        if note:
            lines += [note, ""]
        lines += _markdown_fields(entries)
    if view.changes:
        lines += ["", "### Recorded changes", ""]
        lines.extend(f"- {clean(change)}" for change in view.changes)
    return lines


def _markdown_row(*cells: str) -> str:
    return "| " + " | ".join(map(markdown_text, cells)) + " |"


def _markdown_metric(index: int, metric: MetricView, *, multiple: bool) -> list[str]:
    from invarlock.report_reading import change_boundary

    clean = markdown_text
    lines = [
        "",
        f"## {clean(metric.display_name)}: {clean(metric.display_scope)}",
        "",
        f"**{decision_label(metric.decision)}**. {clean(metric.display_explanation)}",
        "",
        _markdown_row("Baseline", "Candidate", "Change", metric.count_label),
        "| --- | --- | --- | --- |",
        _markdown_row(metric.baseline, metric.candidate, metric.change, metric.count),
        "",
    ]
    for label, detail in (
        ("Baseline", metric.baseline_detail),
        ("Candidate", metric.candidate_detail),
        (metric.count_label, metric.count_detail),
    ):
        if detail:
            lines += [f"{clean(label)}: {clean(detail)}.", ""]
    if multiple:
        for label, value in change_boundary(metric):
            lines += [f"- **{clean(label)}** {clean(value)}", ""]
    if interval := metric.interval:
        lines += [
            f"{clean(_interval_label(interval))}: [{interval.display(interval.lower)}, {interval.display(interval.upper)}] {clean(interval.unit)}.",
            "",
            "### How to read this comparison",
            "",
        ]
        for label, explanation in _interval_reading(interval):
            lines += [f"**{clean(label)}:** {clean(explanation)}", ""]
        if interval.basis:
            lines += ["### How this interval was calculated", ""]
            for paragraph in interval.basis:
                lines += [clean(paragraph), ""]
    lines += ["### Decision checks", ""]
    if metric.checks:
        lines += [
            "| Check | Observed | Required | Result |",
            "| --- | --- | --- | --- |",
        ]
        lines.extend(
            _markdown_row(c.display_name, c.observed, c.required, _status(c))
            for c in metric.checks
        )
        lines.append("")
    else:
        lines += ["", _MISSING_CHECKS, ""]
    lines += [
        f"Result {index} · Supporting record: {clean(metric.evidence_source or _MISSING_RECORD)}",
        "",
    ]
    lines.extend(f"- {clean(n)}" for n in metric.notes)
    return lines


def render_markdown(view: ReportView, *, include_details: bool = False) -> str:
    from invarlock.report_reading import can_summarize_change, observation

    clean = markdown_text
    lead = observation(view.metrics[0]) if can_summarize_change(view) else ""
    lines = _markdown_opening(view, lead)
    lines += _markdown_review(view)
    lines += _markdown_comparison(view)
    if lead:
        lines += ["", "## Comparison summary", "", clean(view.summary), ""]
    for index, metric in enumerate(view.metrics, 1):
        lines += _markdown_metric(index, metric, multiple=len(view.metrics) > 1)
    lines += ["", "## Evidence identities", ""]
    lines += _markdown_fields(view.identity)
    if include_details and view.technical_note:
        lines.extend(["", clean(view.technical_note)])
    for heading, data in _evidence_sections(view, include_details=include_details):
        lines += [
            "",
            f"## {clean(heading)}",
            "",
            "```json",
            visible_controls(
                json.dumps(
                    data,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
            ).replace("`", "\\u0060"),
            "```",
        ]
    return "\n".join(lines) + "\n"
