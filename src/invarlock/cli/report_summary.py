"""Concise terminal presentation of a validated, read-only comparison."""

from __future__ import annotations

from rich.console import Console

from invarlock.report_presentation import (
    ReportView,
    _interval_summary,
    _review_action,
    decision_label,
    terminal_text,
)
from invarlock.report_reading import change_boundary, needs_review


def print_summary(console: Console, view: ReportView) -> None:
    """Summarize existing facts without deriving acceptance from a score."""

    def line(value: str, *, bold: bool = False) -> None:
        console.print(
            terminal_text(value),
            markup=False,
            highlight=False,
            style="bold" if bold else None,
        )

    line(
        f"Recorded policy result: {decision_label(view.decision)} · {view.title}",
        bold=True,
    )
    line(
        "Recipient acceptance and release approval are not established by this report."
    )
    if view.decision_scope:
        line(view.decision_scope)
    console.print()
    line(view.summary)
    ordered = sorted(
        enumerate(view.metrics, 1),
        key=lambda item: (not needs_review(item[1]), not item[1].required),
    )
    for index, metric in ordered:
        role = "required" if metric.required else "advisory"
        console.print()
        line(
            f"{index}. {metric.display_name} / {metric.display_scope} ({role})",
            bold=True,
        )
        if len(ordered) > 1 or metric.decision != view.decision:
            line(decision_label(metric.decision))
        line(
            f"Baseline {metric.baseline}   Candidate {metric.candidate}   Change {metric.change}"
        )
        line(metric.count_summary or f"{metric.count_label}: {metric.count}")
        if metric.interval:
            line(_interval_summary(metric.interval))
        boundary = change_boundary(metric)
        for label, value in boundary:
            line(f"{label}: {value}")
        # A rounded point estimate cannot describe the independent unit and
        # precision gates for a judge. Preserve both bounds even when they pass.
        rubric = metric.scores is not None and metric.scores.kind == "rubric"
        if rubric:
            for note in metric.notes:
                line(note)
        if (rubric or needs_review(metric)) and not view.summary.startswith(
            metric.explanation
        ):
            line(metric.explanation)
        for check in metric.checks:
            if check.passed is True and not rubric:
                continue
            state = {True: "Met", False: "Not met", None: "Unavailable"}[check.passed]
            if not rubric and boundary and check.reason_id == "change":
                line(f"{state} · {check.name}")
                continue
            line(
                f"{state} · {check.name} — {check.observed} (required {check.required})"
            )
    console.print()
    line(f"Next step: {_review_action(view)}", bold=True)
    line("Use --explain for the full report and evidence bindings.")
    console.print()
    for label, value in view.assurance:
        line(f"{label}: {value}")
    for label, value in view.identity:
        if label in {"Comparison", "Evidence signer"}:
            line(f"{label}:")
            line(value)
