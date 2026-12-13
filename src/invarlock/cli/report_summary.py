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

    line(f"Recorded policy result: {decision_label(view.decision)}", bold=True)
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
        if needs_review(metric):
            if not view.summary.startswith(metric.explanation):
                line(metric.explanation)
            for check in metric.checks:
                if check.passed is not True:
                    state = "Unavailable" if check.passed is None else "Not met"
                    if boundary and check.reason_id == "change":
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
