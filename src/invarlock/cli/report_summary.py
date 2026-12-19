"""Concise terminal presentation of a validated, read-only comparison."""

from __future__ import annotations

from rich.cells import cell_len
from rich.console import Console

from invarlock.report_presentation import (
    ReportView,
    _interval_summary,
    _review_action,
    decision_label,
    terminal_text,
)
from invarlock.report_reading import (
    can_summarize_change,
    change_boundary,
    needs_review,
    observation,
)


def print_summary(console: Console, view: ReportView) -> None:
    """Summarize existing facts without deriving acceptance from a score."""

    def line(value: str, *, bold: bool = False, color: str = "") -> None:
        console.print(
            terminal_text(value),
            markup=False,
            highlight=False,
            style=("bold " + color).strip() if bold else color or None,
        )

    def comparison(*items: str, bold: bool = False) -> None:
        row = "   ".join(items)
        if cell_len(terminal_text(row)) <= console.width:
            line(row, bold=bold)
        else:
            for item in items:
                line(item, bold=bold)

    line(
        f"Recorded policy result: {decision_label(view.decision)}",
        bold=True,
        color={"pass": "cyan", "fail": "red", "regression": "red"}.get(
            view.decision, "yellow"
        ),
    )
    if view.decision_scope:
        line(view.decision_scope)
    # Only elide the narrative for a single, fully described comparison.
    # Retain judge qualifications and any independent score requirements.
    compact = (
        can_summarize_change(view)
        and view.metrics[0].quality_floor == "absent"
        and view.metrics[0].scores is not None
        and view.metrics[0].scores.kind in {"accuracy", "loss"}
    )
    if not compact:
        console.print()
        line(view.summary)
    ordered = sorted(
        enumerate(view.metrics, 1),
        key=lambda item: (not needs_review(item[1]), not item[1].required),
    )
    for index, metric in ordered:
        role = "required" if metric.required else "advisory"
        console.print()
        if compact and (lead := observation(metric)):
            line(lead, bold=True)
            line(f"{metric.display_name} · {metric.display_scope} ({role})")
        else:
            line(
                f"{index}. {metric.display_name} / {metric.display_scope} ({role})",
                bold=True,
            )
        if len(ordered) > 1 or metric.decision != view.decision:
            line(decision_label(metric.decision))
        comparison(
            f"Baseline {metric.baseline}",
            f"Candidate {metric.candidate}",
            f"Change {metric.change}",
        )
        line(metric.count_summary or f"{metric.count_label}: {metric.count}")
        pairs = metric.match_changes
        if pairs and (pairs.lost or pairs.gained):
            line(f"Matches lost {pairs.lost:,}   Gained {pairs.gained:,}")
        if metric.interval:
            line(_interval_summary(metric.interval, compact=compact))
        boundary = change_boundary(metric)
        if boundary:
            comparison(*(f"{label}: {value}" for label, value in boundary), bold=True)
        # A rounded point estimate cannot describe the independent unit and
        # precision gates for a judge. Preserve both bounds even when they pass.
        rubric = metric.scores is not None and metric.scores.kind == "rubric"
        if rubric:
            for note in metric.notes:
                line(note)
        if compact and metric.scores and metric.scores.kind == "accuracy":
            line("No minimum accuracy required.")
        if (rubric or needs_review(metric)) and (
            compact or not view.summary.startswith(metric.explanation)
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
    from invarlock.report_explorer import summary_lines

    insights = summary_lines(view)
    if insights:
        console.print()
        line("Exploratory observations · policy unchanged", bold=True)
        for label, explanation in insights:
            line(f"{label} · {explanation}")
    console.print()
    line(f"Next step: {_review_action(view)}", bold=True)
    line("Use --explain for checks, methods and evidence bindings.")
    console.print()
    line(view.title, bold=True)
    line("This report grants no recipient acceptance or release approval.")
    for label, value in view.assurance:
        if compact and label in {"Pack format", "Recorded policy result"}:
            continue
        line(f"{label}: {value}")
    for label, value in view.identity:
        if label in {"Comparison", "Evidence signer"}:
            comparison(f"{label}:", value)
