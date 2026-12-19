"""Concise terminal presentation of a validated, read-only comparison."""

from __future__ import annotations

from rich.cells import cell_len
from rich.console import Console

from invarlock.report_explorer import headline, summary_lines
from invarlock.report_presentation import (
    UNSIGNED_ACTION,
    MetricView,
    ReportView,
    _interval_summary,
    _result_counts,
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


def _check_rows(metric: MetricView, *, boundary_shown: bool, rubric: bool) -> list[str]:
    """Keep independent requirements and exact judge precision gates visible."""
    rows = []
    for check in metric.checks:
        if not rubric:
            if check.passed is True and check.reason_id not in {
                "quality",
                "baseline_quality",
            }:
                continue
            if boundary_shown and check.reason_id == "change":
                continue
        state = {True: "Met", False: "Not met", None: "Unavailable"}[check.passed]
        requirement = (
            check.required.removesuffix(" (required)").removesuffix(" (advisory)")
            if rubric
            else check.required
        )
        rows.append(
            f"{state} · {check.display_name} — {check.observed} (required {requirement})"
        )
    return rows


def _comparison_lines(items: tuple[str, ...], width: int) -> tuple[str, ...]:
    """Never separate a value from its label when a row is too wide."""
    row = "   ".join(items)
    if cell_len(terminal_text(row)) <= width:
        return (row,)
    # Keep each label attached, using available space for adjacent limits.
    if (
        len(items) == 3
        and cell_len(terminal_text("   ".join(items[:2]))) <= width
        and ":" in items[0]
    ):
        return ("   ".join(items[:2]), items[2])
    return items


def _next_step(
    action: str, finding: tuple[str, str] | None, unsigned: bool
) -> list[tuple[str, bool]]:
    lines = []
    if finding:
        label, detail = finding
        lines.extend([(f"{label} · exploratory", True), (detail, False)])
    lines.append((f"Next step: {action}", True))
    if unsigned:
        lines.append((UNSIGNED_ACTION, False))
    return lines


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
        for item in _comparison_lines(items, console.width):
            line(item, bold=bold)

    line(
        f"Recorded policy result: {decision_label(view.decision)}",
        bold=True,
        color={"pass": "cyan", "fail": "red", "regression": "red"}.get(
            view.decision, "yellow"
        ),
    )
    if view.unsigned:
        line("Unsigned local evidence · Recipient verification unavailable.", bold=True)
    if view.decision_scope:
        line(view.decision_scope)
    if len(view.metrics) > 1:
        line(
            f"{len(view.metrics)} results · {_result_counts(view)}. Scopes may overlap."
        )
    lead_finding = headline(view)
    action = _review_action(view)

    def next_step() -> None:
        for value, bold in _next_step(action, lead_finding, view.unsigned):
            line(value, bold=bold)

    # Only elide the narrative for a single, fully described comparison.
    # Retain judge qualifications and any independent score requirements.
    compact = (
        can_summarize_change(view)
        and view.metrics[0].quality_floor == "absent"
        and view.metrics[0].scores is not None
        and view.metrics[0].scores.kind in {"accuracy", "loss"}
    )
    ordered = sorted(
        enumerate(view.metrics, 1),
        key=lambda item: (not needs_review(item[1]), not item[1].required),
    )
    if not ordered:
        line(view.summary)
        next_step()
    for position, (index, metric) in enumerate(ordered):
        role = "required" if metric.required else "advisory"
        console.print()
        if compact and (lead := observation(metric)):
            line(lead, bold=True)
            line(f"{metric.display_name} · {metric.display_scope} ({role})")
        else:
            label = f"{index}. {metric.display_name} / {metric.display_scope} ({role})"
            if len(ordered) > 1 or metric.decision != view.decision:
                comparison(label, decision_label(metric.decision), bold=True)
            else:
                line(label, bold=True)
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
            line(_interval_summary(metric.interval, compact=True))
        boundary = change_boundary(metric)
        if boundary:
            comparison(*(f"{label}: {value}" for label, value in boundary), bold=True)
        # A rounded point estimate cannot describe the independent unit and
        # precision gates for a judge. Preserve both bounds even when they pass.
        rubric = metric.scores is not None and metric.scores.kind == "rubric"
        if compact and metric.scores and metric.scores.kind == "accuracy":
            line("No minimum accuracy required.")
        checks = _check_rows(metric, boundary_shown=bool(boundary), rubric=rubric)
        for row in checks[:2]:
            line(row)
        if position == 0:
            next_step()
        for row in checks[2:]:
            line(row)
        if rubric:
            for note in metric.notes:
                line(note)
        if (
            (rubric or needs_review(metric))
            and metric.explanation
            and (compact or len(ordered) > 1)
        ):
            line(metric.display_explanation)
    # Captured multi-result narratives repeat the counts and first adverse reason.
    if ordered and not compact and (len(ordered) == 1 or view.captured_runs is None):
        line(view.summary)
    shown = (action, lead_finding[1]) if lead_finding else (action,)
    insights = summary_lines(view, shown=shown, repeat_scores=False)
    if insights:
        console.print()
        line("Exploratory observations · policy unchanged", bold=True)
        for label, explanation in insights:
            line(f"{label} · {explanation}")
    console.print()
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
