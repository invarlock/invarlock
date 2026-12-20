"""Concise terminal presentation of a validated, read-only comparison."""

from __future__ import annotations

from collections.abc import Callable

from rich.cells import cell_len
from rich.console import Console

from invarlock.report_comparisons import LINKED_CHANGE_LABELS
from invarlock.report_distributions import percentages
from invarlock.report_explorer import _counts, _label, _timing, opening_findings
from invarlock.report_presentation import (
    UNSIGNED_ACTION,
    MetricView,
    ReportView,
    _interval_summary,
    _result_counts,
    _review_action,
    comparison_label,
    decision_label,
    terminal_text,
)
from invarlock.report_reading import (
    can_summarize_change,
    change_boundary,
    needs_review,
    observation,
)
from invarlock.report_resources import missing_resources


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
    action: str, findings: tuple[tuple[str, str], ...], unsigned: bool
) -> list[tuple[str, bool]]:
    lines = []
    for label, detail in findings:
        lines.extend([(f"{label} · exploratory", True), (detail, False)])
    lines.append((f"Next step: {action}", True))
    if unsigned:
        lines.append((UNSIGNED_ACTION, False))
    return lines


def _additional_result(index: int, metric: MetricView, role: str) -> list[str]:
    lines = [
        f"{index}. {metric.display_name} / {metric.display_scope} ({role}) · {decision_label(metric.decision)}",
        f"{metric.baseline} → {metric.candidate} · {metric.change} · {metric.count} pairs",
    ]
    for check in metric.checks:
        if check.passed is not True:
            lines.append(
                f"{check.display_name} · {check.observed} (required {check.required})"
            )
    return lines


def _show_narrative(view: ReportView, compact: bool) -> bool:
    if compact or not view.metrics:
        return False
    if len(view.metrics) == 1:
        return not view.metrics[0].terminal_notes
    return view.captured_runs is None


def _brief_insights(view: ReportView, shown: tuple[str, ...]) -> list[str]:
    """Keep the most actionable examples, with exact IDs and denominators."""
    lines = []
    for item in view.case_comparisons:
        if item.summary not in shown:
            lines.append(item.summary)
        lines.append(item.note)
        if item.previous_digest:
            if item.kind == "linked":
                groups = dict(item.groups)
                lines.append(
                    " · ".join(
                        f"{label} {len(groups[label]):,}"
                        for label in LINKED_CHANGE_LABELS
                        if label in groups
                    )
                )
            lines.append("Earlier evidence · " + item.previous_digest)
    for metric in view.metrics:
        if cases := metric.cases:
            lines.append(f"{_label(metric)} · {_counts(metric)}")
            rating_notes = {g.text for g in cases.rating_groups}
            for detail in (
                cases.highlight,
                *cases.rating_summaries,
                *cases.transitions[:1],
                *(note for note in cases.notes if note not in rating_notes),
            ):
                if not detail or detail in shown:
                    continue
                if detail.startswith(
                    (
                        "Recorded ",
                        "Reference loss ",
                        "Latency across",
                        "Failure concentration",
                        "Case means use complete ratings.",
                    )
                ):
                    continue
                if ". Cases from" in detail:
                    detail = (
                        detail.partition(". Cases from")[0] + ". Check for correlation."
                    )
                elif detail.startswith("Source sensitivity"):
                    detail = detail.partition("One source")[0].rstrip()
                lines.append(detail)
            for group, finding in zip(
                cases.concentrations[:2], cases.findings[:2], strict=True
            ):
                if finding in shown:
                    continue
                (share,) = percentages(group.lost / group.n)
                lines.append(f"{group.rank} · {group.description} ({share})")
            if cases.shortlist:
                keys = [r.key for r, _ in cases.shortlist]
                lines.append(
                    f"Regression test shortlist · {len(keys)} {'case' if len(keys) == 1 else 'cases'} · First ID {keys[0]}"
                )
        lines.extend(g for g in metric.guidance if g not in shown)
    for r in view.resources:
        if r.change == "Unavailable":
            lines.append(f"{r.name} unavailable · {r.source}")
            if r.issues:
                lines.append(r.gap_examples)
            continue
        lines.append(f"{r.name} · {r.baseline} → {r.candidate} · {r.change}")
        if r.latency_changes and r.paired:
            directions = " · ".join(f"{n:,} {label}" for label, n in r.paired.counts)
            lines.append(directions + " · " + r.paired.summary.partition(" · ")[0])
    if timing := _timing(view):
        lines.append(timing)
    if lines and (missing := missing_resources(view.resources)):
        lines.append(missing)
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
    if identity := comparison_label(view):
        line(identity)
    if view.unsigned:
        line("Unsigned local evidence · Recipient verification unavailable.", bold=True)
    if view.decision_scope:
        line(view.decision_scope)
    if len(view.metrics) > 1:
        line(
            f"{len(view.metrics)} results · {_result_counts(view)}. Scopes may overlap."
        )
    findings = opening_findings(view)
    action = _review_action(view)

    def next_step() -> None:
        for value, bold in _next_step(action, findings, view.unsigned):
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
        if (
            position
            and view.captured_runs
            and not (metric.scores and metric.scores.kind == "rubric")
        ):
            for n, value in enumerate(_additional_result(index, metric, role)):
                line(value, bold=n == 0)
            continue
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
            for note in metric.terminal_notes or metric.notes:
                line(note)
        if (
            (rubric or needs_review(metric))
            and metric.explanation
            and (compact or len(ordered) > 1)
        ):
            line(metric.display_explanation)
    # Captured multi-result narratives repeat the counts and first adverse reason.
    if _show_narrative(view, compact):
        line(view.summary)
    shown = (action, *(detail for _, detail in findings))
    if insights := _brief_insights(view, shown):
        console.print()
        line("Exploratory observations · policy unchanged", bold=True)
        for detail in insights:
            line(detail)
    _assurance(view, console, line, comparison)


def _assurance(
    view: ReportView,
    console: Console,
    line: Callable[..., None],
    comparison: Callable[..., None],
) -> None:
    console.print()
    line("Use --explain for checks, methods and evidence bindings.")
    console.print()
    line(view.title, bold=True)
    line("This report grants no recipient acceptance or release approval.")
    for label, value in view.assurance:
        if label in {"Pack format", "Recorded policy result", "Input checks"}:
            continue
        line(f"{label}: {value}")
    for label, value in view.identity:
        if label in {"Comparison", "Evidence signer"}:
            comparison(f"{label}:", value)
    if any(m.cases and m.cases.shortlist for m in view.metrics):
        line("Use --case-id ID for detail or --insights FILE for the retest list.")
