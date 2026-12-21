"""Descriptive comparisons of aligned observations, independent of policy."""

from __future__ import annotations

from typing import TYPE_CHECKING

from invarlock.report_analysis import LOSS
from invarlock.report_presentation import CaseComparison, MetricView

if TYPE_CHECKING:
    from invarlock.report_trajectory import Trajectory


def _distinct_metrics(metrics: tuple[MetricView, ...]) -> list[MetricView]:
    """Keep the first scored view per measurement unless alignment is ambiguous."""
    eligible = [
        m
        for m in metrics
        if m.cases
        and (m.scope == "overall" or (m.scores and m.scores.kind == "rubric"))
    ]
    if len(eligible) < 2:
        return []
    measurements: dict[tuple[str, str], str] = {}
    selected = []
    for metric in eligible:
        assert metric.cases
        key = metric.scoring_key or (
            ("score", metric.measurement_key)
            if metric.measurement_key
            else ("metric", metric.name)
        )
        direction = metric.scores.direction if metric.scores else ""
        if key in measurements:
            # A score cannot vote in both directions. Never pick by policy order.
            if direction != measurements[key]:
                return []
            continue
        rows = metric.cases.population
        if not any(row.delta is not None for row in rows):
            continue
        if len(rows) != len({row.key for row in rows}):
            return []
        measurements[key] = direction
        selected.append(metric)
    return selected


def metric_comparison(metrics: tuple[MetricView, ...]) -> CaseComparison | None:
    """Count cases once across distinct scored metrics, respecting their directions."""
    selected = _distinct_metrics(metrics)
    if len(selected) < 2:
        return None
    names = tuple(metric.name for metric in selected)
    # Per ID: number of scored metrics, improvements and declines.
    counts: dict[str, list[int]] = {}
    for metric in selected:
        assert metric.cases
        for row in metric.cases.population:
            entry = counts.setdefault(row.key, [0, 0, 0])
            if row.delta is not None:
                entry[0] += 1
                entry[1] += row.outcome in {"Improved", "Gained"}
                entry[2] += row.outcome in LOSS

    mixed, shared = [], []
    n = 0
    for case, (available, gains, losses) in counts.items():
        if available == len(names):
            n += 1
            if gains and losses:
                mixed.append(case)
            if losses > 1:
                shared.append(case)
    if not mixed and not shared:
        return None
    unit = "case" if n == 1 else "cases"
    parts = []
    groups = []
    if mixed:
        parts.append(
            f"{len(mixed):,} of {n:,} {unit} improved on one metric and declined on another."
        )
        groups.append(("Opposite directions", tuple(sorted(mixed))))
    if shared:
        count = f"{len(shared):,}" if mixed else f"{len(shared):,} of {n:,} {unit}"
        parts.append(f"{count} declined on multiple metrics.")
        groups.append(("Multiple declines", tuple(sorted(shared))))
    excluded = len(counts) - n
    note = f"Complete scores across {len(names):,} overall metrics."
    if excluded:
        note += f" {excluded:,} excluded for incomplete scores."
    if len(names) > 2 and mixed and shared:
        note += " Groups can overlap."
    return CaseComparison(
        "metrics",
        "Changes across metrics",
        " ".join(parts),
        note,
        n,
        tuple(groups),
        names,
        excluded,
    )


_PATHS = {
    "101": "Earlier loss recovered",
    "100": "Earlier loss persisted",
    "010": "Earlier gain reversed",
    "011": "Earlier gain persisted",
    "110": "New loss",
    "001": "New gain",
    "111": "Matched throughout",
    "000": "Missed throughout",
}
# The linked summary already covers earlier losses. Show earlier gains and new changes.
LINKED_CHANGE_LABELS = tuple(_PATHS[path] for path in ("010", "011", "110", "001"))
_PAIRS = {"10": "Lost", "01": "Gained", "11": "Both matched", "00": "Both missed"}


def evidence_comparison(trace: Trajectory, digest: str) -> CaseComparison:
    """Keep separate pack identities. A shared observation is not an extra sample."""
    n = trace.record_count
    p = trace.paths
    if trace.kind == "repeated":
        title = "Repeated evidence"
        summary = (
            "Both reports contain the same paired observation. Count this case once."
            if n == 1
            else f"Both reports contain the same {n:,} paired observations. Count these cases once."
        )
        labels = _PAIRS
        note = "Matching observations cannot establish independent replication."
    else:
        title = "Earlier and current exact matches"
        recovered, persisted = len(p["101"]), len(p["100"])
        lost = recovered + persisted
        summary = (
            f"{recovered:,} of {lost:,} earlier {'loss' if lost == 1 else 'losses'} recovered. {persisted:,} persisted."
            if lost
            else "There were no earlier losses."
        )
        endpoints = sum(len(ids) for path, ids in p.items() if path[0] != path[-1])
        summary += f" The first and last match results differ on {endpoints:,} of {n:,} {'case' if n == 1 else 'cases'}."
        labels = _PATHS
        note = "The earlier candidate and current baseline share the same case observations. These paths do not identify the cause of any change."
    if trace.runtime_changed:
        note += " The recorded runtime differs."
    if trace.revision_changed:
        note += " The checkpoint tree matches but revision metadata differs."
    note += " Each policy decision stands separately."
    groups = tuple((name, p[bits]) for bits, name in labels.items() if bits in p)
    return CaseComparison(
        trace.kind,
        title,
        summary,
        note,
        n,
        groups,
        previous_digest=digest,
    )
