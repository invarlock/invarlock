"""Local presentation data. No raw answers, references or arbitrary metadata."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import replace
from typing import Any

from invarlock.report_analysis import rate_range
from invarlock.report_comparisons import metric_comparison
from invarlock.report_insights import Case
from invarlock.report_presentation import CaseComparison, MetricView, ReportView


def _comparison_filters(
    metric: MetricView, comparisons: tuple[CaseComparison, ...]
) -> MetricView:
    """Bind each filter once, in the display order of its own metric."""
    cases = metric.cases
    if not cases:
        return metric
    groups = []
    for comparison in comparisons:
        if comparison.applies_to(metric):
            for label, ids in comparison.groups:
                members = set(ids)
                indices = tuple(
                    i for i, row in enumerate(cases.population) if row.key in members
                )
                if indices:
                    groups.append((label, indices))
    if not groups:
        return metric
    return replace(metric, cases=replace(cases, groups=cases.groups + tuple(groups)))


def bind_report(
    view: ReportView,
    digest: str,
    requested: tuple[str, ...],
    previous: CaseComparison | None = None,
) -> ReportView:
    """Select from all retained rows, including IDs beyond the HTML preview."""
    if len(requested) > 50 or len(requested) != len(set(requested)):
        raise ValueError("Choose up to 50 unique --case-id values")
    if requested:
        # The same ID can appear in several metrics, or in only one slice.
        # Keep just the requested IDs we have yet to find.
        missing = set(requested)
        for metric in view.metrics:
            if metric.cases:
                missing.difference_update(row.key for row in metric.cases.population)
                if not missing:
                    break
        if missing:
            raise ValueError(
                "Requested case IDs are unavailable in the retained results"
            )
    comparisons = tuple(
        c for c in (previous, metric_comparison(view.metrics)) if c is not None
    )
    return replace(
        view,
        evidence_digest=digest,
        selected_ids=requested,
        case_comparisons=comparisons,
        metrics=tuple(_comparison_filters(m, comparisons) for m in view.metrics)
        if comparisons
        else view.metrics,
    )


def selected_cases(view: ReportView) -> list[tuple[str, Case]]:
    if not view.selected_ids:
        return []
    wanted = set(view.selected_ids)
    result: list[tuple[str, Case]] = []
    for metric in view.metrics:
        if metric.cases:
            by_id = {
                row.key: row for row in metric.cases.population if row.key in wanted
            }
            if by_id:
                label = metric.display_name
                result.extend(
                    (label, by_id[key]) for key in view.selected_ids if key in by_id
                )
    return result


def retest(view: ReportView) -> dict[str, Any]:
    """Bind suggested IDs to the exact comparison. This is never a policy input."""
    return {
        "purpose": "Targeted retest only. Keep the full schedule for policy evaluation.",
        "evidence_digest": view.evidence_digest or None,
        "comparison": dict(view.identity).get("Comparison"),
        "runs": list(view.captured_runs or ()),
        "retest": [
            {"metric": m.name, "scope": m.scope, "id": r.key, "reason": reason}
            for m in view.metrics
            if m.cases
            for r, reason in m.cases.shortlist
        ],
    }


def _case(row: Case) -> dict[str, Any]:
    return {
        "id": row.key,
        "outcome": row.outcome,
        "baseline": row.baseline,
        "candidate": row.candidate,
        "delta": row.delta
        if row.delta is not None and math.isfinite(row.delta)
        else None,
        "detail": row.detail,
    }


def insights(view: ReportView) -> dict[str, Any]:
    """Return a fresh, JSON-safe view independent of visible filters or selected IDs."""
    from invarlock.report_explorer import reading

    metrics = []
    for m in view.metrics:
        cases = m.cases
        rows = cases.population if cases else ()
        metrics.append(
            {
                "metric": m.name,
                "scope": m.scope,
                "required": m.required,
                "decision": m.decision,
                "baseline": m.baseline,
                "candidate": m.candidate,
                "change": m.change,
                "checks": [
                    {
                        "name": c.name,
                        "observed": c.observed,
                        "required": c.required,
                        "passed": c.passed,
                    }
                    for c in m.checks
                ],
                "findings": list(reading(m)),
                "next_check": cases.action if cases else "",
                "counts": dict(Counter(r.outcome for r in rows)),
                "cases": [_case(r) for r in rows],
                "variable_ratings": list(cases.variable) if cases else [],
                **(
                    {"judge_consistency": cases.judge_consistency.as_dict()}
                    if cases and cases.judge_consistency
                    else {}
                ),
                **(
                    {
                        "rating_changes": {
                            g.label: [rows[i].key for i in g.members]
                            for g in cases.rating_groups
                        }
                    }
                    if cases and cases.rating_groups
                    else {}
                ),
                "groups": [
                    {
                        "label": g.label,
                        "rank": g.rank,
                        "regressed": g.lost,
                        "improved": g.gained,
                        "pairs": g.n,
                        "wilson_95": list(rate_range(g.lost, g.n)),
                    }
                    for g in cases.concentrations
                ]
                if cases
                else [],
            }
        )
    return {
        **retest(view),
        "decision": view.decision,
        "exploratory": True,
        **(
            {
                "case_comparisons": [
                    {
                        "kind": c.kind,
                        "summary": c.summary,
                        "note": c.note,
                        "record_count": c.record_count,
                        "excluded": c.excluded,
                        "metrics": list(c.metrics),
                        "groups": {label: list(ids) for label, ids in c.groups},
                        "previous_digest": c.previous_digest or None,
                    }
                    for c in view.case_comparisons
                ]
            }
            if view.case_comparisons
            else {}
        ),
        "metrics": metrics,
        "resources": [
            {
                "name": r.name,
                "source": r.source,
                "issues": [issue._asdict() for issue in r.issues],
                "baseline": r.baseline,
                "candidate": r.candidate,
                "change": r.change,
                "unit": r.unit,
                "latency_changes": dict(r.latency_changes or {}),
                "summary": r.paired.summary if r.paired else "",
                "directions": dict(r.paired.counts) if r.paired else {},
                "timing_reversal": r.timing_reversal,
            }
            for r in view.resources
        ],
    }


def export_insights(view: ReportView) -> bytes:
    return json.dumps(
        insights(view),
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
