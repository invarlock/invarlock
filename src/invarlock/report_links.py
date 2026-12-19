"""Generate only local, positional links. Identifiers never become URL parameters."""

from __future__ import annotations

import math
from collections import Counter

from invarlock.report_analysis import LOSS
from invarlock.report_insights import CaseReview
from invarlock.report_presentation import ReportView, escape

SHORTLIST = "Regression test shortlist"
REPEATED = "Recurring answer"
TRANSITION = "Frequent transition"
SENSITIVE = "Formatting differences"
VARIABLE = "Variable ratings"
SLOWER = "Slower regressions"
LOSSES = "Regressions"
MISSING = "Missing results"
OUTLIERS = "Extreme changes"


def filters(cases: CaseReview, view: ReportView) -> dict[str, tuple[int, ...]]:
    rows = cases.cases
    groups = dict(cases.groups)
    for g in cases.concentrations:
        if g.label in groups:
            ids = tuple(i for i in groups[g.label] if rows[i].outcome in LOSS)
            if ids:
                groups[g.label + " · losses"] = ids
    lost = [i for i, r in enumerate(rows) if r.outcome in LOSS]
    if lost:
        groups[LOSSES] = tuple(lost)
    affected = lost or [i for i, r in enumerate(rows) if r.outcome == "Changed"]
    if cases.transitions:
        # Use the same full-population ordering as the concentration summary.
        outputs = [
            r.output
            for r in cases.population
            if r.output and (r.outcome in LOSS if lost else r.outcome == "Changed")
        ]
        if outputs:
            answer = Counter(o.after for o in outputs).most_common(1)[0][0]
            pair = Counter(o[:2] for o in outputs).most_common(1)[0][0]
            groups[REPEATED] = tuple(
                i for i in affected if (o := rows[i].output) and o.after == answer
            )
            if len(cases.transitions) > 1:
                groups[TRANSITION] = tuple(
                    i for i in affected if (o := rows[i].output) and o[:2] == pair
                )
    timing = next(
        (r.latency_changes for r in view.resources if r.latency_changes), None
    )
    if timing:
        groups[SLOWER] = tuple(i for i in lost if timing.get(rows[i].key, 0) > 0)
    picks = {r.key for r, _ in cases.shortlist}
    variable = set(cases.variable)
    extremes = {
        key
        for resource in view.resources
        if resource.paired
        for key in resource.paired.extremes
    }
    if cases.scores:
        extremes.update(cases.scores.extremes)
    for label, keys in ((SHORTLIST, picks), (VARIABLE, variable), (OUTLIERS, extremes)):
        if keys:
            groups[label] = tuple(i for i, r in enumerate(rows) if r.key in keys)
    groups[MISSING] = tuple(i for i, r in enumerate(rows) if r.outcome == "Missing")
    if cases.highlight:
        groups[SENSITIVE] = tuple(
            i for i, r in enumerate(rows) if r.detail.endswith(" only")
        )
    return {label: ids for label, ids in groups.items() if ids}


def jump(
    index: int,
    groups: dict[str, tuple[int, ...]],
    name: str,
    caption: str = "Inspect cases",
) -> str:
    if name not in groups:
        return ""
    return f' <a class="case-link" href="#cases-{index}?g={list(groups).index(name) + 1}">{caption}</a>'


def lead_link(view: ReportView, detail: str) -> str:
    for index, metric in enumerate(view.metrics, 1):
        cases = metric.cases
        if not cases:
            continue
        if detail == cases.highlight:
            label = SENSITIVE
        elif detail in cases.transitions:
            label = REPEATED
        elif detail in cases.findings:
            label = (
                cases.concentrations[cases.findings.index(detail)].label + " · losses"
            )
        else:
            continue
        return jump(index, filters(cases, view), label)
    return ""


def scatter(view: ReportView, cases: CaseReview) -> str:
    """Bin all complete points so dense comparisons have bounded, legible SVG."""
    timing = next((r for r in view.resources if r.latency_changes), None)
    if not timing or not timing.latency_changes:
        return ""
    points = [
        (timing.latency_changes[c.key], c.delta)
        for c in cases.population
        if c.key in timing.latency_changes
        and c.delta is not None
        and math.isfinite(c.delta)
    ]
    if len(points) < 2:
        return ""
    xs, ys = zip(*points, strict=True)
    mx, my = max(map(abs, xs)), max(map(abs, ys))
    if not mx or not my:
        return ""
    bins = Counter((round(x / mx * 38), round(y / my * 15)) for x, y in points)
    dots = "".join(
        f'<circle cx="{240 + 5 * x}" cy="{105 - 5 * y}" r="{min(9, 2.1 + math.log2(n)):.2f}"><title>{n:,} pairs</title></circle>'
        for (x, y), n in sorted(bins.items())
    )
    return (
        '<figure class="joint"><figcaption><strong>Quality and latency by case</strong> · '
        f"{len(points):,} pairs with both changes</figcaption>"
        f'<svg viewBox="0 0 480 235" role="img" aria-label="Candidate minus baseline. Horizontal range plus or minus {mx:.4g} {escape(timing.unit)}. Vertical range plus or minus {my:.4g} in metric units.">'
        '<path d="M50 105H430M240 30V180" stroke="currentColor" stroke-dasharray="4 3"/>'
        f'<g fill="#195687" fill-opacity=".78">{dots}</g>'
        f'<g font-size="16" fill="currentColor"><text x="240" y="18" text-anchor="middle">Metric +{my:.4g}</text>'
        f'<text x="240" y="222" text-anchor="middle">−{my:.4g}</text>'
        f'<text x="5" y="210">−{mx:.4g} {escape(timing.unit)}</text><text x="475" y="210" text-anchor="end">+{mx:.4g} {escape(timing.unit)}</text></g></svg>'
        "<p>Changes from baseline. Right is slower. Up is a higher metric value. Dashed lines mark zero. Larger circles group more nearby pairs.</p></figure>"
    )
