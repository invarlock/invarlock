"""Generate only local, positional links. Identifiers never become URL parameters."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator

from invarlock.report_analysis import LOSS
from invarlock.report_insights import CaseReview
from invarlock.report_presentation import ReportView, escape

SHORTLIST = "Regression test shortlist"
REPEATED = "Recurring answer"
TRANSITION = "Frequent transition"
SENSITIVE = "Formatting differences"
PUNCTUATION = "Punctuation-only changes"
MISSED = "Candidate misses"
SLOW = "Slower cases"
CHANGED = "Changed outputs"
VARIABLE = "Variable ratings"
SLOWER = "Slower regressions"
LOSSES = "Regressions"
MISSING = "Missing results"
OUTLIERS = "Extreme changes"


def _recurring_outputs(
    cases: CaseReview, affected: tuple[int, ...]
) -> Iterator[tuple[str, tuple[int, ...]]]:
    """Resolve ties in the same population order as the repeated-change summary."""
    rows = cases.population
    leading = Counter(o.after for i in affected if (o := rows[i].output)).most_common(1)
    if not leading:
        return
    answer, _ = leading[0]
    yield (
        REPEATED,
        tuple(i for i in affected if (o := rows[i].output) and o.after == answer),
    )
    if len(cases.transitions) > 1:
        pair, _ = Counter(o[:2] for i in affected if (o := rows[i].output)).most_common(
            1
        )[0]
        yield (
            TRANSITION,
            tuple(i for i in affected if (o := rows[i].output) and o[:2] == pair),
        )


def _sensitive_rules(cases: CaseReview) -> dict[str, list[int]]:
    """Count each case once per rule, even if several fields matched it."""
    rules: dict[str, list[int]] = {}
    for i, row in enumerate(cases.population):
        for label in row.sensitive:
            members = rules.setdefault(label, [])
            if not members or members[-1] != i:
                members.append(i)
    return rules


def _selection_filters(
    cases: CaseReview, view: ReportView
) -> Iterator[tuple[str, tuple[int, ...]]]:
    """Translate case IDs to positions in the complete population."""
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
            yield (
                label,
                tuple(i for i, r in enumerate(cases.population) if r.key in keys),
            )


def filters(cases: CaseReview, view: ReportView) -> dict[str, tuple[int, ...]]:
    rows = cases.population
    groups = dict(cases.groups)
    groups.update((note.label, note.members) for note in cases.linked_notes)
    for resource in view.resources:
        if resource.issues:
            affected_ids = {issue.id for issue in resource.issues}
            groups[resource.name + " · measurement gaps"] = tuple(
                i for i, r in enumerate(rows) if r.key in affected_ids
            )
    groups[MISSED] = tuple(
        i for i, r in enumerate(rows) if r.outcome in ("Lost", "Both missed")
    )
    changed = tuple(i for i, r in enumerate(rows) if r.outcome == "Changed")
    groups[CHANGED] = changed
    rules = _sensitive_rules(cases)
    for rule in sorted(rules):
        groups[rule.capitalize()] = tuple(rules[rule])

    groups[PUNCTUATION] = tuple(
        i
        for i, r in enumerate(rows)
        if r.outcome in ("Lost", "Gained")
        and (
            "trailing punctuation" in r.sensitive
            or (not r.sensitive and r.detail.startswith("Trailing punctuation only"))
        )
    )
    for g in cases.concentrations:
        if g.label in groups:
            ids = tuple(i for i in groups[g.label] if rows[i].outcome in LOSS)
            if ids:
                groups[g.label + " · losses"] = ids
    lost = tuple(i for i, r in enumerate(rows) if r.outcome in LOSS)
    if lost:
        groups[LOSSES] = lost
    if cases.transitions:
        groups.update(_recurring_outputs(cases, lost or changed))
    timing = next(
        (r.latency_changes for r in view.resources if r.latency_changes), None
    )
    if timing:
        groups[SLOW] = tuple(i for i, r in enumerate(rows) if timing.get(r.key, 0) > 0)
        groups[SLOWER] = tuple(i for i in lost if timing.get(rows[i].key, 0) > 0)
    groups.update(_selection_filters(cases, view))
    groups[MISSING] = tuple(i for i, r in enumerate(rows) if r.outcome == "Missing")
    if rules or cases.highlight:
        groups[SENSITIVE] = tuple(
            i for i, r in enumerate(rows) if r.sensitive or r.detail.endswith(" only")
        )
    # Keep current links stable. Earlier evidence is listed first in the report
    # but its positional filters must come after the current metric comparison.
    extra = [note.label for note in cases.rating_groups]
    extra.extend(
        label for item in reversed(view.case_comparisons) for label, _ in item.groups
    )
    for label in extra:
        if label in groups:
            groups[label] = groups.pop(label)
    groups.update((note.label, note.members) for note in cases.consistency_groups)
    return {label: ids for label, ids in groups.items() if ids}


def note_target(cases: CaseReview, note: str) -> str:
    for finding in (*cases.linked_notes, *cases.consistency_groups):
        if note == finding.text:
            return finding.label
    if note.startswith("Repeatability"):
        return VARIABLE
    if note.startswith("The candidate missed"):
        return MISSED
    if note.startswith("Ignoring "):
        return (
            note.split(" gives ", 1)[0]
            .split(" reverses ", 1)[0]
            .removeprefix("Ignoring ")
            .capitalize()
        )
    if note.startswith("Confirm which formatting"):
        return SENSITIVE
    if note.startswith("Only trailing punctuation"):
        return PUNCTUATION
    if note.startswith("Output differences"):
        return CHANGED
    return ""


def jump(
    index: int,
    groups: dict[str, tuple[int, ...]],
    name: str,
    caption: str = "Inspect cases",
    *,
    companion: bool = False,
) -> str:
    if name not in groups:
        return ""
    n = len(groups[name])
    count = f"{n:,} cases" if n != 1 else "1 case"
    page = "technical-report.html" if companion else ""
    return f' <a class="case-link" href="{page}#cases-{index}?g={list(groups).index(name) + 1}" aria-label="{escape(caption)} · {escape(name)} · {count}">{escape(caption)}</a>'


def result_links(view: ReportView) -> dict[int, str]:
    """Connect policy findings to the corresponding overall or slice population."""
    from invarlock.report_explorer import interactive

    indices = {
        m.name: (i, filters(m.cases, view))
        for i, m in enumerate(view.metrics, 1)
        if m.cases and interactive(view, m)
    }
    result = {}
    for i, m in enumerate(view.metrics, 1):
        if m.name not in indices:
            continue
        index, groups = indices[m.name]
        if not m.cases:
            result[i] = jump(index, groups, "Slice · " + m.scope, "Inspect slice")
        elif m.decision == "insufficient_evidence" and MISSING in groups:
            result[i] = jump(index, groups, MISSING, "Inspect missing")
        elif m.decision in ("fail", "regression") and LOSSES in groups:
            result[i] = jump(index, groups, LOSSES, "Inspect losses")
        else:
            result[i] = (
                f' <a class="case-link" href="#cases-{index}?">Inspect all {m.cases.total:,} cases</a>'
            )
    return result


def action_link(view: ReportView, action: str, result: int | None = None) -> str:
    for index, m in enumerate(view.metrics, 1):
        if result != index and (
            result is not None or not m.required or m.decision != view.decision
        ):
            continue
        cases = m.cases
        if not cases or cases.action != action:
            continue
        if cases.action_key:
            pos = next(
                i
                for i, r in enumerate(cases.population, 1)
                if r.key == cases.action_key
            )
            return f' <a class="case-link" href="#cases-{index}?r={pos}">Inspect this case</a>'
        if cases.highlight:
            return jump(
                index, filters(cases, view), note_target(cases, cases.highlight)
            )
    return ""


def lead_link(view: ReportView, detail: str, *, companion: bool = False) -> str:
    if any(item.summary == detail for item in view.case_comparisons):
        page = "technical-report.html" if companion else ""
        return f' <a href="{page}#case-review">Review cases</a>'
    for index, metric in enumerate(view.metrics, 1):
        cases = metric.cases
        if not cases:
            continue
        if detail == cases.rating_summary and cases.rating_groups:
            group = cases.rating_groups[0]
            direction = (
                "lower"
                if (cases.population[group.members[0]].delta or 0) < 0
                else "higher"
            )
            return jump(
                index,
                filters(cases, view),
                group.label,
                f"Inspect {direction} ratings",
                companion=companion,
            )
        elif detail == cases.highlight:
            label = note_target(cases, detail) or SENSITIVE
        elif detail in cases.transitions:
            label = REPEATED
        elif detail in cases.findings:
            label = (
                cases.concentrations[cases.findings.index(detail)].label + " · losses"
            )
        else:
            continue
        return jump(index, filters(cases, view), label, companion=companion)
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
