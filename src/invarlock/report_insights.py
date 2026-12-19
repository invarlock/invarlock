"""Exploratory descriptions of retained pairs. No scorer or policy execution."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Any, NamedTuple

# Bound the embedded index independently of the complete descriptive counts.
MAX_CASES = 5000
MAX_REPORT_CASES = 20000
# Only short categorical labels intended for grouping. Never copy free-form
# context, arbitrary metadata, prompts or answers into the index.
DIMENSIONS = (
    "category",
    "family",
    "language",
    "region",
    "slice",
    "task",
    "difficulty",
    "domain",
    "split",
    "upstream_split",
    "workflow",
    "group",
    "intent",
    "topic",
    "dataset",
    "locale",
    "type",
    "scenario",
    "channel",
    "segment",
)


class Case(NamedTuple):
    key: str
    outcome: str
    baseline: str
    candidate: str
    detail: str = ""


@dataclass(frozen=True)
class CaseReview:
    summary: str
    total: int
    cases: tuple[Case, ...]
    notes: tuple[str, ...] = ()
    # Group membership applies only to the displayed index.
    groups: tuple[tuple[str, tuple[int, ...]], ...] = ()
    patterns: tuple[str, ...] = ()
    highlight: str = ""


def scored_case(
    key: str,
    before: float | None,
    after: float | None,
    higher: bool,
    *,
    detail: str = "",
) -> Case:
    if before is None or after is None:
        return Case(key, "Missing", "—", "—", detail)
    outcome = (
        "Unchanged"
        if before == after
        else "Improved"
        if (after > before) == higher
        else "Regressed"
    )
    a, b = f"{before:.5g}", f"{after:.5g}"
    if a == b and before != after:
        a, b = str(before), str(after)
    return Case(key, outcome, a, b, detail)


def _groups(
    rows: list[Case],
    metadata: dict[str, dict[str, str]],
    display: list[Case],
    slices: list[dict[str, Any]],
) -> tuple[tuple[str, ...], tuple[tuple[str, tuple[int, ...]], ...]]:
    """Find repeat losses in small categorical partitions and their intersections."""
    regressions = {"Lost", "Regressed"}
    losses = sum(row.outcome in regressions for row in rows)
    # Report only concentrations above the overall rate, using the entire
    # retained denominator (including missing cases). These are leads only.
    dimensions: list[str] = []
    if losses >= 2:
        for key in DIMENSIONS:
            values = {m.get(key, "") for m in metadata.values()}
            if 1 < len(values) <= 16 and all(
                isinstance(v, str) and re.fullmatch(r"[\w .-]{1,48}", v) for v in values
            ):
                dimensions.append(key)
                if len(dimensions) == 4:
                    break
    leads: list[tuple[int, int, str, dict[str, str]]] = []
    for fields in [*((k,) for k in dimensions), *combinations(dimensions, 2)]:
        groups: dict[tuple[str, ...], Counter[str]] = {}
        for row in rows:
            values_tuple = tuple(metadata[row.key][k] for k in fields)
            groups.setdefault(values_tuple, Counter())[row.outcome] += 1
        for values_tuple, counts in groups.items():
            n = counts.total()
            lost = counts["Lost"] + counts["Regressed"]
            gained = counts["Gained"] + counts["Improved"]
            if lost < 2 or lost <= gained or lost * len(rows) <= losses * n:
                continue
            where = dict(zip(fields, values_tuple, strict=True))
            label = " + ".join(f"{k}={v}" for k, v in where.items())
            leads.append(
                (
                    lost - gained,
                    lost,
                    f"{label} · {lost:,} regressed, {gained:,} improved in {n:,} pairs",
                    where,
                )
            )
    findings: list[str] = []
    selected: list[tuple[str, tuple[int, ...]]] = []

    def include(label: str, where: dict[str, str]) -> bool:
        indices = tuple(
            i
            for i, r in enumerate(display)
            if all(metadata[r.key].get(k) == v for k, v in where.items())
        )
        if indices and not any(indices == s for _, s in selected):
            selected.append((label, indices))
            return True
        # Never discard a finding because its members fell outside the index.
        return len(display) != len(rows)

    # Prefer larger net counts of worsened cases. Groups can overlap.
    for _, _, label, where in sorted(leads, key=lambda x: (-x[0], -x[1], x[2])):
        if include(label.split(" · ")[0], where):
            findings.append(label)
        if len(findings) == 3:
            break
    for subset in slices[:24]:
        include("Slice · " + subset["name"], subset["where"])
    return tuple(findings), tuple(selected)


def review_cases(
    rows: list[Case],
    *,
    metadata: dict[str, dict[str, str]] | None = None,
    slices: list[dict[str, Any]] | None = None,
    limit: int = MAX_CASES,
    notes: tuple[str, ...] = (),
    highlight: str = "",
) -> CaseReview:
    counts = Counter(r.outcome for r in rows)
    order = (
        "Regressed",
        "Lost",
        "Missing",
        "Changed",
        "Improved",
        "Gained",
        "Both missed",
        "Both matched",
        "Unchanged",
    )
    priority = {label: i for i, label in enumerate(order)}
    ordered = sorted(rows, key=lambda r: (priority[r.outcome], r.key))
    # Preserve the established missing-ID preview limit.
    display: list[Case] = []
    missing = 0
    for row in ordered:
        if len(display) >= limit:
            break
        if row.outcome == "Missing":
            missing += 1
            if missing > 20:
                continue
        display.append(row)
    recurring = Counter(
        (r.outcome, r.detail)
        for r in ordered
        if r.outcome in ("Lost", "Regressed", "Changed") and r.detail
    )
    notes += tuple(
        f"{detail} in {n:,} of {counts[outcome]:,} {outcome.lower()} cases."
        for (outcome, detail), n in recurring.most_common(3)
        if n >= 2 and not (outcome == "Lost" and detail == "Trailing punctuation only")
    )
    summary = " · ".join(f"{counts[k]:,} {k.lower()}" for k in order if counts[k])
    patterns, groups = (
        _groups(rows, metadata, display, slices or []) if metadata else ((), ())
    )
    return CaseReview(
        summary, len(rows), tuple(display), notes, groups, patterns, highlight
    )


def evidence_gaps(
    total: int,
    minimum: int,
    missing: int,
    *,
    width: float | None = None,
    maximum: float | None = None,
    unit: str = "",
) -> tuple[str, ...]:
    advice = []
    if missing:
        label = "result" if missing == 1 else "results"
        advice.append(
            f"Review {missing:,} missing {label} in the retained schedule. Keep the original attempts."
        )
    if minimum > total:
        advice.append(
            f"Plan a new schedule with at least {minimum:,} pairs ({minimum - total:,} more than the {total:,} included). Other checks still apply."
        )
    if (
        width is not None
        and maximum is not None
        and width > maximum
        and math.isfinite(width)
    ):
        advice.append(
            f"Interval width {width:.5g} {unit} exceeds {maximum:.5g} {unit}. Plan a wider sample of independent cases. The required count depends on their variation."
        )
    return tuple(advice)


def judge_review(
    plan: dict[str, Any],
    policy: dict[str, Any],
    analysis: dict[str, Any],
    trials: list[dict[str, Any]],
    metadata: dict[str, dict[str, str]],
) -> tuple[CaseReview, tuple[str, ...]]:
    from fractions import Fraction

    from invarlock.judge_measurements.analysis import decode_analysis_policy
    from invarlock.judge_measurements.contracts import JudgeMeasurementContractError
    from invarlock.judge_measurements.precision import plan_precision

    counts = analysis["counts"]
    values: dict[tuple[str, str], list[Fraction]] = {}
    for trial in trials:
        if trial["status"] == "complete":
            values.setdefault((trial["case_id"], trial["side"]), []).append(
                Fraction(trial["parse"]["value"])
            )

    def mean(case: str, side: str) -> float | None:
        scores = values.get((case, side), [])
        return (
            float(sum(scores) / len(scores))
            if len(scores) == counts["repetitions"]
            else None
        )

    rows = [
        scored_case(
            c, mean(c, "baseline"), mean(c, "subject"), policy["direction"] == "higher"
        )
        for c in metadata
    ]
    notes = (
        "Case means use complete ratings. The policy weights independent units equally. Repeats do not add units.",
    )
    advice = []
    if analysis["decision"] == "insufficient_evidence":
        incomplete = counts["expected_trials"] - counts["completed_trials"]
        if incomplete:
            advice.append(
                f"Review {incomplete:,} missing or incomplete ratings before interpreting the bounds."
            )
        try:
            decoded = decode_analysis_policy(policy, plan=plan)  # type: ignore[arg-type]
        except JudgeMeasurementContractError:
            advice.append(
                "No width forecast available. Check the binding between the plan and analysis policy."
            )
            return review_cases(rows, metadata=metadata, notes=notes), tuple(advice)
        precision = plan_precision(plan, decoded)  # type: ignore[arg-type]
        forecasts = [precision["paired_effect"]]
        if policy["subject_bound"] is not None:
            forecasts.append(precision["subject_score"])
        targets = [f["units_for_guaranteed_width"] for f in forecasts]
        complete = counts["complete_units"]
        advice.append(
            f"Complete independent units · {complete:,} observed, {policy['minimum_units']:,} required."
        )
        if None in targets:
            advice.append(
                f"No worst-case width guarantee found through {precision['unit_search_limit']:,} units. Revisit the design before collection."
            )
        else:
            target = max(policy["minimum_units"], *targets)
            advice.append(
                f"Plan for {target:,} complete independent units ({max(0, target - complete):,} more than this sample) to meet the count and worst-case width limits under this design. A pass still depends on scores."
            )
    return review_cases(rows, metadata=metadata, notes=notes), tuple(advice)
