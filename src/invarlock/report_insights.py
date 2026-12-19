"""Exploratory descriptions of retained pairs. No scorer or policy execution."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from invarlock.report_analysis import (
    SOURCE_FIELDS,
    Case,
    concentration,
    coverage_notes,
    rate_range,
    repeatability,
)
from invarlock.report_distributions import Distribution, distribution, percentages
from invarlock.report_outputs import OutputDiff, repeated_changes
from invarlock.report_resources import Resource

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


@dataclass(frozen=True)
class Concentration:
    label: str
    lost: int
    gained: int
    n: int
    examples: tuple[str, ...]
    rank: str

    @property
    def description(self) -> str:
        return f"{self.label} · {self.lost:,} regressed, {self.gained:,} improved in {self.n:,} pairs"


@dataclass(frozen=True)
class CaseReview:
    summary: str
    total: int
    cases: tuple[Case, ...]
    notes: tuple[str, ...] = ()
    # Group membership applies only to the displayed index.
    groups: tuple[tuple[str, tuple[int, ...]], ...] = ()
    concentrations: tuple[Concentration, ...] = ()
    highlight: str = ""
    transitions: tuple[str, ...] = ()
    shortlist: tuple[tuple[Case, str], ...] = ()
    scores: Distribution | None = None
    action: str = ""
    overall_rate: float = 0
    retained: tuple[Case, ...] = ()
    variable: tuple[str, ...] = ()
    reconciled: bool = False

    @property
    def population(self) -> tuple[Case, ...]:
        return self.retained or self.cases

    @property
    def patterns(self) -> tuple[str, ...]:
        return tuple(g.description for g in self.concentrations)

    @property
    def findings(self) -> tuple[str, ...]:
        findings = []
        for g in self.concentrations:
            group, overall = percentages(g.lost / g.n, self.overall_rate, digits=2)
            low, high = rate_range(g.lost, g.n)
            # With all losses the Wilson upper endpoint is exactly one.
            lower, upper = percentages(low, 1.0 if g.lost == g.n else high)
            findings.append(
                f"{g.rank} · {g.description} ({group} vs {overall} overall) "
                f"· 95% reference range {lower}–{upper}"
            )
        return tuple(findings)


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
    return Case(key, outcome, a, b, detail, after - before)


def _groups(
    rows: list[Case],
    metadata: dict[str, dict[str, str]],
    display: list[Case],
    slices: list[dict[str, Any]],
) -> tuple[tuple[Concentration, ...], tuple[tuple[str, tuple[int, ...]], ...]]:
    """Find repeat losses in small categorical partitions and their intersections."""
    regressions = {"Lost", "Regressed"}
    loss_ids = {row.key for row in rows if row.outcome in regressions}
    losses = len(loss_ids)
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
    leads: list[tuple[int, int, int, str, dict[str, str]]] = []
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
                    lost,
                    gained,
                    n,
                    label,
                    where,
                )
            )
    findings: list[Concentration] = []
    selected: list[tuple[str, tuple[int, ...]]] = []

    def include(label: str, where: dict[str, str]) -> None:
        indices = tuple(
            i
            for i, r in enumerate(display)
            if all(metadata[r.key].get(k) == v for k, v in where.items())
        )
        if indices and not any(indices == s for _, s in selected):
            selected.append((label, indices))

    # Reserve room for a high-rate single group even when large or intersecting
    # groups account for more losses. Rank on the full population, never the index.
    by_count = sorted(leads, key=lambda x: (x[1] - x[0], -x[0], x[3]))
    by_rate = sorted(leads, key=lambda x: (-x[0] / x[2], -x[0], x[3]))
    chosen: set[tuple[str, ...]] = set()
    for rank, candidates in (
        ("Largest net loss", by_count[:1]),
        ("High rate", [lead for lead in by_rate if len(lead[4]) == 1][:1]),
        ("High rate", by_rate[:1]),
        ("Net losses", by_count),
    ):
        for lost, gained, n, label, where in candidates:
            members = tuple(
                sorted(
                    r.key
                    for r in rows
                    if all(metadata[r.key].get(k) == v for k, v in where.items())
                )
            )
            if members in chosen:
                continue
            chosen.add(members)
            include(label, where)
            examples = tuple(k for k in members if k in loss_ids)[:5]
            findings.append(Concentration(label, lost, gained, n, examples, rank))
            if len(findings) == 3:
                break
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
    outputs: dict[str, OutputDiff] | None = None,
    resources: tuple[Resource, ...] = (),
    measurement: bool = False,
    variable: tuple[str, ...] = (),
    reconciled: bool = False,
    unit: str = "score",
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
    concentrations, groups = (
        _groups(rows, metadata, display, slices or []) if metadata else ((), ())
    )
    outputs = outputs or {}
    losses = {r.key: r for r in ordered if r.outcome in ("Lost", "Regressed")}
    changed = [r.key for r in ordered if r.outcome == "Changed"]
    transitions, examples = repeated_changes(
        list(losses) or changed, outputs, scored=bool(losses)
    )
    if metadata and (warning := _dependence(metadata)):
        notes += (warning,)
    latency = next((r.latency_changes for r in resources if r.latency_changes), None)
    if latency and not measurement:
        notes += _latency_joint(ordered, latency)
    deltas = {r.key: r.delta for r in ordered if r.delta is not None}
    scores = None
    if not measurement and deltas and len(set(deltas.values())) > 1:
        scores = distribution(deltas, unit)

    def enrich(r: Case) -> Case:
        if r.outcome == "Missing":
            return r
        return r._replace(output=outputs.get(r.key))

    if metadata:
        notes += coverage_notes(rows, metadata)
    if losses and outputs:
        notes += concentration([enrich(r) for r in losses.values()])
    picks = _shortlist(losses, examples, concentrations, outputs)
    shortlist = tuple((enrich(losses[k]), reason) for k, reason in picks.items())
    return CaseReview(
        summary=summary,
        total=len(ordered),
        cases=tuple(map(enrich, display)),
        retained=tuple(map(enrich, ordered)) if len(display) < len(ordered) else (),
        variable=variable,
        reconciled=reconciled,
        notes=notes,
        groups=groups,
        concentrations=concentrations,
        highlight=highlight,
        transitions=transitions,
        shortlist=shortlist,
        scores=scores,
        action=_investigate(highlight, examples, concentrations, shortlist, changed),
        overall_rate=len(losses) / len(ordered) if ordered else 0,
    )


def _dependence(metadata: dict[str, dict[str, str]]) -> str:
    findings = []
    for field in SOURCE_FIELDS:
        supplied = [row[field] for row in metadata.values() if field in row]
        if not supplied:
            continue
        identifiers = [v for v in supplied if isinstance(v, str) and v.strip()]
        count = len(identifiers)
        if count < len(metadata):
            findings.append(
                f"Incomplete {field} coverage ({count:,} of {len(metadata):,} cases)."
            )
        distinct = len(set(identifiers))
        if distinct < count:
            sources = (
                "one source ID"
                if distinct == 1
                else f"{distinct:,} distinct source IDs"
            )
            findings.append(f"{count:,} cases have {sources} ({field}).")
    if not findings:
        return ""
    findings.append(
        "Cases from the same source may be correlated. Check the sampling unit before generalizing."
    )
    return " ".join(findings)


def _latency_joint(rows: list[Case], changes: dict[str, float]) -> tuple[str, ...]:
    if not changes or changes.keys() != {r.key for r in rows}:
        return ()
    results = []
    for label, outcomes in (
        ("regressions", {"Regressed", "Lost"}),
        ("improvements", {"Improved", "Gained"}),
    ):
        deltas = [changes[r.key] for r in rows if r.outcome in outcomes]
        if deltas:
            noun = label.removesuffix("s") if len(deltas) == 1 else label
            results.append(
                f"Latency across {len(deltas):,} {noun} · {sum(d < 0 for d in deltas):,} faster, "
                f"{sum(d > 0 for d in deltas):,} slower, {deltas.count(0):,} unchanged."
            )
    return tuple(results)


def _shortlist(
    losses: dict[str, Case],
    repeated: tuple[str, ...],
    concentrations: tuple[Concentration, ...],
    outputs: dict[str, OutputDiff],
) -> dict[str, str]:
    """Cover different reasons for a loss before filling by stable case ID."""
    picks: dict[str, str] = {}
    if not losses:
        return picks
    if repeated:
        picks[repeated[0]] = "Repeated answer change"
    biggest = max(losses.values(), key=lambda r: abs(r.delta or 0))
    if biggest.delta is not None and any(
        r.delta != biggest.delta for r in losses.values()
    ):
        picks.setdefault(biggest.key, "Largest decline")
    for group in concentrations:
        key = next((k for k in group.examples if k not in picks), None)
        if key is not None:
            picks[key] = group.label
    if len(repeated) > 1 and len(picks) < 5:
        picks.setdefault(repeated[1], "Most frequent transition")
    for r in losses.values():
        if len(picks) == 5:
            return picks
        if r.detail and r.detail not in picks.values():
            picks.setdefault(r.key, r.detail)
    # A frequent fallback should not occupy every example.
    for k in losses:
        if len(picks) == 5:
            return picks
        if k in outputs and all(
            previous not in outputs or outputs[previous].after != outputs[k].after
            for previous in picks
        ):
            picks.setdefault(k, "Changed answer")
    for k in losses:
        if len(picks) == 5:
            break
        picks.setdefault(
            k, "Lost match" if losses[k].outcome == "Lost" else "Score decline"
        )
    return picks


def _investigate(
    highlight: str,
    examples: tuple[str, ...],
    concentrations: tuple[Concentration, ...],
    shortlist: tuple[tuple[Case, str], ...],
    changed: list[str],
) -> str:
    action = ""
    if highlight:
        action = "Compare the lost and gained matches under the intended formatting rule before changing the scorer."
    elif examples:
        action = f"Inspect the repeated answer change in {examples[0]} against the task reference. Check for a common fallback or formatting change."
    elif concentrations:
        g = concentrations[0]
        action = f"Inspect {g.examples[0]} from {g.label} and retest the same group on fresh cases."
    elif shortlist:
        r = shortlist[0][0]
        action = f"Compare the retained results for {r.key} and check the scoring rule before retesting."
    elif changed:
        action = f"Inspect the output changes starting with {changed[0]}. Check them against the task reference before assigning a quality direction."
    return action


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
    *,
    outputs: dict[str, OutputDiff] | None = None,
    resources: tuple[Resource, ...] = (),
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
    notes: tuple[str, ...] = (
        "Case means use complete ratings. The policy weights independent units equally. Repeats do not add units.",
    )
    units = {item["unit_id"] for item in plan["sampling"]["case_units"]}
    if len(units) < len(rows):
        unit_label = "declared unit" if len(units) == 1 else "declared units"
        notes += (
            f"{len(rows):,} cases share {len(units):,} {unit_label}. Keep cases from the same unit together when retesting.",
        )
    trials_note, variable = repeatability(values, counts["repetitions"])
    cases = review_cases(
        rows,
        metadata=metadata,
        variable=variable,
        notes=notes + trials_note,
        outputs=outputs,
        resources=resources,
        unit="score points",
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
            return cases, tuple(advice)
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
    return cases, tuple(advice)
