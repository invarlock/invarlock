"""Exploratory descriptions of retained pairs. Never change recorded decisions."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Any, NamedTuple

from invarlock.report_analysis import (
    LOSS,
    SOURCE_FIELDS,
    Case,
    Finding,
    concentration,
    rate_range,
    source_findings,
)
from invarlock.report_distributions import (
    Distribution,
    distribution,
    paired_numbers,
    percentages,
)
from invarlock.report_outputs import OutputDiff, repeated_changes
from invarlock.report_ratings import (
    JudgeConsistency,
    Values,
    case_scores,
    consistency,
    retained_scores,
)
from invarlock.report_resources import Resource

# Bound static previews independently of the complete interactive population.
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
    # All memberships use the same order as population, including rows beyond the preview.
    linked_notes: tuple[Finding, ...] = ()
    groups: tuple[tuple[str, tuple[int, ...]], ...] = ()
    concentrations: tuple[Concentration, ...] = ()
    highlight: str = ""
    transitions: tuple[str, ...] = ()
    shortlist: tuple[tuple[Case, str], ...] = ()
    scores: Distribution | None = None
    action: str = ""
    action_key: str = ""
    overall_rate: float = 0
    retained: tuple[Case, ...] = ()
    variable: tuple[str, ...] = ()
    reconciled: bool = False
    rating_summaries: tuple[str, ...] = ()
    rating_groups: tuple[Finding, ...] = ()
    judge_consistency: JudgeConsistency | None = None
    consistency_groups: tuple[Finding, ...] = ()

    @property
    def rating_summary(self) -> str:
        return self.rating_summaries[0] if self.rating_summaries else ""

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
            lower, upper = percentages(low, high)
            findings.append(
                f"{g.rank} · {g.description} ({group} vs {overall} overall) "
                f"· 95% reference range {lower}–{upper}"
            )
        return tuple(findings)


def score_outcome(before: float, after: float, higher: bool) -> str:
    if before == after:
        return "Unchanged"
    return "Improved" if (after > before) == higher else "Regressed"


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
    outcome = score_outcome(before, after, higher)
    a, b = paired_numbers(before, after)
    return Case(key, outcome, a, b, detail, after - before)


class _Lead(NamedTuple):
    lost: int
    gained: int
    n: int
    label: str
    where: dict[str, str]


def _ranked_leads(
    rows: list[Case], metadata: dict[str, dict[str, str]], losses: int
) -> Iterator[tuple[str, _Lead]]:
    """Rank repeat losses above the overall rate, counting missing cases too."""
    if losses < 2:
        return
    dimensions: list[str] = []
    for key in DIMENSIONS:
        values = {m.get(key, "") for m in metadata.values()}
        if 1 < len(values) <= 16 and all(
            isinstance(v, str) and re.fullmatch(r"[\w .-]{1,48}", v) for v in values
        ):
            dimensions.append(key)
            if len(dimensions) == 4:
                break
    leads: list[_Lead] = []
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
            leads.append(_Lead(lost, gained, n, label, where))

    # Reserve room for a high-rate single group even when large or intersecting
    # groups account for more losses. Rank on the full population, never the index.
    by_count = sorted(leads, key=lambda x: (x.gained - x.lost, -x.lost, x.label))
    by_rate = sorted(leads, key=lambda x: (-x.lost / x.n, -x.lost, x.label))
    for rank, candidates in (
        ("Largest net loss", by_count[:1]),
        ("High rate", [lead for lead in by_rate if len(lead.where) == 1][:1]),
        ("High rate", by_rate[:1]),
        ("Net losses", by_count),
    ):
        for lead in candidates:
            yield rank, lead


def _groups(
    rows: list[Case],
    metadata: dict[str, dict[str, str]],
    slices: list[dict[str, Any]],
) -> tuple[tuple[Concentration, ...], tuple[tuple[str, tuple[int, ...]], ...]]:
    """Find repeat losses in small categorical partitions and their intersections."""
    loss_ids = {row.key for row in rows if row.outcome in LOSS}
    findings: list[Concentration] = []
    selected: list[tuple[str, tuple[int, ...]]] = []

    def positions(where: dict[str, str]) -> tuple[int, ...]:
        return tuple(
            i
            for i, r in enumerate(rows)
            if all(metadata[r.key].get(k) == v for k, v in where.items())
        )

    chosen: set[tuple[str, ...]] = set()
    for rank, lead in _ranked_leads(rows, metadata, len(loss_ids)):
        indices = positions(lead.where)
        members = tuple(sorted(rows[i].key for i in indices))
        if members in chosen:
            continue
        chosen.add(members)
        selected.append((lead.label, indices))
        examples = tuple(k for k in members if k in loss_ids)[:5]
        findings.append(
            Concentration(lead.label, lead.lost, lead.gained, lead.n, examples, rank)
        )
        if len(findings) == 3:
            break
    for subset in slices[:24]:
        label = "Slice · " + subset["name"]
        indices = positions(subset["where"])
        if indices:
            selected.append((label, indices))
    return tuple(findings), tuple(selected)


def _preview_indices(ordered: list[Case], limit: int) -> list[int]:
    """Cap missing IDs in the preview only, retaining the complete population."""
    display: list[int] = []
    missing = 0
    for position, row in enumerate(ordered):
        if len(display) >= limit:
            break
        if row.outcome == "Missing":
            missing += 1
            if missing > 20:
                continue
        display.append(position)
    return display


def _recurring_details(ordered: list[Case], counts: Counter[str]) -> list[Finding]:
    recurring = Counter(
        (r.outcome, r.detail)
        for r in ordered
        if r.outcome in ("Lost", "Regressed", "Changed") and r.detail
    )
    linked: list[Finding] = []
    for (outcome, detail), n in recurring.most_common(3):
        if n >= 2 and not (outcome == "Lost" and detail == "Trailing punctuation only"):
            linked.append(
                Finding(
                    f"{detail} in {n:,} of {counts[outcome]:,} {outcome.lower()} cases.",
                    f"{outcome} · {detail}",
                    tuple(
                        i
                        for i, r in enumerate(ordered)
                        if (r.outcome, r.detail) == (outcome, detail)
                    ),
                )
            )
    return linked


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
    shared_units: tuple[str, frozenset[str]] | None = None,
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
    display = _preview_indices(ordered, limit)
    linked = _recurring_details(ordered, counts)
    summary = " · ".join(f"{counts[k]:,} {k.lower()}" for k in order if counts[k])
    concentrations, groups = (
        _groups(ordered, metadata, slices or []) if metadata else ((), ())
    )
    outputs = outputs or {}
    losses = {r.key: r for r in ordered if r.outcome in ("Lost", "Regressed")}
    changed = [r.key for r in ordered if r.outcome == "Changed"]
    transitions, examples = repeated_changes(
        list(losses) or changed, outputs, scored=bool(losses)
    )
    if metadata:
        linked.extend(_dependence(ordered, metadata))
    latency = next((r.latency_changes for r in resources if r.latency_changes), None)
    if latency and not measurement:
        linked.extend(_latency_joint(ordered, latency))
    deltas = {r.key: r.delta for r in ordered if r.delta is not None}
    scores = None
    if not measurement and deltas and len(set(deltas.values())) > 1:
        scores = distribution(deltas, unit)

    issues: dict[str, list[str]] = defaultdict(list)
    for resource in resources:
        for issue in resource.issues:
            issues[issue.id].append(
                f"{issue.side.capitalize()} {issue.field} · {issue.reason}"
            )

    def enrich(r: Case) -> Case:
        detail = " · ".join(filter(None, (r.detail, *issues.get(r.key, ()))))
        return r._replace(
            detail=detail, output=None if r.outcome == "Missing" else outputs.get(r.key)
        )

    population = tuple(map(enrich, ordered))

    if metadata:
        linked.extend(source_findings(ordered, metadata))
    if losses and outputs:
        linked.extend(concentration(population))
    if shared_units:
        note, members = shared_units
        linked.append(
            Finding(
                note,
                "Cases sharing a sampling unit",
                tuple(i for i, r in enumerate(ordered) if r.key in members),
            )
        )
    notes += tuple(f.text for f in linked)
    picks = _shortlist(losses, examples, concentrations, outputs)
    shortlist = tuple((enrich(losses[k]), reason) for k, reason in picks.items())
    action, action_key = _investigate(
        highlight, examples, concentrations, shortlist, changed
    )
    return CaseReview(
        summary=summary,
        total=len(ordered),
        cases=tuple(population[i] for i in display)
        if len(display) < len(ordered)
        else population,
        retained=population if len(display) < len(ordered) else (),
        variable=variable,
        reconciled=reconciled,
        notes=notes,
        linked_notes=tuple(linked),
        groups=groups,
        concentrations=concentrations,
        highlight=highlight,
        transitions=transitions,
        shortlist=shortlist,
        scores=scores,
        action=action,
        action_key=action_key,
        overall_rate=len(losses) / len(ordered) if ordered else 0,
    )


def _dependence(rows: list[Case], metadata: dict[str, dict[str, str]]) -> list[Finding]:
    findings = []
    for field in SOURCE_FIELDS:
        if not any(field in m for m in metadata.values()):
            continue
        ids = [metadata.get(r.key, {}).get(field) for r in rows]
        counts = Counter(k for k in ids if isinstance(k, str) and k.strip())
        count = sum(counts.values())
        if count < len(rows):
            findings.append(
                Finding(
                    f"Incomplete {field} coverage ({count:,} of {len(rows):,} cases).",
                    f"Missing {field}",
                    tuple(i for i, k in enumerate(ids) if k not in counts),
                )
            )
        if len(counts) < count:
            sources = (
                "one source ID"
                if len(counts) == 1
                else f"{len(counts):,} distinct source IDs"
            )
            findings.append(
                Finding(
                    f"{count:,} cases have {sources} ({field}). Cases from the same source may be correlated. Check the sampling unit before generalizing.",
                    f"Shared {field}",
                    tuple(i for i, k in enumerate(ids) if k and counts[k] > 1),
                )
            )
    return findings


def _latency_joint(rows: list[Case], changes: dict[str, float]) -> list[Finding]:
    if not changes or changes.keys() != {r.key for r in rows}:
        return []
    results = []
    for label, outcomes in (
        ("regressions", LOSS),
        ("improvements", {"Improved", "Gained"}),
    ):
        indices = tuple(i for i, r in enumerate(rows) if r.outcome in outcomes)
        deltas = [changes[rows[i].key] for i in indices]
        if deltas:
            noun = label.removesuffix("s") if len(deltas) == 1 else label
            results.append(
                Finding(
                    f"Latency across {len(deltas):,} {noun} · {sum(d < 0 for d in deltas):,} faster, "
                    f"{sum(d > 0 for d in deltas):,} slower, {deltas.count(0):,} unchanged.",
                    f"Latency · {label}",
                    indices,
                )
            )
    return results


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
) -> tuple[str, str]:
    action = key = ""
    if highlight:
        action = "Compare the lost and gained matches under the intended formatting rule before changing the scorer."
    elif examples:
        key = examples[0]
        action = f"Inspect the repeated answer change in {key} against the task reference. Check for a common fallback or formatting change."
    elif concentrations:
        g = concentrations[0]
        key = g.examples[0]
        action = (
            f"Inspect {key} from {g.label} and retest the same group on fresh cases."
        )
    elif shortlist:
        key = shortlist[0][0].key
        action = f"Compare the retained results for {key} and check the scoring rule before retesting."
    elif changed:
        key = changed[0]
        action = f"Inspect the output changes starting with {key}. Check them against the task reference before assigning a quality direction."
    return action, key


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
        observed, limit = paired_numbers(width, maximum)
        advice.append(
            f"Interval width {observed} {unit} exceeds {limit} {unit}. Plan a wider sample of independent cases. The required count depends on their variation."
        )
    return tuple(advice)


_SAME = "Same answer and judge request"
_REQUEST = "Same answer, different judge request"
_ANSWER = "Changed answer"
_UNKNOWN = "Answer or judge request unconfirmed"
_INCOMPLETE = "Incomplete ratings"
_RATING_CHECKS = {
    _SAME: "Compare the individual ratings for the identical inputs.",
    _REQUEST: "Compare the normalized judge requests before interpreting the ratings.",
    _ANSWER: "Compare both answers against the rubric and review their ratings.",
    _UNKNOWN: "Check both answer and request bindings in the retained plan.",
    _INCOMPLETE: "Inspect the missing or incomplete trials before comparing means.",
}


def _rating_input(binding: dict[str, Any]) -> str:
    """Replay binds these digests to complete UTF-8 answers and normalized requests."""
    result = _SAME
    for field, changed in (("answer", _ANSWER), ("request", _REQUEST)):
        a, b = (
            binding.get(f"{side}_{field}_sha256") for side in ("baseline", "subject")
        )
        if not all(
            isinstance(d, str) and re.fullmatch("[0-9a-f]{64}", d) for d in (a, b)
        ):
            return _UNKNOWN
        if a != b and result == _SAME:
            result = changed
    return result


def _rating_changes(
    review: CaseReview, inputs: dict[str, str], scores: dict[str, str], *, higher: bool
) -> CaseReview:
    """Describe case means, separately from the policy's unit-weighted result."""

    def label(kind: str, *, lower: bool) -> str:
        direction = "Lower" if lower else "Higher"
        return f"{direction} mean rating · {kind}"

    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    totals: Counter[str] = Counter()
    examples: dict[str, str] = {}
    rows = {}
    for i, row in enumerate(review.population):
        if row.key in scores:
            row = row._replace(
                detail=" · ".join(filter(None, (row.detail, scores[row.key])))
            )
        if row.delta:
            direction = "lower" if row.delta < 0 else "higher"
            kind = inputs.get(row.key, _UNKNOWN)
            groups[kind, direction].append(i)
            totals[direction] += 1
            if row.outcome == "Regressed":
                examples.setdefault(kind, row.key)
        elif row.outcome == "Missing":
            kind = _INCOMPLETE
        else:
            rows[row.key] = row
            continue
        detail = f"{kind} · {_RATING_CHECKS[kind]}"
        rows[row.key] = row._replace(
            detail=detail + (" · " + row.detail if row.detail else "")
        )

    findings = []
    summaries = []
    for kind in _RATING_CHECKS:
        parts = []
        for direction in ("lower", "higher") if higher else ("higher", "lower"):
            members = groups.get((kind, direction))
            if not members:
                continue
            total = totals[direction]
            unit = "case" if total == 1 else "cases"
            part = f"{len(members):,} of {total:,} {unit} rated {direction} on average"
            parts.append(part)
            findings.append(
                Finding(
                    f"{kind} · {part}.",
                    label(kind, lower=direction == "lower"),
                    tuple(members),
                )
            )
        if parts:
            heading = (
                "Same answer and normalized judge request" if kind == _SAME else kind
            )
            summaries.append(f"{heading} · {' and '.join(parts)}.")
    notes = tuple(f.text for f in findings)
    if any(kind == _SAME for kind, _ in groups) and not (
        review.judge_consistency and review.judge_consistency.same_inputs
    ):
        notes += (
            "Ratings differed for identical answers and normalized judge requests. These observations do not identify the cause.",
        )

    # Cover distinct review reasons before filling from the standard loss shortlist.
    picks = {examples[k]: k for k in _RATING_CHECKS if k in examples}
    for case, _ in review.shortlist:
        if len(picks) == 5:
            break
        picks.setdefault(case.key, inputs.get(case.key, _UNKNOWN))
    key = next(iter(picks), "")
    return replace(
        review,
        cases=tuple(rows[r.key] for r in review.cases),
        retained=tuple(rows.values()) if review.retained else (),
        rating_summaries=tuple(summaries),
        rating_groups=tuple(findings),
        notes=review.notes + notes,
        linked_notes=review.linked_notes + tuple(findings),
        shortlist=tuple(
            (rows[k], label(kind, lower=(rows[k].delta or 0) < 0))
            for k, kind in picks.items()
        ),
        action_key=key,
        action=f"Inspect {key}. {_RATING_CHECKS[picks[key]]}" if key else "",
    )


def _consistency_review(
    review: CaseReview,
    stats: JudgeConsistency,
    inputs: dict[str, str],
    values: Values,
    variable: dict[str, int | None],
    *,
    higher: bool,
) -> CaseReview:
    """Link only complete, comparable cases to the observations they support."""
    different = set()
    rows = review.population
    complete = [row.key for row in rows if row.outcome != "Missing"]
    if all(inputs.get(key, _UNKNOWN) != _UNKNOWN for key in complete):
        matches = {key for key in complete if inputs[key] == _SAME}
        different = {
            key
            for key in matches
            if key in variable or values[key, "baseline"] != values[key, "subject"]
        }
        stats = replace(
            stats,
            same_inputs=len(matches),
            same_inputs_with_different_scores=len(different),
        )
    added = {k for k, slot in variable.items() if slot == stats.repetitions}
    groups = tuple(
        Finding(note, name, tuple(i for i, row in enumerate(rows) if row.key in keys))
        for note, name, keys in (
            (stats.matching_inputs(), "Same inputs with different scores", different),
            (
                stats.added_evidence(),
                f"First disagreement at rating {stats.repetitions}",
                added,
            ),
        )
        if note and keys
    )
    review = replace(
        review,
        judge_consistency=stats,
        consistency_groups=groups,
        notes=review.notes + stats.notes(),
    )
    # A judge can be consistent on each side yet score identical inputs differently.
    details = (
        variable.keys() | different if stats.first_disagreements is not None else set()
    )
    return _rating_changes(
        review,
        inputs,
        {key: case_scores(values, key) for key in details},
        higher=higher,
    )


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
    from invarlock.judge_measurements.analysis import decode_analysis_policy
    from invarlock.judge_measurements.contracts import JudgeMeasurementContractError
    from invarlock.judge_measurements.precision import plan_precision

    counts = analysis["counts"]
    values, indexed = retained_scores(trials, counts["repetitions"])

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
    assignments = plan["sampling"]["case_units"]
    units = Counter(item["unit_id"] for item in assignments)
    shared = None
    if len(units) < len(rows):
        unit_label = "declared unit" if len(units) == 1 else "declared units"
        shared = (
            f"{len(rows):,} cases share {len(units):,} {unit_label}. Keep cases from the same unit together when retesting.",
            frozenset(
                item["case_id"] for item in assignments if units[item["unit_id"]] > 1
            ),
        )
    stats, variable = consistency(
        values, metadata, counts["repetitions"], indexed=indexed
    )
    if stats.first_disagreements and not stats.excluded_cases and "schedule" in plan:
        from invarlock.report_sensitivity import sensitivity

        stats = replace(stats, sensitivity=sensitivity(plan, policy, analysis, values))
    inputs = {b["case_id"]: _rating_input(b) for b in plan.get("answer_bindings", ())}
    cases = review_cases(
        rows,
        metadata=metadata,
        variable=tuple(sorted(variable)),
        shared_units=shared,
        notes=notes,
        outputs={k: v for k, v in (outputs or {}).items() if inputs.get(k) == _ANSWER},
        resources=resources,
        unit="score points",
    )
    cases = _consistency_review(
        cases, stats, inputs, values, variable, higher=policy["direction"] == "higher"
    )
    advice = []
    if analysis["decision"] == "insufficient_evidence":
        incomplete = counts["expected_trials"] - counts["completed_trials"]
        if incomplete:
            label = "rating" if incomplete == 1 else "ratings"
            advice.append(
                f"Review {incomplete:,} missing or incomplete {label} before interpreting the bounds."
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
            if target <= complete:
                advice.append(
                    "The sample already meets the count and worst-case width limits. A pass still depends on a complete schedule and the scores."
                )
            else:
                label = "unit" if target == 1 else "units"
                advice.append(
                    f"Plan for {target:,} complete independent {label} ({target - complete:,} more than this sample) to meet the count and worst-case width limits under this design. A pass still depends on scores."
                )
    return cases, tuple(advice)
