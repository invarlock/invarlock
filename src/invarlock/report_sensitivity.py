"""Descriptive sensitivity to scheduled rating indices on a complete judge replay."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from itertools import accumulate
from typing import Any, cast

from invarlock.judge_measurement_types import (
    JudgeAnalysisPolicyDocument,
    JudgeMeasurementPlan,
)
from invarlock.judge_measurements.analysis import (
    AnalysisGate,
    CoverageCounts,
    JudgeAnalysisResult,
    _gate,
    decode_analysis_policy,
)
from invarlock.judge_measurements.statistics import (
    GateDecision,
    Interval,
    combine_decisions,
    hoeffding_interval,
)


@dataclass(frozen=True)
class Sensitivity:
    effect_min: str
    effect_max: str
    changed_checks: tuple[str, ...]
    prefix_changed_checks: tuple[str, ...]
    last_changed_checks: tuple[str, ...]
    prefix_effects: tuple[str, ...]


@dataclass(frozen=True)
class _Subset:
    effect: Interval
    subject: Interval
    gates: tuple[AnalysisGate, ...]


def sensitivity(
    plan: dict[str, Any],
    policy: dict[str, Any],
    analysis: dict[str, Any],
    values: dict[tuple[str, str], list[Fraction]],
) -> Sensitivity | None:
    """Use complete, index-ordered scores supplied by the offline replay."""
    try:
        decoded = decode_analysis_policy(
            cast(JudgeAnalysisPolicyDocument, policy),
            plan=cast(JudgeMeasurementPlan, plan),
        )
    except ValueError:
        return None
    r = plan["schedule"]["repetitions"]
    cases = plan["sampling"]["case_units"]
    if r < 2 or len(values) != 2 * len(cases):
        return None
    scale = [Decimal(item["value"]) for item in plan["scale"]["ratings"]]
    allowed = set(map(Fraction, scale))
    low, high = min(scale), max(scale)
    with localcontext(Context(prec=100)):
        width = high - low

    # Prefix totals per unit allow all omissions in linear time. Group before
    # averaging so a large unit never outweighs a smaller one.
    sizes = Counter(c["unit_id"] for c in cases)
    totals = {u: ([Fraction()] * (r + 1), [Fraction()] * (r + 1)) for u in sizes}
    for case in cases:
        for side, column in zip(
            ("baseline", "subject"), totals[case["unit_id"]], strict=True
        ):
            scores = values.get((case["case_id"], side), [])
            if len(scores) != r or any(
                type(s) is not Fraction or s not in allowed for s in scores
            ):
                return None
            for i, subtotal in enumerate(accumulate(scores), 1):
                column[i] += subtotal
    units = [(sizes[u], a, b) for u, (a, b) in totals.items()]

    def subset(index: int, *, omit: bool = False) -> _Subset:
        def total(prefix: list[Fraction]) -> Fraction:
            return (
                prefix[-1] - prefix[index] + prefix[index - 1]
                if omit
                else prefix[index]
            )

        n = r - 1 if omit else index
        effect = hoeffding_interval(
            ((total(b) - total(a)) / (size * n) for size, a, b in units),
            lower_bound=width.copy_negate(),
            upper_bound=width,
            alpha=decoded.alpha,
            comparisons=decoded.comparison_family_size,
        )
        subject = hoeffding_interval(
            (total(b) / (size * n) for size, _, b in units),
            lower_bound=low,
            upper_bound=high,
            alpha=decoded.alpha,
            comparisons=decoded.comparison_family_size,
        )
        gates: tuple[AnalysisGate, ...] = (_gate("paired_effect", effect, decoded),)
        if decoded.subject_bound is not None:
            gates += (_gate("subject_bound", subject, decoded),)
        return _Subset(effect, subject, gates)

    # Only the caller has the original measurement bytes. Reconcile the
    # complete arithmetic and policy before describing any shorter subset.
    full = subset(r)
    trials = plan["schedule"]["expected_trials"]
    expected = JudgeAnalysisResult(
        plan_sha256=policy["plan_sha256"],
        measurements_sha256=analysis.get("measurements_sha256", ""),
        policy=decoded,
        sampling_basis=plan["sampling"]["basis"],
        counts=CoverageCounts(
            trials, trials, trials, 0, len(cases), len(units), len(units), r
        ),
        effect_interval=full.effect,
        subject_interval=full.subject,
        subject_interval_role="descriptive"
        if decoded.subject_bound is None
        else "decision",
        gates=full.gates,
        decision=combine_decisions(GateDecision(g.decision) for g in full.gates),
        reasons=tuple(sorted({reason for g in full.gates for reason in g.reasons})),
    )
    if expected.to_dict() != analysis:
        return None

    def changes(subsets: list[_Subset]) -> tuple[str, ...]:
        return tuple(
            gate.name
            for i, gate in enumerate(full.gates)
            if any(s.gates[i].decision != gate.decision for s in subsets)
        )

    prefixes = [subset(k) for k in range(1, r)]
    omissions = [subset(k, omit=True) for k in range(1, r)] + [prefixes[-1]]
    return Sensitivity(
        effect_min=str(min(s.effect.mean for s in omissions)),
        effect_max=str(max(s.effect.mean for s in omissions)),
        changed_checks=changes(omissions),
        prefix_changed_checks=changes(prefixes),
        last_changed_checks=changes([prefixes[-1]]),
        prefix_effects=tuple(str(s.effect.mean) for s in (*prefixes, full)),
    )
