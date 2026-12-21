"""Present judge scores and recorded policy outcomes with independent-unit weights."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from fractions import Fraction
from typing import Any

from invarlock.report_presentation import (
    CheckView,
    IntervalView,
    MetricView,
    ScoreView,
    number,
)


def _count_label(value: int, singular: str) -> str:
    suffix = "" if value == 1 else "s"
    return f"{value} {singular}{suffix}"


def _baseline_mean(plan: dict[str, Any], measurements: dict[str, Any]) -> str:
    """Describe a complete replay with the same equal-unit weighting as analysis."""
    case_units = {
        case["case_id"]: case["unit_id"] for case in plan["sampling"]["case_units"]
    }
    case_scores: dict[str, list[Fraction]] = {case_id: [] for case_id in case_units}
    for trial in measurements["trials"]:
        if trial["side"] == "baseline":
            case_scores[trial["case_id"]].append(Fraction(trial["parse"]["value"]))
    unit_scores: dict[str, list[Fraction]] = {}
    for case_id, scores in case_scores.items():
        unit_scores.setdefault(case_units[case_id], []).append(
            sum(scores, Fraction()) / len(scores)
        )
    mean = sum(
        (sum(scores, Fraction()) / len(scores) for scores in unit_scores.values()),
        Fraction(),
    ) / len(unit_scores)
    # Display-only rounding is independent of the caller's Decimal context.
    with localcontext(Context(prec=100, rounding=ROUND_HALF_EVEN)):
        return str(
            (Decimal(mean.numerator) / Decimal(mean.denominator)).quantize(
                Decimal("0.000000000000001")
            )
        )


def _interval_observed(interval: dict[str, Any] | None) -> str:
    if interval is None:
        return "Unavailable; incomplete planned schedule"
    return (
        f"mean {interval['mean']}; lower {interval['lower']}; upper {interval['upper']}"
    )


def _reason_text(reason: str) -> str:
    return {
        "incomplete_planned_schedule": "Some planned ratings did not complete.",
        "minimum_units_not_met": "There are fewer independent units than the policy requires.",
        "maximum_interval_width_exceeded": "The interval is wider than the policy permits.",
        "interval_crosses_decision_threshold": "The interval includes outcomes that meet the bound and outcomes that do not.",
    }.get(reason, reason.replace("_", " "))


def _judge_policy_explanation(analysis: dict[str, Any], policy: dict[str, Any]) -> str:
    """Describe recorded gate outcomes without inferring decisions from numbers."""
    higher = policy["direction"] == "higher"
    allowance = policy["allowed_degradation"]
    subject_bound = policy["subject_bound"]
    if analysis["decision"] == "pass":
        text = f"The interval for the score change stays within the allowed loss of {allowance} score points."
        if subject_bound is not None:
            text += (
                f" The subject's score interval also stays at or above the required minimum of {subject_bound}."
                if higher
                else f" The subject's score interval also stays at or below the required maximum of {subject_bound}."
            )
        return text
    if analysis["decision"] == "regression":
        descriptions = []
        for gate in analysis["gates"]:
            if gate["decision"] != "regression":
                continue
            if gate["name"] == "paired_effect":
                descriptions.append(
                    f"The interval for the score change puts the loss beyond the allowance of {allowance} score points."
                )
            else:
                descriptions.append(
                    f"The subject's score interval lies entirely below the required minimum of {subject_bound}."
                    if higher
                    else f"The subject's score interval lies entirely above the required maximum of {subject_bound}."
                )
        return " ".join(descriptions)
    counts = analysis["counts"]
    if counts["incomplete_trials"]:
        return f"Only {counts['completed_trials']:,} of {counts['expected_trials']:,} planned ratings completed, so the paired comparison could not be calculated."
    descriptions = []
    if "minimum_units_not_met" in analysis["reasons"]:
        descriptions.append(
            f"The complete schedule contains {_count_label(counts['complete_units'], 'independent unit')}; the policy requires at least {policy['minimum_units']:,}."
        )
    for gate in analysis["gates"]:
        if gate["decision"] != "insufficient_evidence":
            continue
        label = (
            "interval for the score change"
            if gate["name"] == "paired_effect"
            else "subject's score interval"
        )
        if "maximum_interval_width_exceeded" in gate["reasons"]:
            descriptions.append(
                f"The {label} is wider than the permitted {policy['maximum_interval_width']} score points."
            )
        if "interval_crosses_decision_threshold" in gate["reasons"]:
            descriptions.append(
                "The interval for the score change includes losses both within and beyond the policy allowance."
                if gate["name"] == "paired_effect"
                else f"The subject's score interval includes values that meet the required {'minimum' if higher else 'maximum'} of {subject_bound} and values that do not."
            )
    return " ".join(descriptions)


def _policy_checks(
    analysis: dict[str, Any], policy: dict[str, Any]
) -> tuple[CheckView, ...]:
    """Expose numerical requirements without recomputing inference decisions."""
    counts = analysis["counts"]
    role = policy["decision_role"]
    complete = counts["incomplete_trials"] == 0
    checks = [
        CheckView(
            name="Schedule completeness",
            observed=f"{counts['completed_trials']}/{counts['expected_trials']} completed trials",
            required=f"{counts['expected_trials']}/{counts['expected_trials']} completed trials ({role})",
            passed=True if complete else None,
        ),
        CheckView(
            name="Independent units",
            observed=f"{counts['complete_units']} complete / {counts['scheduled_units']} scheduled",
            required=f"at least {_count_label(policy['minimum_units'], 'complete independent unit')} ({role})",
            passed=True
            if complete and counts["complete_units"] >= policy["minimum_units"]
            else None,
        ),
    ]
    gates = {gate["name"]: gate for gate in analysis["gates"]}
    names = ["paired_effect"]
    if policy["subject_bound"] is not None:
        names.append("subject_bound")
    for name in names:
        label = (
            "Paired score change" if name == "paired_effect" else "Subject score bound"
        )
        interval = analysis[
            "effect_interval" if name == "paired_effect" else "subject_interval"
        ]
        gate = gates.get(name)
        decision = gate["decision"] if gate else "insufficient_evidence"
        width = None
        if interval is not None:
            with localcontext(Context(prec=100)):
                width = Decimal(interval["upper"]) - Decimal(interval["lower"])
        checks.append(
            CheckView(
                name=f"{label} interval width",
                observed=str(width) if width is not None else "Unavailable",
                required=f"interval width <= {policy['maximum_interval_width']} ({role})",
                passed=(width <= Decimal(policy["maximum_interval_width"]))
                if width is not None
                else None,
            )
        )
        threshold = Decimal(
            policy["allowed_degradation"]
            if name == "paired_effect"
            else policy["subject_bound"]
        )
        if name == "paired_effect" and policy["direction"] == "higher" and threshold:
            threshold = threshold.copy_negate()
        requirement = (
            f"lower >= {threshold}; adverse if upper < {threshold}"
            if policy["direction"] == "higher"
            else f"upper <= {threshold}; adverse if lower > {threshold}"
        )
        outcome = {
            "pass": "satisfied",
            "regression": "adverse",
            "insufficient_evidence": "inconclusive",
        }[decision]
        checks.append(
            CheckView(
                name=label,
                observed=f"{_interval_observed(interval)}; {outcome}",
                required=f"{requirement} ({role})",
                passed=True
                if decision == "pass"
                else False
                if decision == "regression"
                else None,
                explanation=" ".join(
                    _reason_text(reason)
                    for reason in (gate["reasons"] if gate else analysis["reasons"])
                ),
            )
        )
    return tuple(checks)


def _judge_metric(
    analysis: dict[str, Any], policy: dict[str, Any], baseline_mean: str | None
) -> MetricView:
    effect = analysis["effect_interval"]
    subject = analysis["subject_interval"]
    counts = analysis["counts"]
    required = policy["decision_role"] == "required"
    explanation = _judge_policy_explanation(analysis, policy)
    if not required:
        explanation = (
            "This metric is advisory and does not gate required decisions. "
            + explanation
        )
    checks = _policy_checks(analysis, policy)
    with localcontext(Context(prec=100)):
        confidence = (
            format((1 - Decimal(policy["alpha"])) * 100, "f").rstrip("0").rstrip(".")
        )
    # Floats are display geometry only. Decision arithmetic and exact strings are retained.
    interval = None
    if effect is not None:
        threshold = Decimal(policy["allowed_degradation"])
        if policy["direction"] == "higher":
            threshold = -threshold
        interval = IntervalView(
            lower=float(effect["lower"]),
            upper=float(effect["upper"]),
            estimate=float(effect["mean"]),
            threshold=float(threshold),
            label="Paired independent-unit effect interval",
            unit="score",
            threshold_direction="minimum"
            if policy["direction"] == "higher"
            else "maximum",
            neutral=0.0,
            method="Two-sided Hoeffding bound",
            basis=(
                f"The complete schedule contains {_count_label(counts['scheduled_cases'], 'case')} grouped into {_count_label(counts['complete_units'], 'independent unit')}, with {_count_label(counts['repetitions'], 'rating')} per side for each case. Repeated ratings are averaged within each case, then cases within each unit; units receive equal weight.",
                "Two-sided Hoeffding bounds use the declared score range and the number of independent units. Repetitions and cases within a unit do not add independent units. The paired effect is candidate minus baseline in normalized rubric score points, not accuracy percentage points.",
                f"The declared family error budget is alpha {policy['alpha']}, shared across {policy['comparison_family_size']} interval claims. Each interval receives alpha / family size ({policy['alpha']} / {policy['comparison_family_size']}); family confidence is at least {confidence}% under the declared independence and bounded-score assumptions.",
                "This concerns expected judge scores on the fixed benchmark. It does not establish representative production performance or the correctness of the judge's ratings.",
            ),
        )
    scores = ScoreView(
        "rubric",
        float(baseline_mean) if baseline_mean is not None else None,
        float(subject["mean"]) if subject is not None else None,
        policy["direction"],
    )
    baseline, candidate = scores.labels("score")
    return MetricView(
        quality_floor="configured" if policy["subject_bound"] is not None else "absent",
        required=required,
        evidence_source="analysis_result.json#",
        name=policy["metric_name"],
        scores=scores,
        scope="Fixed benchmark; equal independent-unit weights"
        if required
        else "Advisory metric; fixed benchmark; equal independent-unit weights",
        decision=analysis["decision"],
        baseline=baseline,
        candidate=candidate,
        change=number(float(effect["mean"]), signed=True) + " score"
        if effect is not None
        else "Unavailable",
        count=f"{counts['complete_units']:,}",
        count_label="Complete independent units",
        terminal_notes=(
            f"Rubric scores range from 0 to 1. {policy['direction'].title()} is better. Repetitions do not add independent units.",
            f"Two-sided Hoeffding intervals · family confidence at least {confidence}%.",
        ),
        count_detail=(
            f"{counts['scheduled_units']:,} scheduled units; "
            f"{counts['scheduled_cases']:,} cases; "
            f"{counts['completed_trials']:,}/{counts['expected_trials']:,} completed trials"
        ),
        baseline_detail="Mean normalized rubric score",
        candidate_detail="Mean normalized rubric score",
        explanation=explanation,
        checks=checks,
        interval=interval,
        notes=(
            "Scores use the rubric mapped to 0 through 1; they are not percentages of correct answers. Changes and policy limits use the same score units.",
            f"{_count_label(counts['scheduled_units'], 'independent unit')}; "
            f"{counts['completed_trials']}/{counts['expected_trials']} completed "
            f"{'trial' if counts['expected_trials'] == 1 else 'trials'}.",
            "Decision role: required."
            if required
            else "Decision role: advisory; this metric does not gate required decisions.",
            f"Allowed degradation: {policy['allowed_degradation']} ({policy['direction']} is better).",
            f"Minimum units: {policy['minimum_units']}; maximum interval width: {policy['maximum_interval_width']}.",
            f"Two-sided Hoeffding intervals; family confidence at least {confidence}% "
            f"(alpha {policy['alpha']}; comparison family size {policy['comparison_family_size']}); "
            "Bonferroni error allocation alpha / comparison family size per interval.",
            "Effect is candidate minus baseline; tabulated interval endpoints and widths retain analysis precision.",
            "Inconclusive checks do not establish a bound: completeness, minimum units and precision must be met before an interval can establish satisfaction or an adverse result.",
            *(
                (
                    f"Candidate interval (descriptive; no candidate bound configured): {_interval_observed(subject)}.",
                )
                if policy["subject_bound"] is None
                else ()
            ),
            "Baseline and candidate means describe the same complete schedule with equal independent-unit weights.",
            "Repetitions do not increase the number of independent units.",
        ),
    )
