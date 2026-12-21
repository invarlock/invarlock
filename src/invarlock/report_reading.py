"""Plain-language readings of display facts; no new acceptance decisions."""

from __future__ import annotations

import math
from collections.abc import Iterable
from decimal import Decimal
from typing import TYPE_CHECKING

from invarlock.report_distributions import display_precision

if TYPE_CHECKING:
    from invarlock.report_presentation import MetricView, ReportView


def needs_review(metric: MetricView) -> bool:
    return metric.decision != "pass" or any(c.passed is not True for c in metric.checks)


def change_boundary(metric: MetricView) -> tuple[tuple[str, str], ...]:
    """Explain a recorded change check without deciding any other requirement."""
    interval = metric.interval
    checks = [c for c in metric.checks if c.reason_id == "change"]
    if (
        not interval
        or interval.threshold is None
        or interval.threshold_direction not in {"minimum", "maximum"}
        or len(checks) != 1
        or checks[0].passed is None
        or not all(
            math.isfinite(v)
            for v in (
                interval.lower,
                interval.upper,
                interval.threshold,
                interval.estimate,
            )
        )
        or interval.lower > interval.upper
    ):
        return ()
    minimum = interval.threshold_direction == "minimum"
    bound = interval.lower if minimum else interval.upper
    limit = interval.threshold
    gap = bound - limit if minimum else limit - bound
    # Display geometry may lose precision (in particular for decimal judge gates).
    # Do not contradict a recorded check or manufacture a tie at float precision.
    if not math.isfinite(gap) or (gap >= 0) != checks[0].passed:
        return ()
    if gap == 0 and metric.scores and metric.scores.kind == "rubric":
        return ()
    loss = (
        interval.unit == "ratio"
        and interval.neutral == 1
        and metric.scores
        and metric.scores.kind == "loss"
    )
    if loss:
        bound, limit, gap = (bound - 1) * 100, (limit - 1) * 100, gap * 100
        if not all(math.isfinite(v) for v in (bound, limit, gap)):
            return ()
    unit = "%" if loss else " " + interval.unit
    distance_unit = " pp" if loss else unit
    endpoint = "Lower bound" if minimum else "Upper bound"
    requirement = "Minimum" if minimum else "Maximum"
    if loss:
        endpoint += " on loss change"
        requirement += " loss change"
    values = [f"{v:+.4g}" if v else "0" for v in (bound, limit)]
    if gap and values[0] == values[1]:
        # Near a boundary the detailed checks retain the original precision.
        return ()
    return (
        (endpoint, values[0] + unit),
        (requirement, values[1] + unit),
        (
            "Inside limit" if gap > 0 else "Outside limit" if gap < 0 else "At limit",
            f"{abs(gap):.4g}{distance_unit}",
        ),
    )


def can_summarize_change(view: ReportView) -> bool:
    """Only shorten a matching verdict when the displayed bound explains every blocker."""
    if view.review or view.decision_scope or len(view.metrics) != 1:
        return False
    metric = view.metrics[0]
    if (
        not metric.required
        or metric.decision != view.decision
        or not change_boundary(metric)
    ):
        return False
    unresolved = [check for check in metric.checks if check.passed is not True]
    if view.decision == "pass":
        return not unresolved
    return (
        view.decision in {"fail", "regression"}
        and len(unresolved) == 1
        and unresolved[0].reason_id == "change"
        and unresolved[0].passed is False
    )


def boundary_reading(metric: MetricView) -> str:
    """Describe the interval only. Other checks can independently prevent a pass."""
    interval = metric.interval
    assert interval is not None and interval.threshold is not None
    if (
        interval.neutral is not None
        and interval.lower <= interval.neutral <= interval.upper
    ):
        return "The interval includes no change"
    if (
        interval.threshold_direction == "maximum"
        and interval.lower > interval.threshold
    ) or (
        interval.threshold_direction == "minimum"
        and interval.upper < interval.threshold
    ):
        return "The entire interval is outside the limit"
    if interval.lower < interval.threshold < interval.upper:
        return "The interval crosses the limit"
    return "Change against the policy limit"


def score_scale(metric: MetricView) -> float | None:
    """Use an honest zero origin, fixed bounds where known, and no guessed units."""
    scores = metric.scores
    if scores is None or scores.kind not in {"accuracy", "rubric", "loss"}:
        return None
    values = (scores.baseline, scores.candidate)
    if any(v is None or not math.isfinite(v) or v < 0 for v in values):
        return None
    assert scores.baseline is not None and scores.candidate is not None
    maximum = max(scores.baseline, scores.candidate)
    if scores.kind in {"accuracy", "rubric"}:
        return 1.0 if maximum <= 1 else None
    return maximum if maximum > 0 else None


def score_caption(metric: MetricView) -> str:
    scores = metric.scores
    if scores is None:
        return "Scores use the recorded units; consult the scoring rule before interpreting the change."
    direction = {"higher": "Higher is better.", "lower": "Lower is better."}.get(
        scores.direction, "The preferred direction was not supplied."
    )
    description = {
        "accuracy": "Share of results that met the scoring rule.",
        "rubric": "Judge rating on a 0–1 rubric; not a percentage of correct answers.",
        "loss": "Text-prediction loss (NLL): how poorly the model predicted the reference text.",
    }.get(scores.kind, "Scores use the recorded units.")
    return f"{description} {direction}"


def range_reading(
    metric: MetricView, *, concise: bool = False, include_requirement: bool = True
) -> str:
    """Explain retained endpoints without assigning a population interpretation."""
    interval = metric.interval
    if interval is None:
        return "No change range is available. The scores alone cannot establish that the requirement was met."
    values = (interval.lower, interval.upper, interval.estimate)
    if not all(math.isfinite(v) for v in values) or interval.lower > interval.upper:
        return (
            "The change range is unavailable in this view; consult the recorded checks."
        )
    loss = metric.scores is not None and metric.scores.kind == "loss"
    # Percent changes are valid only for a retained ratio, never a guessed unit.
    relative = loss and interval.unit == "ratio" and interval.neutral == 1
    scale = 100 if relative else 1
    neutral = 1 if relative else 0
    threshold = interval.threshold
    points = [interval.lower, interval.upper]
    if include_requirement and threshold is not None and math.isfinite(threshold):
        points.append(threshold)
    digits = display_precision(*((v - neutral) * scale for v in points), digits=4)

    def value(raw: float) -> str:
        transformed = (raw - neutral) * scale
        if not math.isfinite(transformed):
            return "unavailable"
        return f"{transformed:+.{digits}g}"

    unit = (
        "%"
        if relative
        else " percentage points"
        if interval.unit == "pp"
        else f" {interval.unit}"
    )
    if concise and interval.unit == "pp":
        unit = " pp"
    reading = f"{'Loss change' if relative else 'Change'} range: {value(interval.lower)} to {value(interval.upper)}{unit}."
    if concise and interval.label:
        reading = f"{interval.label} · {value(interval.lower)} to {value(interval.upper)}{unit}."
        if relative:
            label = interval.label.replace(
                "paired-schedule ratio resampling interval",
                "paired resampling interval",
            )
            reading = f"{label} for loss change · {value(interval.lower)}% to {value(interval.upper)}%."
    if include_requirement and threshold is not None and math.isfinite(threshold):
        if interval.threshold_direction == "minimum":
            reading += (
                f" Lower bound ≥ {value(threshold)}{unit} required."
                if concise
                else f" Required: lower end at least {value(threshold)}{unit}."
            )
        elif interval.threshold_direction == "maximum":
            reading += (
                f" Upper bound ≤ {value(threshold)}{unit} required."
                if concise
                else f" Required: upper end at most {value(threshold)}{unit}."
            )
        bound = (
            interval.lower
            if interval.threshold_direction == "minimum"
            else interval.upper
        )
        failed = (
            bound < threshold
            if interval.threshold_direction == "minimum"
            else bound > threshold
            if interval.threshold_direction == "maximum"
            else False
        )
        if failed and not change_boundary(metric):
            reading += f" Failure margin: {abs(bound - threshold)!r} {interval.unit} (unrounded bound {bound!r}; requirement {threshold!r})."
    if (
        interval.neutral is not None
        and interval.lower <= interval.neutral <= interval.upper
    ):
        reading += (
            " No improvement established."
            if concise
            else " The range includes no change. It does not establish an improvement."
        )
    return reading


def observed_change(metric: MetricView) -> str:
    interval = metric.interval
    if (
        metric.scores is not None
        and metric.scores.kind == "loss"
        and interval is not None
        and interval.unit == "ratio"
        and interval.neutral == 1
        and math.isfinite(interval.estimate)
    ):
        change = (interval.estimate - 1) * 100
        if math.isfinite(change):
            return f"{change:+.3g}% loss"
    if interval is not None and interval.unit == "pp" and metric.change.endswith(" pp"):
        points = metric.change.removesuffix(" pp")
        unit = "point" if points in {"+1", "1", "-1"} else "points"
        return f"{points} percentage {unit}"
    return metric.change


def observation(metric: MetricView) -> str:
    """Describe one observed effect. Never infer a verdict from rounded scores."""
    scores, interval = metric.scores, metric.interval
    if (
        not scores
        or not interval
        or score_scale(metric) is None
        or not change_boundary(metric)
    ):
        return ""
    if scores.kind == "loss" and interval.unit == "ratio" and interval.neutral == 1:
        delta = (interval.estimate - 1) * 100
        if not math.isfinite(delta) or interval.estimate < 0:
            return ""
        if not delta:
            return "No change in measured loss."
        verb = "rose" if delta > 0 else "fell"
        return f"Prediction loss {verb} {abs(delta):.3g}%."
    if scores.kind != "accuracy" or interval.unit != "pp" or interval.neutral != 0:
        return ""
    pairs = metric.match_changes
    if pairs:
        net = pairs.gained - pairs.lost
        if net:
            direction = "more" if net > 0 else "fewer"
            noun = "match" if abs(net) == 1 else "matches"
            return f"{abs(net):,} {direction} {noun}."
        if pairs.lost:
            return "The match count held steady."
        if scores.baseline == scores.candidate == 1:
            return f"Both scored {metric.count} out of {metric.count}."
    if not interval.estimate:
        return "No change in measured accuracy."
    verb = "rose" if interval.estimate > 0 else "fell"
    return f"Accuracy {verb} {abs(interval.estimate):.4g} pp."


def check_reason(name: str) -> str:
    """Translate legacy display labels once, before deriving guidance."""
    return {
        "Complete paired results": "missing",
        "Schedule completeness": "missing",
        "Included pair count": "count",
        "Record count": "count",
        "Independent units": "count",
        "Interval width": "precision",
        "Paired score change interval width": "precision",
        "Subject score bound interval width": "precision",
        "Subject minimum": "quality",
        "Subject maximum": "quality",
        "Subject score bound": "quality",
        "Candidate accuracy": "quality",
        "Baseline accuracy": "baseline_quality",
        "Allowed change": "change",
        "Maximum NLL ratio": "change",
        "Paired score change": "change",
        "Paired lower bound": "change",
        "Finite-schedule lower bound": "change",
        "Finite-schedule upper ratio bound": "change",
    }.get(name, "unresolved")


def suggested_action(metric: MetricView) -> str:
    """List every unresolved check; no first-match cause can hide another."""
    if metric.decision == "pass" and all(c.passed is True for c in metric.checks):
        return "Confirm that these tests and any minimum quality requirement cover the intended use before making a release decision."
    actions = {
        "missing": "Resolve the missing results and retain them in the record. Review the complete comparison before deciding.",
        "count": "Review the sampling plan and the required amount of independent evidence. Repeated ratings of the same cases do not replace independent evidence.",
        "precision": "The range is too wide or unavailable. Review the evaluation design and sources of uncertainty before collecting more evidence.",
        "quality": "Investigate the candidate's task quality against the recorded score requirement before proposing a replacement.",
        "baseline_quality": "Review whether the reference version is an acceptable quality baseline.",
        "unresolved": "Ask the evaluation owner to resolve the unavailable or unmet checks before using this result for a decision.",
    }
    interval = metric.interval
    outside = (
        interval is not None
        and interval.threshold is not None
        and (
            interval.estimate < interval.threshold
            if interval.threshold_direction == "minimum"
            else interval.estimate > interval.threshold
            if interval.threshold_direction == "maximum"
            else False
        )
    )
    actions["change"] = (
        "The observed change is outside the allowance. Investigate the affected cases and candidate behavior before proposing a replacement."
        if outside
        else "The observed score alone is not enough: the range does not establish that the allowance was met. Review the affected cases and uncertainty with the evaluation owner."
    )
    unresolved = [c for c in metric.checks if c.passed is not True]
    return (
        " ".join(
            f"{c.display_name}: {c.observed}; required {c.required}. {actions.get(c.reason_id, actions['unresolved'])}"
            for c in unresolved
        )
        or actions["unresolved"]
    )


def can_display_percent(values: Iterable[float | None]) -> bool:
    """Keep the original units if percentage conversion would create a tie."""
    # A maximum regression can be compared with a negative lower bound.
    magnitudes = {abs(value) for value in values if value is not None}
    percentages = {value * 100 for value in magnitudes}
    return len(percentages) == len(magnitudes) and all(map(math.isfinite, percentages))


def exact_number(value: float, *, percentage: bool = False) -> str:
    """Keep the round-trip digits, even when displaying a rate in percent."""
    text = str(value).removesuffix(".0")
    if percentage:
        # Shift the decimal point without a second binary rounding operation.
        return format(Decimal(text), "%").removesuffix("%")
    return text
