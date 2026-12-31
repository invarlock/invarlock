"""Advisory paired diagnostics. No aggregate score or acceptance authority."""

import math
import sys
from collections import defaultdict
from collections.abc import Sequence
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from itertools import groupby

from invarlock.judge_measurements.statistics import METHOD_ID
from invarlock.paired_exact_match import PAIRED_CONFIDENCE_INTERVAL_METHOD

from .contracts import Doc, require

type Value = int | float | Fraction | None


def precision(units: int, family: int, alpha: float) -> float:
    """Raw paired radius on [-1,1], before clipping and outward rounding."""
    require(units > 0 and family >= 2 and 0 < alpha < 1, "invalid precision design")
    ratio = 2 * family / alpha
    if math.isfinite(ratio):
        return math.sqrt(2 * math.log(ratio) / units)
    # The ratio can overflow even when the radius is finite. Use the same
    # decimal alpha as the decision interval without changing finite replays.
    with localcontext(Context(prec=50)):
        exact_ratio = Decimal(2 * family) / Decimal(str(alpha))
        return float((2 * exact_ratio.ln() / units).sqrt())


def forecast(w: Doc, family: int, alpha: float) -> Doc:
    units = len({s["unit"] for s in w["scenarios"]})
    policy = w["policy"]
    rated = w["rating"] is not None
    raw = precision(units, family, alpha) if rated else None
    feasible = units >= policy["minimum_units"]
    status = "outcome_dependent"
    if not feasible:
        status = "too_few_units"
    elif raw is not None:
        status = (
            "within_limit"
            if raw <= policy["margin"] and 2 * raw <= policy["maximum_width"]
            else "insufficient_at_zero_effect"
        )
    return {
        "id": w["id"],
        "metric": w["metric"],
        "scale": [0, 1],
        "unit": w["unit"],
        "direction": w["direction"],
        "grouping": w["grouping"],
        "scenarios": len(w["scenarios"]),
        "independent_units": units,
        "policy": policy,
        "method": METHOD_ID if rated else PAIRED_CONFIDENCE_INTERVAL_METHOD,
        "alpha": alpha if rated else 0.05,
        "family": family if rated else 1,
        "raw_paired_half_width": raw,
        "raw_width": 2 * raw if raw is not None else None,
        "precision_status": status,
    }


def _in_scale(value: Value) -> bool:
    if type(value) is Fraction:
        return 0 <= value.numerator <= value.denominator
    return value is None or 0 <= value <= 1


def paired_summary(
    pairs: Sequence[tuple[Value, Value]], direction: str = "higher"
) -> Doc:
    """Describe a fixed inventory on [0,1]. Bounds are not sampling intervals."""
    require(direction in ("higher", "lower") and pairs, "invalid paired design")
    gains = losses = ties = 0
    lower = Fraction()
    unknown = 0
    worst = Fraction()
    for a, b in pairs:
        require(
            _in_scale(a) and _in_scale(b),
            "incompatible measurement scale",
        )
        # At the lower endpoint each missing subject is 0 and each missing
        # baseline is 1. Each unknown side adds exactly 1 to the upper total.
        if a is None or b is None:
            lower += Fraction(b if b is not None else 0) - Fraction(
                a if a is not None else 1
            )
            unknown += (a is None) + (b is None)
            continue
        baseline = a if type(a) is Fraction else Fraction(a)
        subject = b if type(b) is Fraction else Fraction(b)
        if baseline == subject:
            ties += 1
            continue
        delta = subject - baseline
        lower += delta
        change = delta if direction == "higher" else -delta
        if change > 0:
            gains += 1
        else:
            losses += 1
            worst = min(worst, change)
    upper = lower + unknown
    n = len(pairs)
    missing = n - gains - losses - ties
    return {
        "pairs": n,
        "matched": n - missing,
        "missing": missing,
        "gains": gains,
        "losses": losses,
        "ties": ties,
        "delta": None if missing else float(lower / n),
        "worst_drop": float(worst) if missing < n else None,
        "identification_bounds": [float(lower / n), float(upper / n)],
    }


def missing_grade_bounds(workflow: Doc) -> Doc:
    """Bound subject minus baseline from verified binary or exact rated grades.

    The two rollups are monotone in every grade. To minimize the difference
    take every baseline upper endpoint and every subject lower endpoint.
    Reverse the choices for the maximum. Neither endpoint grants a grade.
    """
    worst = Fraction(int(workflow["direction"] == "lower"))
    all_required = workflow["aggregation"] == "all"

    def endpoints(item: Doc) -> tuple[Fraction, Fraction]:
        if item["score"] is not None:
            score = Fraction(item["score"] if all_required else item["score_exact"])
            return score, score
        if item["mechanical"] == 0:
            return worst, worst
        return Fraction(0), Fraction(1)

    def collapse(rows: list[list[Fraction]], binary: bool) -> list[Fraction]:
        return [
            min(column) if binary else sum(column, Fraction()) / len(column)
            for column in zip(*rows, strict=True)
        ]

    def delta(rows: list[list[Fraction]]) -> list[str]:
        a_low, a_high, b_low, b_high = collapse(rows, False)
        return [str(b_low - a_high), str(b_high - a_low)]

    variants = []
    scenarios = []
    units: dict[str, list[list[Fraction]]] = defaultdict(list)
    # Canonical order keeps a scenario together. Its unit can recur later.
    for (unit, _), group in groupby(
        workflow["variants"], key=lambda r: (r["unit"], r["id"].rsplit("/", 1)[0])
    ):
        local = [
            [*endpoints(row["baseline"]), *endpoints(row["subject"])] for row in group
        ]
        variants.extend(local)
        scenario = collapse(local, all_required)
        scenarios.append(scenario)
        units[unit].append(scenario)
    return {
        "variants": delta(variants),
        "scenarios": delta(scenarios),
        "units": delta(
            [collapse(group_rows, all_required) for group_rows in units.values()]
        ),
    }


def _amount(value: object) -> bool:
    """Accept nonnegative JSON numbers representable as finite machine values."""
    return (
        type(value) is int or type(value) is float
    ) and 0 <= value <= sys.float_info.max


def estimate(
    seconds: Doc,
    hourly_rate: float,
    *,
    setup: float,
    switching: float,
    retries: float,
    idle: float,
    storage: float,
    transfer: float,
) -> Doc:
    """Three explicit timing scenarios in seconds, with separately supplied charges."""
    require(
        isinstance(seconds, dict) and set(seconds) == {"low", "central", "high"},
        "three timing scenarios required",
    )
    require(
        all(
            _amount(v)
            for v in (hourly_rate, setup, switching, retries, idle, storage, transfer)
        ),
        "invalid charge or duration",
    )
    results: Doc = {}
    for label, times in seconds.items():
        require(
            isinstance(times, dict)
            and set(times) == {"baseline", "subject", "judge"}
            and all(_amount(t) for t in times.values()),
            "missing or invalid deployment timing",
        )
        deployments = dict(times)
        try:
            total = sum(deployments.values()) + setup + switching + retries + idle
        except OverflowError as exc:
            raise ValueError("total duration exceeds numeric range") from exc
        require(_amount(total), "total duration exceeds numeric range")
        compute = total / 3600 * hourly_rate
        cost = compute + storage + transfer
        require(_amount(cost), "total charge exceeds numeric range")
        results[label] = {
            "seconds": total,
            "deployments": deployments,
            "compute": compute,
            "total": cost,
        }
    require(
        results["low"]["seconds"]
        <= results["central"]["seconds"]
        <= results["high"]["seconds"],
        "expected low, central, high scenario order by total duration",
    )
    return {
        "estimates": results,
        "storage": storage,
        "transfer": transfer,
        "idle_seconds": idle,
        "retry_seconds": retries,
        "setup_seconds": setup,
        "switching_seconds": switching,
        "hourly_rate": hourly_rate,
    }
