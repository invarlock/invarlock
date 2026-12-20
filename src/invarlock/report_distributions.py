"""Descriptive distributions of paired changes in original measurement units."""

from __future__ import annotations

import math
from dataclasses import dataclass


def paired_numbers(left: float, right: float) -> tuple[str, str]:
    """Keep compact labels unless rounding would hide a difference."""
    a, b = f"{left:.5g}", f"{right:.5g}"
    if a == b and left != right:
        return str(left), str(right)
    return a, b


def percentages(*rates: float, digits: int = 1) -> tuple[str, ...]:
    """Keep unequal shares distinct, including comparisons with none and all."""
    if not all(0 <= rate <= 1 for rate in rates):
        raise ValueError("Rates must be between 0 and 1.")
    values = [rate * 100 for rate in rates]
    distinct = {0.0, 100.0, *values}
    while len({f"{v:.{digits}f}" for v in distinct}) < len(distinct):
        digits += 1
    return tuple(f"{v:.{digits}f}%" for v in values)


@dataclass(frozen=True)
class Distribution:
    counts: tuple[tuple[str, int], ...]
    summary: str
    extremes: tuple[str, ...] = ()

    @property
    def labels(self) -> tuple[str, ...]:
        total = sum(n for _, n in self.counts)
        shares = percentages(*(n / total for _, n in self.counts))
        return tuple(
            f"{n:,} {label} ({share})"
            for (label, n), share in zip(self.counts, shares, strict=True)
        )

    @property
    def directions(self) -> str:
        return " · ".join(self.labels)


def distribution(
    changes: dict[str, float], unit: str, *, latency: bool = False
) -> Distribution | None:
    """Use linear interpolation at fractional ranks on the complete paired sample."""
    if not changes or not all(math.isfinite(d) for d in changes.values()):
        return None
    values = sorted(changes.values())
    n = len(values)

    def quantile(q: float) -> float:
        rank = (n - 1) * q
        i = int(rank)
        weight = rank - i
        a, b = values[i], values[math.ceil(rank)]
        if a == b:
            return a
        # A difference between finite extrema can overflow.
        return a * (1 - weight) + b * weight

    def amount(x: float) -> str:
        return f"{x:+.5g} {unit}" if x else f"0 {unit}"

    lower, median, upper = (quantile(q) for q in (0.25, 0.5, 0.75))
    low, high = ("faster", "slower") if latency else ("lower", "higher")
    counts = (
        (low, sum(d < 0 for d in values)),
        ("unchanged", values.count(0)),
        (high, sum(d > 0 for d in values)),
    )
    summary = f"Paired median {amount(median)}"
    extremes: tuple[str, ...] = ()
    if n >= 4:
        summary += (
            f" · middle 50% at {amount(lower)}"
            if lower == upper
            else f" · middle 50% from {amount(lower)} to {amount(upper)}"
        )
    if latency and n >= 20:
        summary += f" · 5th to 95th percentile of changes {amount(quantile(0.05))} to {amount(quantile(0.95))}"
    # When quartiles coincide the rule would flag every non-modal value,
    # including every gain and loss on many binary tasks.
    if n >= 4 and upper > lower:
        fence = 1.5 * (upper - lower)
        outliers = [
            k for k, d in changes.items() if d < lower - fence or d > upper + fence
        ]
        if outliers:
            summary += f" · {len(outliers):,} outlier" + (
                "s" if len(outliers) > 1 else ""
            )
            # Show both tails when present. Never depend on capture order.
            ordered = sorted(outliers, key=lambda k: (changes[k], k))
            extremes = tuple(dict.fromkeys((ordered[0], ordered[-1])))
            summary += " · " + ", ".join(
                f"{k} ({amount(changes[k])})" for k in extremes
            )
    return Distribution(counts, summary, extremes)
