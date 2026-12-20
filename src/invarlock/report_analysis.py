"""Bounded, descriptive checks on the full retained population."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, NamedTuple

from invarlock.report_distributions import percentages
from invarlock.report_outputs import OutputDiff

SOURCE_FIELDS = (
    "source_cluster_id",
    "dialogue_id",
    "conversation_id",
    "session_id",
    "document_id",
)
LOSS = {"Lost", "Regressed"}


class Case(NamedTuple):
    key: str
    outcome: str
    baseline: str
    candidate: str
    detail: str = ""
    delta: float | None = None
    output: OutputDiff | None = None
    sensitive: tuple[str, ...] = ()


class Finding(NamedTuple):
    """A description and its membership in the report's ordered population."""

    text: str
    label: str
    members: tuple[int, ...]


def rate_range(lost: int, total: int) -> tuple[float, float]:
    """Wilson reference interval for one binomial proportion, without selection correction."""
    z = 1.959963984540054
    p = lost / total
    d = total + z * z
    mid = (lost + z * z / 2) / d
    radius = z * math.sqrt(lost * (1 - p) + z * z / 4) / d
    # At either extreme the interval includes the observed rate exactly.
    return (
        0.0 if lost == 0 else max(0.0, mid - radius),
        1.0 if lost == total else min(1.0, mid + radius),
    )


def source_findings(
    rows: list[Case], metadata: dict[str, dict[str, str]]
) -> tuple[Finding, ...]:
    """Contrast case weighting with one equal vote per complete source ID."""
    losses = {r.key for r in rows if r.outcome in LOSS}
    if not losses or any(r.outcome == "Missing" for r in rows):
        return ()
    notes = []
    for field in SOURCE_FIELDS:
        if not all(
            isinstance(v := metadata.get(r.key, {}).get(field), str) and v.strip()
            for r in rows
        ):
            continue
        totals = Counter(metadata[r.key][field] for r in rows)
        if len(totals) == len(rows):
            continue
        counts = Counter(metadata[key][field] for key in losses)
        weighted = math.fsum(counts[k] / n for k, n in totals.items()) / len(totals)
        by_case = len(losses) / len(rows)
        # Averaging rounded fractions can put a true tie a few float steps apart.
        if abs(weighted - by_case) <= 3 * math.ulp(by_case):
            weighted = by_case
        case_rate, source_rate = percentages(by_case, weighted, digits=2)
        notes.append(
            Finding(
                f"Source sensitivity · {field} · {len(counts):,} of {len(totals):,} sources have losses. "
                f"Regression rate {case_rate} by case, {source_rate} with equal weight per source. "
                f"One source accounts for {max(counts.values()):,} of {len(losses):,} losses at most. "
                "Grouping does not establish independence.",
                f"Sources with losses · {field}",
                tuple(
                    i for i, r in enumerate(rows) if metadata[r.key][field] in counts
                ),
            )
        )
    return tuple(notes)


def concentration(rows: tuple[Case, ...]) -> tuple[Finding, ...]:
    """Count disjoint repeated output transitions, never add overlapping slices."""
    losses = [r for r in rows if r.outcome in LOSS]
    counts = Counter((r.output.before, r.output.after) for r in losses if r.output)
    repeated = {pair: n for pair, n in counts.most_common(3) if n > 1}
    if not repeated:
        return ()
    n = sum(repeated.values())
    (share,) = percentages(n / len(losses))
    label = "transition covers" if len(repeated) == 1 else "transitions cover"
    return (
        Finding(
            f"Failure concentration · {len(repeated)} leading repeated output {label} {n:,} of {len(losses):,} regressions ({share}). The pattern alone cannot establish a cause.",
            "Leading repeated transitions",
            tuple(
                i
                for i, r in enumerate(rows)
                if r.outcome in LOSS and r.output and r.output[:2] in repeated
            ),
        ),
    )


def repeatability(
    values: dict[tuple[str, str], list[Any]], repetitions: int
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if repetitions < 2:
        return (), ()
    complete = {
        k
        for k, _ in values
        if all(
            len(values.get((k, s), [])) == repetitions for s in ("baseline", "subject")
        )
    }
    if not complete:
        return (), ()
    sides = [
        {k for k in complete if len(set(values[k, s])) > 1}
        for s in ("baseline", "subject")
    ]
    ids = tuple(sorted(sides[0] | sides[1]))
    return (
        f"Repeatability · Ratings varied across trials in {len(sides[0]):,} baseline and {len(sides[1]):,} candidate cases out of {len(complete):,} complete pairs. Variation refers to ratings on retained answers.",
    ), ids


def precision_hint(
    n: int, width: float | None, limit: float | None, *, minimum: int
) -> str:
    """A planning approximation only, for complete independent, comparable pairs."""
    if not width or not limit or not 0 < limit < width or n < 2:
        return ""
    factor = width / limit
    if not math.isfinite(factor) or factor > math.sqrt(50_000 / n):
        return "A rough width estimate exceeds 50,000 pairs. Revisit the design before collecting more."
    target = max(minimum, math.ceil(n * factor * factor))
    return (
        f"Planning estimate · About {target:,} pairs ({target - n:,} more) if pairs are independent, "
        "variation stays similar and width scales with the inverse square root of sample size. "
        "Neither the width nor a pass is guaranteed."
    )
