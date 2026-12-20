"""Descriptive consistency of retained judge scores on fixed answers."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

from invarlock.report_distributions import percentages

Values = dict[tuple[str, str], list[Fraction]]
_SIDES = ("baseline", "subject")


def retained_scores(
    trials: list[dict[str, Any]], repetitions: int
) -> tuple[Values, bool]:
    """Use the declared repetition index, never arrival order or retry number."""
    groups: dict[tuple[str, str], list[tuple[int, Fraction]]] = defaultdict(list)
    for trial in trials:
        if trial["status"] == "complete":
            groups[trial["case_id"], trial["side"]].append(
                (trial.get("repetition", 0), Fraction(trial["parse"]["value"]))
            )
    values = {}
    indexed = True
    for key, group in groups.items():
        group.sort()
        if len(group) == repetitions and any(
            index != i for i, (index, _) in enumerate(group, 1)
        ):
            indexed = False
        values[key] = [score for _, score in group]
    return values, indexed


@dataclass(frozen=True)
class RatingPairs:
    variable_cases: int
    unequal_pairs: int
    total_pairs: int


@dataclass(frozen=True)
class JudgeConsistency:
    repetitions: int
    complete_cases: int
    excluded_cases: int
    varied_cases: int | None = None
    baseline: RatingPairs | None = None
    candidate: RatingPairs | None = None
    # Entry zero counts cases first seen to vary at the second scheduled rating.
    first_disagreements: tuple[int, ...] | None = None

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        if self.first_disagreements is not None:
            result["first_disagreements"] = list(self.first_disagreements)
        return result

    def notes(self) -> tuple[str, ...]:
        if not self.complete_cases:
            return (
                "Repeatability · No complete case pairs. Within-answer consistency is unknown.",
            )
        excluded = ""
        if self.excluded_cases:
            unit = "case" if self.excluded_cases == 1 else "cases"
            excluded = f" {self.excluded_cases:,} incomplete {unit} excluded."
        if not self.baseline or not self.candidate:
            return (
                "Repeatability · One rating per answer on each side. Within-answer consistency is unknown."
                + excluded,
            )
        n, total = self.complete_cases, self.baseline.total_pairs
        b, c = self.baseline, self.candidate
        rates = percentages(b.unequal_pairs / total, c.unequal_pairs / total)
        unit = "case" if n == 1 else "cases"
        return (
            f"Repeatability · {self.repetitions} scores per answer on each side. Scores varied in "
            f"{self.varied_cases:,} of {n:,} complete {unit} "
            f"({b.variable_cases:,} baseline, {c.variable_cases:,} candidate, counting overlap once).{excluded}",
            f"Disagreement · Baseline {b.unequal_pairs:,} of {total:,} ({rates[0]}) · "
            f"Candidate {c.unequal_pairs:,} of {total:,} ({rates[1]}). "
            "Each pair compares two ratings of the same answer on the same side. Pairs can share a rating.",
        )


def consistency(
    values: Values, cases: dict[str, Any], repetitions: int, *, indexed: bool
) -> tuple[JudgeConsistency, dict[str, int | None]]:
    """Count a case once when either side first differs from its own first score."""
    complete = [
        key
        for key in cases
        if all(len(values.get((key, side), ())) == repetitions for side in _SIDES)
    ]
    n = len(complete)
    if repetitions < 2 or not n:
        return JudgeConsistency(repetitions, n, len(cases) - n), {}

    first: dict[str, int | None] = {}
    pairs = repetitions * (repetitions - 1) // 2

    def side_counts(side: str) -> RatingPairs:
        varied = unequal = 0
        for key in complete:
            scores = values[key, side]
            counts = Counter(scores)
            if len(counts) == 1:
                continue
            varied += 1
            unequal += pairs - sum(v * (v - 1) // 2 for v in counts.values())
            slot = next(i for i, v in enumerate(scores, 1) if v != scores[0])
            first[key] = min(first.get(key) or slot, slot) if indexed else None
        return RatingPairs(varied, unequal, pairs * n)

    baseline, candidate = map(side_counts, _SIDES)
    seen = Counter(first.values())
    return JudgeConsistency(
        repetitions,
        n,
        len(cases) - n,
        len(first),
        baseline,
        candidate,
        tuple(seen[i] for i in range(2, repetitions + 1)) if indexed else None,
    ), first


def case_scores(values: Values, key: str) -> str:
    """Keep each score in schedule order. A plan has at most ten per side."""

    def scores(side: str) -> str:
        # The declared score grid is bounded to 15 decimal places.
        return ", ".join(f"{v:.15f}".rstrip("0").rstrip(".") for v in values[key, side])

    return (
        f"Baseline scores {scores('baseline')} · Candidate scores {scores('subject')}"
    )
