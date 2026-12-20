"""Descriptive consistency of retained judge scores on fixed answers."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from invarlock.report_distributions import paired_numbers, percentages

if TYPE_CHECKING:
    from invarlock.report_sensitivity import Sensitivity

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
    same_inputs: int | None = None
    same_inputs_with_different_scores: int | None = None
    sensitivity: Sensitivity | None = None

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        if self.first_disagreements is not None:
            result["first_disagreements"] = list(self.first_disagreements)
        if self.sensitivity:
            result["sensitivity"] = {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in result["sensitivity"].items()
            }
        return result

    def added_evidence(self) -> str:
        if self.repetitions < 3 or not self.first_disagreements:
            return ""
        previous = sum(self.first_disagreements[:-1])
        extra = self.first_disagreements[-1]
        count = f"{extra:,} more" if extra else "no new"
        return (
            f"First disagreement · The first {self.repetitions - 1} ratings per side revealed "
            f"variation in {previous:,} {'case' if previous == 1 else 'cases'}. "
            f"Rating {self.repetitions} revealed {count} {'case' if extra == 1 else 'cases'}."
        )

    def matching_inputs(self) -> str:
        if not self.same_inputs:
            return ""
        text = (
            f"Matching inputs · Both sides used the same answer and normalized judge request in "
            f"{self.same_inputs:,} of {self.complete_cases:,} complete {'case' if self.complete_cases == 1 else 'cases'}."
        )
        if self.same_inputs_with_different_scores:
            text += (
                f" Scores differed in {self.same_inputs_with_different_scores:,} of those. "
                "The scores alone cannot establish the cause."
            )
        return text

    def next_plan(self) -> str:
        """Guide a future design without changing the current schedule."""
        if self.excluded_cases:
            return "Resolve missing ratings before planning further repeats."
        if self.repetitions == 1:
            return "To check consistency, plan two ratings per answer with the same judge and rubric."
        if self.sensitivity and (
            self.sensitivity.changed_checks or self.sensitivity.prefix_changed_checks
        ):
            return "Review the variable scores before shortening the schedule."
        if self.repetitions == 2 and self.varied_cases:
            return "To check what two ratings missed, try three ratings per answer on a sample chosen in advance."
        if (
            self.repetitions > 2
            and self.first_disagreements
            and self.first_disagreements[-1]
        ):
            return f"For a similar consistency audit, keep {self.repetitions} ratings per answer on a sample chosen in advance."
        if self.varied_cases:
            return "Review the cases where scores varied. Prioritize more independent units for tighter bounds."
        if self.same_inputs_with_different_scores:
            return "Review the different scores on matching inputs before collecting more cases."
        return "Prioritize more independent units for tighter bounds. Agreement here does not guarantee future agreement."

    def notes(self) -> tuple[str, ...]:
        lines = [*self._frequency(), self.matching_inputs(), self.added_evidence()]
        if self.sensitivity:
            lines.append(_sensitivity_note(self.sensitivity))
        lines.append("Next plan · " + self.next_plan())
        return tuple(filter(None, lines))

    def _frequency(self) -> tuple[str, ...]:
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
                "Repeatability · One rating per answer on each side. Within-answer consistency is unknown for each side."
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


def _sensitivity_note(test: Sensitivity) -> str:
    """Compare individual checks. The recorded full-schedule result stands."""
    a, b = paired_numbers(float(test.effect_min), float(test.effect_max))
    effect = f"stayed at {a}" if a == b else f"ranged from {a} to {b}"
    names = {"paired_effect": "paired change", "subject_bound": "candidate bound"}

    def describe(keys: tuple[str, ...]) -> str:
        return " and ".join(names[key] for key in keys)

    text = (
        f"Schedule sensitivity · The mean score change {effect} when the same rating "
        "position was left out of every answer in turn."
    )
    if not (test.changed_checks or test.prefix_changed_checks):
        return (
            text
            + " No check changed in these tests or when keeping only the first ratings."
        )
    if test.changed_checks:
        text += f" At least one omission changed the result for {describe(test.changed_checks)}."
    if test.prefix_changed_checks:
        text += f" Keeping only the first ratings changed the result for {describe(test.prefix_changed_checks)}."
    return text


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
