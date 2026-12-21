"""Frozen report views supplied by the evidence readers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from invarlock.report_distributions import display_precision
from invarlock.report_insights import CaseReview
from invarlock.report_resources import Resource

from .formatting import display_explanation, display_label, number


@dataclass(frozen=True)
class CheckView:
    name: str
    observed: str
    required: str
    passed: bool | None
    explanation: str = ""
    reason_id: str = ""

    def __post_init__(self) -> None:
        # Compatibility translation at the presentation boundary only.
        if not self.reason_id:
            from invarlock.report_reading import check_reason

            object.__setattr__(self, "reason_id", check_reason(self.name))

    @property
    def display_name(self) -> str:
        """Use the comparison label while retaining the original check name."""
        return (
            "Candidate " + self.name[8:]
            if self.name.startswith("Subject ")
            else self.name
        )


@dataclass(frozen=True)
class IntervalView:
    lower: float
    upper: float
    estimate: float
    threshold: float | None
    label: str
    unit: str
    threshold_direction: str | None = None
    neutral: float | None = None
    method: str = ""
    basis: tuple[str, ...] = ()

    def display(self, value: float, *, signed: bool = False) -> str:
        """Distinguish the bounds and policy markers without magnifying resampling noise."""
        bounds = (self.lower, self.upper)
        compared = bounds if value in bounds else (value,)
        points = (*compared, self.threshold, self.neutral)
        digits = display_precision(*(v for v in points if v is not None), digits=4)
        return number(value, signed=signed, digits=digits)


@dataclass(frozen=True)
class ScoreView:
    """Typed display facts from validated records, never inferred from labels."""

    kind: str
    baseline: float | None
    candidate: float | None
    direction: str

    def labels(
        self, unit: str, *, percentage: bool = False, limits: tuple[float, ...] = ()
    ) -> tuple[str, str]:
        """Keep scores distinct from each other, policy limits and a perfect score."""
        scale = 100 if percentage else 1
        values = (self.baseline, self.candidate, *limits)
        points = [v * scale for v in values if v is not None]
        if self.kind in {"accuracy", "rubric"} or percentage:
            points.append(scale)
        digits = display_precision(*points, digits=4)
        suffix = "%" if percentage else " " + unit

        def label(value: float | None) -> str:
            if value is None:
                return "Unavailable"
            return number(value * scale, digits=digits) + suffix

        return label(self.baseline), label(self.candidate)


@dataclass(frozen=True)
class AnswerGroup:
    """One exact-match transition. Scored text is optional and bounded."""

    gained: bool
    punctuation: bool
    count: int
    examples: tuple[tuple[str, tuple[str, str, str] | None], ...]


@dataclass(frozen=True)
class MatchChanges:
    """Counts cover all paired cases. IDs are bounded examples for local review."""

    lost: int
    gained: int
    lost_ids: tuple[str, ...] = ()
    gained_ids: tuple[str, ...] = ()
    both_matched: int | None = None
    both_missed: int | None = None
    groups: tuple[AnswerGroup, ...] = ()


@dataclass(frozen=True)
class MetricView:
    name: str
    scope: str
    decision: str
    baseline: str
    candidate: str
    change: str
    count: str
    explanation: str
    checks: tuple[CheckView, ...] = ()
    interval: IntervalView | None = None
    notes: tuple[str, ...] = ()
    baseline_detail: str = ""
    candidate_detail: str = ""
    count_detail: str = ""
    count_label: str = "Observed pairs"
    evidence_source: str = ""
    scores: ScoreView | None = None
    quality_floor: str = "unknown"
    required: bool = True
    match_changes: MatchChanges | None = None
    count_summary: str = ""
    measurement_key: str = ""
    scoring_key: tuple[str, str] | None = None
    cases: CaseReview | None = None
    guidance: tuple[str, ...] = ()
    terminal_notes: tuple[str, ...] = ()
    show_recorded_name: bool = False
    show_recorded_scope: bool = False

    @property
    def display_name(self) -> str:
        return self.name if self.show_recorded_name else display_label(self.name)

    @property
    def display_scope(self) -> str:
        return self.scope if self.show_recorded_scope else display_label(self.scope)

    @property
    def display_explanation(self) -> str:
        """Translate generated policy prose only. JUnit retains its original message."""
        return display_explanation(self.explanation)


@dataclass(frozen=True)
class CaseComparison:
    kind: str
    title: str
    summary: str
    note: str
    record_count: int
    groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    metrics: tuple[str, ...] = ()
    excluded: int = 0
    previous_digest: str = ""

    def applies_to(self, metric: MetricView) -> bool:
        if self.kind == "metrics":
            return metric.name in self.metrics
        return metric.match_changes is not None


@dataclass(frozen=True)
class AuthoredReview:
    """Separately attributed commentary; never serialized into signed evidence."""

    label: str
    byline: str
    context: tuple[tuple[str, str], ...]
    recommendation: str
    decision: str
    basis: tuple[tuple[str, str], ...]
    next_action: str
    summary: tuple[tuple[str, str], ...] = ()
    decision_state: str = ""


@dataclass(frozen=True)
class ReportView:
    title: str
    family: str
    decision: str
    summary: str
    metrics: tuple[MetricView, ...]
    assurance: tuple[tuple[str, str], ...]
    identity: tuple[tuple[str, str], ...] = ()
    subjects: tuple[tuple[str, str], ...] = ()
    next_steps: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    details: tuple[tuple[str, Any], ...] = ()
    technical: dict[str, Any] = field(default_factory=dict)
    context: tuple[tuple[str, str], ...] = ()
    changes: tuple[str, ...] = ()
    review: AuthoredReview | None = None
    handoff_links: tuple[tuple[str, str], ...] = ()
    decision_scope: str = ""
    critical_facts: tuple[tuple[str, str], ...] = ()
    explanations: tuple[tuple[str, str], ...] = ()
    owner_facts: tuple[tuple[str, str], ...] = ()
    resources: tuple[Resource, ...] = ()
    captured_runs: tuple[str, str] | None = None
    unsigned: bool = False
    technical_note: str = ""
    evidence_digest: str = ""
    selected_ids: tuple[str, ...] = ()
    case_comparisons: tuple[CaseComparison, ...] = ()
