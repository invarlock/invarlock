"""Shared wording and selection of recorded results, checks and review details."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from .views import CheckView, IntervalView, MetricView, ReportView


@dataclass(frozen=True)
class _PolicyOutcome:
    """Keep the visible label, explanation and visual cue in agreement."""

    label: str
    reading: str
    tone: str


_UNAVAILABLE = _PolicyOutcome(
    "Decision unavailable",
    "The recorded outcome is unavailable. Establish it before drawing a conclusion.",
    "unavailable",
)
_UNMET = _PolicyOutcome(
    "Policy not met",
    "Inspect the unmet checks before considering release.",
    "fail",
)
_POLICY_OUTCOMES = {
    "pass": _PolicyOutcome(
        "Policy satisfied",
        "The recorded checks passed. Release approval is separate.",
        "pass",
    ),
    "fail": _UNMET,
    "regression": _UNMET,
    "insufficient_evidence": _PolicyOutcome(
        "More evidence needed",
        "The recorded evidence cannot support a conclusion yet.",
        "insufficient",
    ),
}


def decision_label(value: str) -> str:
    return _POLICY_OUTCOMES.get(value, _UNAVAILABLE).label


def decision_reading(value: str) -> str:
    return _POLICY_OUTCOMES.get(value, _UNAVAILABLE).reading


def _tone(value: str) -> str:
    return _POLICY_OUTCOMES.get(value, _UNAVAILABLE).tone


def _status(check: CheckView) -> str:
    return (
        "Passed"
        if check.passed is True
        else "Not met"
        if check.passed is False
        else "Unavailable"
    )


def _interval_label(view: IntervalView, *, compact: bool = False) -> str:
    """Name the interval without repeating its measured bounds."""
    label = view.label
    if compact:
        label = label.replace("confidence interval", "CI")
    elif view.method:
        label += f" ({view.method})"
    return label


def _interval_summary(view: IntervalView, *, compact: bool = False) -> str:
    """Format interval values for the change tile and accessible description."""
    label = _interval_label(view, compact=compact)
    lower = view.display(view.lower, signed=view.neutral == 0)
    upper = view.display(view.upper, signed=view.neutral == 0)
    return f"{label}: {lower} to {upper} {view.unit}".strip()


def _interval_reading(view: IntervalView) -> tuple[tuple[str, str], ...]:
    """Explain geometry and endpoint rules without recalculating a verdict."""
    change = "The marker shows the observed change between candidate and baseline."
    if view.unit == "pp":
        change += " A change in percentage points (pp) is the candidate percentage minus the baseline percentage."
    elif view.unit == "ratio":
        change += " A ratio divides the candidate value by the baseline value; 1 means no change."
    reading = [
        ("Change", change),
        (
            "Interval",
            "The bar shows uncertainty around that change. Its left endpoint is the lower bound; its right endpoint is the upper bound. The interval level does not tell you how often model runs would pass or fail the policy.",
        ),
    ]
    if view.threshold is not None and view.threshold_direction in {
        "minimum",
        "maximum",
    }:
        reading.append(
            (
                "Policy rule",
                "The paired lower bound (left endpoint) must be at least the policy minimum. The whole interval must lie on the allowed side of the threshold for this bound check to pass."
                if view.threshold_direction == "minimum"
                else "The upper bound (right endpoint) must be at most the policy maximum. The whole interval must lie on the allowed side of the threshold for this bound check to pass.",
            )
        )
    if view.neutral is not None:
        reading.append(
            (
                "No change",
                "The dashed line marks no change. An interval crossing it includes changes in either direction. A worse observed score describes this run; policy rejection alone does not prove worse performance beyond these cases.",
            )
        )
    return tuple(reading)


_INTERPRETATION_NOTE = (
    "Generated interpretation of recorded evidence. Use the signed evidence for "
    "verification and the owner's decision record for approval."
)
_DECISION_CONTEXT = (
    "Intended use and business context: Not supplied",
    "Decision owner and recommendation: Not supplied",
    "Organizational approval: Not recorded by this report",
)
_UNSIGNED_DECISION = (
    "Review the recorded limits and compare the tested cases with the intended use. "
    "Keep the original evidence unchanged. Recipient verification requires a new signed package."
)
UNSIGNED_ACTION = (
    "For recipient verification, ask the evaluator to use the original inputs and "
    "--signing-key to create new signed evidence in a fresh directory. Keep this copy unchanged."
)
_NEXT_DECISION = (
    "Compare the tested cases and requirements with the intended workload. "
    "Resolve required findings and verify the evidence with independently approved inputs. "
    "Record who accepts the remaining risks and which uses are excluded. "
    "Before rollout, name the monitoring owner, the trigger for restoring the baseline "
    "and the changes that require another review."
)
_MISSING_LIMITATIONS = (
    "Limitations were not supplied with this view. Their absence does not establish "
    "that the evaluated scope covers the intended use."
)
_MISSING_ASSURANCE = "Reporting checks were not supplied with this view."
_MISSING_CHECKS = (
    "Decision check details were not supplied with this view. Consult the original "
    "evidence before interpreting the recorded result."
)


def _interpretation_note(view: ReportView) -> str:
    if view.review:
        return (
            "Decision context, recommendation and review rationale are separately "
            "authored commentary. Technical results come from the retained evidence."
        )
    if view.unsigned:
        return "Generated interpretation · Recipient verification requires signed evidence."
    return _INTERPRETATION_NOTE


def _review_action(view: ReportView) -> str:
    from invarlock.report_explorer import first_check

    if action := first_check(view):
        return action
    if view.decision == "pass":
        return (
            "Confirm the intended use and inspect the retained results locally."
            if view.unsigned
            else "Confirm the intended use. Verify independently if you have not already."
        )
    if view.decision in {"fail", "regression"}:
        return "Review the unmet requirements before considering release."
    if view.decision == "insufficient_evidence":
        return "Resolve the missing or insufficient evidence before drawing a release conclusion."
    return "Establish the recorded outcome and evidence coverage before drawing a release conclusion."


def _recommendation(view: ReportView) -> tuple[str, str]:
    if view.review:
        return "Owner recommendation", view.review.recommendation
    return "Review action", _review_action(view)


def _result_counts(view: ReportView) -> str:
    counts = dict.fromkeys(("pass", "fail", "insufficient", "unavailable"), 0)
    for metric in view.metrics:
        counts[_tone(metric.decision)] += 1
    return " · ".join(
        f"{counts[tone]} {label}"
        for tone, label in (
            ("pass", "satisfied"),
            ("fail", "not met"),
            (
                "insufficient",
                "needs more evidence"
                if counts["insufficient"] == 1
                else "need more evidence",
            ),
            ("unavailable", "unavailable"),
        )
        if counts[tone]
    )


def _change_summary(view: ReportView) -> str:
    if not view.changes:
        return "No change description was supplied with this view."
    extra = len(view.changes) - 1
    return view.changes[0] + (
        f" {extra} additional comparison note{'s' if extra != 1 else ''} under What was compared."
        if extra
        else ""
    )


def _findings(view: ReportView) -> tuple[list[tuple[int, MetricView]], str]:
    from invarlock.report_reading import needs_review

    findings = [(i, m) for i, m in enumerate(view.metrics, 1) if needs_review(m)]
    findings.sort(key=lambda pair: not pair[1].required)
    if findings:
        note = (
            "One result needs review."
            if len(view.metrics) == 1
            else f"{len(findings)} of {len(view.metrics)} metric / scope results {'needs' if len(findings) == 1 else 'need'} review."
        )
    elif view.metrics:
        note = "No failed or unresolved metric results are recorded."
    else:
        note = "Metric results are unavailable in this view."
    return findings, note


def _review_sections(view: ReportView) -> list[tuple[str, tuple[tuple[str, str], ...]]]:
    """Keep authored restrictions out of generated facts, even in the appendix."""
    # The opening covers the comparison and assurance, and the limits have
    # their own section. Never deduplicate free-form author rows by label.
    repeated = {
        "Comparison",
        "Recorded policy result",
        "Evidence authentication",
        "Evidence limit",
    }
    facts = tuple(
        (k, v)
        for k, v in view.critical_facts
        if k not in repeated
        and (k, v) not in view.assurance
        and (view.review or (k, v) not in view.subjects)
    )
    owner = view.owner_facts
    sections = []
    if facts:
        sections.append(("Generated facts", facts))
    if view.review:
        owner = (
            tuple(
                row
                for row in owner
                if row[0]
                not in {
                    "Review attribution",
                    "Authored review date",
                    "Owner next action",
                }
            )
            + view.review.context
        )
    if owner:
        sections.append(("Owner scope and conditions", owner))
    if view.review and view.review.summary:
        sections.append(("Decision rationale", view.review.summary))
    return sections


def _evidence_sections(
    view: ReportView, *, include_details: bool
) -> Iterator[tuple[str, Any]]:
    """Always retain raw identifiers when display names differ."""
    identifiers = [
        {
            "result": index,
            "metric": metric.name,
            "scope": metric.scope,
            "display_metric": metric.display_name,
            "display_scope": metric.display_scope,
        }
        for index, metric in enumerate(view.metrics, 1)
        if metric.display_name != metric.name or metric.display_scope != metric.scope
    ]
    if identifiers:
        yield "Recorded metric and scope identifiers", identifiers
    if include_details:
        yield from view.details
        yield "Exact comparison data", view.technical
