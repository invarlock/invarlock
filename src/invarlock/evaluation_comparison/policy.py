"""Policy rules shared by portable evidence binding and local comparison."""

from __future__ import annotations

import math
from typing import Any

from invarlock.core.scoring import MetricError, validate_configuration
from invarlock.evaluation_comparison.likelihood import (
    LIKELIHOOD_METRIC,
    validate_likelihood_policy,
)
from invarlock.evaluation_record_contracts.contracts import (
    EvaluationRecordsError,
    validate,
)


def _validate_recorded(metric: dict[str, Any], *, portable: bool) -> None:
    # Portable callers report the incompatible input group. Local comparison
    # identifies the exact rule that prevented scoring.
    provenance = metric.get("accepted_provenance", {})
    missing = not provenance or not metric.get("score_key")
    if missing or metric["configuration"]:
        if portable:
            raise EvaluationRecordsError(
                "recorded metric requires provenance and score_key, without configuration"
            )
        raise EvaluationRecordsError(
            "recorded metric requires explicit accepted_provenance and score_key"
            if missing
            else "recorded metric cannot redefine the recorded scorer"
        )

    wrong_unit = provenance["unit"] != metric["unit"]
    missing_rubric = (
        provenance["kind"] in {"judge", "human"} and provenance["rubric_digest"] is None
    )
    if wrong_unit or missing_rubric:
        if portable:
            raise EvaluationRecordsError("recorded metric provenance is inconsistent")
        raise EvaluationRecordsError(
            "recorded metric unit differs from approved provenance"
            if wrong_unit
            else "recorded rating provenance requires an approved rubric digest"
        )


def _validate_recomputed(metric: dict[str, Any], *, portable: bool) -> None:
    if "score_key" in metric or "accepted_provenance" in metric:
        raise EvaluationRecordsError(
            "recomputed metrics cannot accept recorded provenance"
        )
    if metric["direction"] != "higher" or metric["unit"] != "score":
        raise EvaluationRecordsError(
            "deterministic scorers require higher-is-better score units"
            if portable
            else "deterministic scorers use higher-is-better scores in [0,1]"
        )
    try:
        validate_configuration(
            metric["kind"], metric["configuration"], portable=portable
        )
    except MetricError as exc:
        raise EvaluationRecordsError(str(exc)) from exc


def validate_recorded_provenance(
    metric: dict[str, Any], baseline: dict[str, Any], subject: dict[str, Any]
) -> None:
    """Check the approved source of a recorded score on both sides."""
    for run in (baseline, subject):
        if (
            run["score_provenance"].get(metric["score_key"])
            != metric["accepted_provenance"]
        ):
            raise EvaluationRecordsError(
                f"metric {metric['name']}: scorer provenance differs from approved policy"
            )


def validate_policy(policy: dict[str, Any], *, portable: bool) -> None:
    """Check the same policy rules, requiring a matching runtime only for local scoring."""
    validate(policy, "policy")
    names = [m["name"] for m in policy["metrics"]]
    slices = [s["name"] for s in policy["slices"]]
    if (
        len(names) != len(set(names))
        or len(slices) != len(set(slices))
        or "overall" in slices
    ):
        raise EvaluationRecordsError(
            "metric and slice names must be unique; overall is reserved"
        )
    for metric in policy["metrics"]:
        if metric["kind"] == "recorded":
            _validate_recorded(metric, portable=portable)
        elif metric["kind"] == LIKELIHOOD_METRIC:
            validate_likelihood_policy(metric)
        else:
            _validate_recomputed(metric, portable=portable)
        if metric.get("subject_minimum", -math.inf) > metric.get(
            "subject_maximum", math.inf
        ):
            raise EvaluationRecordsError("subject minimum exceeds maximum")
