"""Resolve verifier-supplied metric policies and apply comparison gates."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from invarlock._evidence_pack_values import (
    MAX_RECORDS,
    EvidencePackError,
    _finite_number,
)
from invarlock.core.scorer_extension import ScorerExtensionBinding


def _interval_width_field(
    metric: str, scorer_binding: ScorerExtensionBinding | None
) -> str:
    if metric == "normalized_nll_per_utf8_byte" and scorer_binding is None:
        return "maximum_interval_width_ratio"
    return "maximum_interval_width_pp"


def _policy_metrics(policy: Mapping[str, object]) -> Mapping[str, object]:
    if set(policy) != {"resolved_policy"}:
        raise EvidencePackError("policy fields must contain exactly resolved_policy")
    resolved = policy.get("resolved_policy")
    if not isinstance(resolved, Mapping) or set(resolved) != {"metrics"}:
        raise EvidencePackError(
            "policy resolved_policy fields must contain exactly metrics"
        )
    metrics = resolved.get("metrics")
    if not isinstance(metrics, Mapping):
        raise EvidencePackError("policy resolved_policy.metrics must be an object")
    return metrics


def _required_metric_fields(
    metric: str, scorer_binding: ScorerExtensionBinding | None
) -> tuple[str, set[str]]:
    if scorer_binding is not None:
        return "scorer_extension", {
            "delta_min_pp",
            "scorer_id",
            "scorer_version",
            "descriptor_sha256",
            "configuration_sha256",
        }
    if metric == "exact_match":
        return "exact_match", {"delta_min_pp"}
    return "normalized_nll_per_utf8_byte", {"ratio_max"}


def _validate_sample_limits(
    selected: Mapping[str, object], metric_name: str, interval_width_field: str
) -> None:
    minimum_record_count = selected.get("minimum_record_count")
    if (
        isinstance(minimum_record_count, bool)
        or not isinstance(minimum_record_count, int)
        or not 1 <= minimum_record_count <= MAX_RECORDS
    ):
        raise EvidencePackError(
            f"policy metrics.{metric_name}.minimum_record_count must be an "
            f"integer between 1 and {MAX_RECORDS}"
        )
    maximum_interval_width = _finite_number(
        selected.get(interval_width_field),
        label=f"policy metrics.{metric_name}.{interval_width_field}",
    )
    percentage_points = interval_width_field == "maximum_interval_width_pp"
    if maximum_interval_width <= 0.0 or (
        percentage_points and maximum_interval_width > 200.0
    ):
        suffix = " and at most 200" if percentage_points else ""
        raise EvidencePackError(
            f"policy metrics.{metric_name}.{interval_width_field} must be "
            f"positive{suffix}"
        )


def _resolved_metric_policy(
    policy: Mapping[str, object],
    *,
    metric: str,
    scorer_binding: ScorerExtensionBinding | None = None,
) -> Mapping[str, object]:
    metrics = _policy_metrics(policy)
    metric_name, expected_fields = _required_metric_fields(metric, scorer_binding)
    if set(metrics) != {metric_name}:
        raise EvidencePackError(
            f"policy metrics must contain exactly metrics.{metric_name}"
        )
    selected = metrics.get(metric_name)
    if not isinstance(selected, Mapping):
        raise EvidencePackError(f"policy metrics.{metric_name} must be an object")
    interval_width_field = _interval_width_field(metric, scorer_binding)
    sample_fields = {"minimum_record_count", interval_width_field}
    selected_fields = set(selected)
    has_sample = not sample_fields.isdisjoint(selected_fields)
    if has_sample:
        if not sample_fields <= selected_fields:
            raise EvidencePackError(
                f"policy metrics.{metric_name}.minimum_record_count and "
                f"{interval_width_field} must be provided together"
            )
        expected_fields.update(sample_fields)
    has_side_accuracy = "minimum_side_accuracy" in selected_fields
    if has_side_accuracy:
        if metric_name != "exact_match":
            raise EvidencePackError(
                f"policy metrics.{metric_name}.minimum_side_accuracy is only "
                "supported for exact_match"
            )
        expected_fields.add("minimum_side_accuracy")
    if selected_fields != expected_fields:
        raise EvidencePackError(
            f"policy metrics.{metric_name} must contain exactly the authorized fields"
        )
    if scorer_binding is not None and (
        selected.get("scorer_id") != scorer_binding.scorer_id
        or selected.get("scorer_version") != scorer_binding.scorer_version
        or selected.get("descriptor_sha256") != scorer_binding.descriptor_sha256
        or selected.get("configuration_sha256") != scorer_binding.configuration_sha256
    ):
        raise EvidencePackError(
            "policy scorer_extension pin does not match the request binding"
        )
    if has_sample:
        _validate_sample_limits(selected, metric_name, interval_width_field)
    if has_side_accuracy:
        minimum_side_accuracy = _finite_number(
            selected["minimum_side_accuracy"],
            label=f"policy metrics.{metric_name}.minimum_side_accuracy",
        )
        if not 0.0 <= minimum_side_accuracy <= 1.0:
            raise EvidencePackError(
                f"policy metrics.{metric_name}.minimum_side_accuracy must be "
                "between 0 and 1"
            )
    return selected


def policy_sample_requirements(
    policy: Mapping[str, object],
    *,
    metric: str,
    scorer_binding: ScorerExtensionBinding | None = None,
) -> dict[str, int | float]:
    """Return validated sample and precision requirements for a metric policy."""

    selected = _resolved_metric_policy(
        policy,
        metric=metric,
        scorer_binding=scorer_binding,
    )
    if "minimum_record_count" not in selected:
        return {}
    width_field = _interval_width_field(metric, scorer_binding)
    return {
        "minimum_record_count": cast(int, selected["minimum_record_count"]),
        width_field: cast(float, selected[width_field]),
    }


def _sample_qualification(
    selected_policy: Mapping[str, object],
    *,
    metric: str,
    scorer_binding: ScorerExtensionBinding | None,
    record_count: int,
    interval_lower: float,
    interval_upper: float,
) -> dict[str, object] | None:
    """Resolve verifier-replayable sample sufficiency from an authorized policy."""

    if "minimum_record_count" not in selected_policy:
        return None
    width_field = _interval_width_field(metric, scorer_binding)
    unit = "ratio" if width_field.endswith("_ratio") else "percentage_points"
    minimum = cast(int, selected_policy["minimum_record_count"])
    maximum = cast(float, selected_policy[width_field])
    observed_width = interval_upper - interval_lower
    record_count_passed = record_count >= minimum
    interval_width_passed = observed_width <= maximum
    return {
        "record_count": {
            "minimum": minimum,
            "observed": record_count,
            "passed": record_count_passed,
        },
        "interval_width": {
            "maximum": maximum,
            "observed": observed_width,
            "unit": unit,
            "passed": interval_width_passed,
        },
        "passed": record_count_passed and interval_width_passed,
    }


def _side_accuracy_qualification(
    selected_policy: Mapping[str, object],
    *,
    baseline_mean: float,
    subject_mean: float,
) -> tuple[dict[str, object] | None, bool]:
    if "minimum_side_accuracy" not in selected_policy:
        return None, True
    minimum = cast(float, selected_policy["minimum_side_accuracy"])
    baseline_passed = baseline_mean >= minimum
    subject_passed = subject_mean >= minimum
    qualification = {
        "minimum": minimum,
        "baseline": {"observed": baseline_mean, "passed": baseline_passed},
        "subject": {"observed": subject_mean, "passed": subject_passed},
        "passed": baseline_passed and subject_passed,
    }
    return qualification, baseline_passed and subject_passed


def _comparison_gate(
    metric: str,
    value: float,
    policy: Mapping[str, object],
    *,
    interval_lower: float,
    interval_upper: float,
) -> tuple[dict[str, object], bool]:
    """Apply a ratio ceiling to the upper endpoint or a delta floor to the lower."""
    if metric == "normalized_nll_per_utf8_byte":
        limit = _finite_number(
            policy.get("ratio_max"), label=f"policy {metric}.ratio_max"
        )
        if limit <= 0:
            raise EvidencePackError(f"policy {metric}.ratio_max must be positive")
        return {
            "kind": "normalized_nll_ratio",
            "value": value,
            "maximum": limit,
        }, interval_upper <= limit

    name = "exact_match" if metric == "exact_match" else "scorer_extension"
    limit = _finite_number(
        policy.get("delta_min_pp"), label=f"policy {name}.delta_min_pp"
    )
    if not -100.0 <= limit <= 100.0:
        raise EvidencePackError(
            f"policy {name}.delta_min_pp must be between -100 and 100"
        )
    return {
        "kind": f"{name}_delta_pp",
        "value": 0.0 if value == 0 else value,
        "minimum": limit,
    }, interval_lower >= limit
