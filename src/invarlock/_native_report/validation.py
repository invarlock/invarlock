"""Validate the canonical comparison and reconcile its recorded policy verdict."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

from invarlock._native_report import checks
from invarlock.core.scorer_extension import ScorerExtensionError, decode_scorer_binding
from invarlock.evidence_pack_contract import (
    COMPARISON_REPORT_FORMAT,
    EvidencePackError,
    validated_derived_measurements,
)
from invarlock.paired_exact_match import PAIRED_CONFIDENCE_INTERVAL_METHOD
from invarlock.report_result import EvidenceReportError


@dataclass(frozen=True)
class _Comparison:
    metric: str
    count: int
    side_means: dict[str, float]
    kind: str
    value: float
    limit: float


def _validate_report_fields(report: dict[str, Any]) -> None:
    if report.get("format") != COMPARISON_REPORT_FORMAT:
        raise EvidenceReportError(
            f"canonical comparison report format is invalid, expected {COMPARISON_REPORT_FORMAT}"
        )
    expected = {
        "format",
        "comparison_id",
        "metric",
        "record_count",
        "baseline",
        "subject",
        "comparison",
        "uncertainty",
        "policy_digest",
        "verdict",
    }
    metric = report.get("metric")
    if metric == "exact_match":
        expected.add("paired_binary")
    elif metric == "normalized_nll_per_utf8_byte":
        expected.add("derived_measurements")
    else:
        expected.update({"scorer_extension", "scorer_replay"})
    if "sample_qualification" in report:
        expected.add("sample_qualification")
    if "side_accuracy" in report:
        expected.add("side_accuracy")
    if set(report) != expected:
        raise EvidenceReportError("canonical comparison report fields are invalid")
    for field in ("comparison_id", "metric", "policy_digest"):
        if not isinstance(report.get(field), str) or not report[field]:
            raise EvidenceReportError(f"canonical report {field} is invalid")


def _comparison_terms(
    report: dict[str, Any], *, metric: str
) -> tuple[str, float, float]:
    comparison = report.get("comparison")
    if not isinstance(comparison, dict):
        raise EvidenceReportError("canonical report comparison is invalid")
    kind = comparison.get("kind")
    limit_field = "maximum" if kind == "normalized_nll_ratio" else "minimum"
    if (
        not isinstance(kind, str)
        or kind
        not in {
            "exact_match_delta_pp",
            "normalized_nll_ratio",
            "scorer_extension_delta_pp",
        }
        or set(comparison) != {"kind", "value", limit_field}
    ):
        raise EvidenceReportError("canonical report comparison is invalid")
    comparison_value = checks.number(comparison["value"], field="comparison.value")
    limit = checks.number(comparison[limit_field], field=f"comparison.{limit_field}")
    expected_kind = {
        "exact_match": "exact_match_delta_pp",
        "normalized_nll_per_utf8_byte": "normalized_nll_ratio",
    }.get(metric)
    if expected_kind is None:
        try:
            binding = decode_scorer_binding(report.get("scorer_extension"))
        except ScorerExtensionError as exc:
            raise EvidenceReportError(str(exc)) from exc
        replay = report.get("scorer_replay")
        if (
            binding.scorer_id != metric
            or not isinstance(replay, dict)
            or set(replay) != {"baseline", "subject"}
        ):
            raise EvidenceReportError("canonical report scorer binding is invalid")
        expected_kind = "scorer_extension_delta_pp"
    if kind != expected_kind:
        raise EvidenceReportError(
            "canonical report metric and comparison kind do not agree"
        )
    return kind, comparison_value, limit


def _comparison_report_shape(
    report: dict[str, Any],
) -> _Comparison:
    _validate_report_fields(report)
    metric = cast(str, report["metric"])
    count = report.get("record_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise EvidenceReportError("canonical report record_count is invalid")
    side_means: dict[str, float] = {}
    for side in ("baseline", "subject"):
        value = report.get(side)
        if not isinstance(value, dict) or set(value) != {"mean_score"}:
            raise EvidenceReportError(f"canonical report {side} is invalid")
        side_means[side] = checks.number(
            value["mean_score"], field=f"{side}.mean_score"
        )
    kind, comparison_value, limit = _comparison_terms(report, metric=metric)
    verdict = report.get("verdict")
    if not isinstance(verdict, str) or verdict not in {"pass", "fail"}:
        raise EvidenceReportError("canonical report verdict is invalid")
    return _Comparison(
        metric=metric,
        count=count,
        side_means=side_means,
        kind=kind,
        value=comparison_value,
        limit=limit,
    )


def _comparison_uncertainty(
    report: dict[str, Any], *, metric: str
) -> tuple[dict[str, Any], float, float]:
    uncertainty = report.get("uncertainty")
    if not isinstance(uncertainty, dict):
        raise EvidenceReportError("canonical report uncertainty is invalid")
    if metric == "exact_match":
        if set(uncertainty) != {
            "method",
            "scope",
            "interval_mass",
            "lower",
            "upper",
        }:
            raise EvidenceReportError("canonical report uncertainty is invalid")
        if uncertainty.get("method") != PAIRED_CONFIDENCE_INTERVAL_METHOD:
            raise EvidenceReportError("canonical report uncertainty method is invalid")
        if uncertainty.get("scope") != "paired_binary_outcomes":
            raise EvidenceReportError("canonical report uncertainty scope is invalid")
    else:
        if set(uncertainty) != {
            "method",
            "scope",
            "interval_mass",
            "replicates",
            "lower",
            "upper",
        }:
            raise EvidenceReportError("canonical report uncertainty is invalid")
        if uncertainty.get("method") != "paired_percentile_bootstrap_sha256_v1":
            raise EvidenceReportError("canonical report uncertainty method is invalid")
        if uncertainty.get("scope") != "authenticated_schedule":
            raise EvidenceReportError("canonical report uncertainty scope is invalid")
        if uncertainty.get("replicates") != 2048:
            raise EvidenceReportError(
                "canonical report uncertainty replicates are invalid"
            )
    if uncertainty.get("interval_mass") != 0.95:
        raise EvidenceReportError("canonical report uncertainty mass is invalid")
    lower = checks.number(uncertainty.get("lower"), field="uncertainty.lower")
    upper = checks.number(uncertainty.get("upper"), field="uncertainty.upper")
    if lower > upper:
        raise EvidenceReportError("canonical report uncertainty bounds are invalid")
    return uncertainty, lower, upper


def _check_comparison_value(value: float, expected: float) -> None:
    if not math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise EvidenceReportError(
            "canonical report comparison value does not match the side means"
        )


def _comparison_acceptance(report: dict[str, Any], comparison: _Comparison) -> bool:
    uncertainty, lower, upper = _comparison_uncertainty(
        report, metric=comparison.metric
    )
    side_means = comparison.side_means
    baseline_mean = side_means["baseline"]
    subject_mean = side_means["subject"]
    if comparison.kind in {"exact_match_delta_pp", "scorer_extension_delta_pp"}:
        if not 0.0 <= baseline_mean <= 1.0 or not 0.0 <= subject_mean <= 1.0:
            raise EvidenceReportError(
                "canonical report score means must be between zero and one"
            )
        if not -100.0 <= comparison.value <= 100.0:
            raise EvidenceReportError(
                "canonical report score comparison is out of range"
            )
        if not -100.0 <= comparison.limit <= 100.0:
            raise EvidenceReportError(
                "canonical report score policy limit is out of range"
            )
        if not -100.0 <= lower <= upper <= 100.0:
            raise EvidenceReportError(
                "canonical report score uncertainty is out of range"
            )
        _check_comparison_value(
            comparison.value, (subject_mean - baseline_mean) * 100.0
        )
        if comparison.kind == "exact_match_delta_pp":
            checks.validate_paired_binary(
                report.get("paired_binary"),
                record_count=comparison.count,
                comparison_value=comparison.value,
                uncertainty=uncertainty,
            )
            paired = report["paired_binary"]
            for side, discordant in (
                ("baseline", "baseline_pass_subject_fail"),
                ("subject", "baseline_fail_subject_pass"),
            ):
                expected_mean = (
                    paired["both_pass"] + paired[discordant]
                ) / comparison.count
                if not math.isclose(
                    side_means[side], expected_mean, rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise EvidenceReportError(
                        "canonical report side means do not match paired outcome counts"
                    )
        passed = lower >= comparison.limit
    else:
        if baseline_mean <= 0.0 or subject_mean < 0.0:
            raise EvidenceReportError(
                "canonical report ratio means must be non-negative with a positive baseline"
            )
        if comparison.value < 0.0 or comparison.limit <= 0.0 or lower < 0.0:
            raise EvidenceReportError(
                "canonical report ratio comparison and uncertainty are invalid"
            )
        expected_value = subject_mean / baseline_mean
        try:
            validated_derived_measurements(report.get("derived_measurements"))
        except EvidencePackError as exc:
            raise EvidenceReportError(
                f"canonical report derived measurements are invalid: {exc}"
            ) from exc
        passed = upper <= comparison.limit
        _check_comparison_value(comparison.value, expected_value)
    if "sample_qualification" in report:
        sample_passed = checks.validate_sample_qualification(
            report["sample_qualification"],
            metric=comparison.metric,
            record_count=comparison.count,
            interval_lower=lower,
            interval_upper=upper,
        )
        passed = passed and sample_passed
    if "side_accuracy" in report:
        accuracy_passed = checks.validate_side_accuracy(
            report["side_accuracy"], metric=comparison.metric, side_means=side_means
        )
        passed = passed and accuracy_passed
    return passed


def validate_comparison_report(report: dict[str, Any]) -> dict[str, Any]:
    comparison = _comparison_report_shape(report)
    passed = _comparison_acceptance(report, comparison)
    expected_verdict = "pass" if passed else "fail"
    if report["verdict"] != expected_verdict:
        raise EvidenceReportError(
            "canonical report verdict does not match the uncertainty bound and policy limit"
        )
    return report
