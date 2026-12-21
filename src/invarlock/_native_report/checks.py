"""Reconcile reported paired outcomes, sample requirements and accuracy floors."""

from __future__ import annotations

import math
from typing import Any

from invarlock._numeric import finite_float
from invarlock.paired_exact_match import (
    PairedExactMatchError,
    paired_exact_match_statistics,
)
from invarlock.report_result import EvidenceReportError


def number(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceReportError(f"canonical report {field} must be a number")
    result = finite_float(value)
    if result is None:
        raise EvidenceReportError(f"canonical report {field} must be finite")
    return result


def _nonnegative_integer(value: object, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise EvidenceReportError(
            f"canonical report {field} must be a non-negative integer"
        )
    return value


def validate_paired_binary(
    value: object,
    *,
    record_count: int,
    comparison_value: float,
    uncertainty: dict[str, Any],
) -> None:
    expected_fields = {
        "baseline_pass_subject_fail",
        "baseline_fail_subject_pass",
        "both_pass",
        "both_fail",
        "discordant_pairs",
        "mcnemar_exact_two_sided_p_value",
        "effect_size_pp",
        "effect_size_confidence_interval",
    }
    if not isinstance(value, dict) or set(value) != expected_fields:
        raise EvidenceReportError("canonical report paired_binary is invalid")
    regressions = _nonnegative_integer(
        value["baseline_pass_subject_fail"],
        field="paired_binary.baseline_pass_subject_fail",
    )
    improvements = _nonnegative_integer(
        value["baseline_fail_subject_pass"],
        field="paired_binary.baseline_fail_subject_pass",
    )
    both_pass = _nonnegative_integer(
        value["both_pass"], field="paired_binary.both_pass"
    )
    both_fail = _nonnegative_integer(
        value["both_fail"], field="paired_binary.both_fail"
    )
    discordant = _nonnegative_integer(
        value["discordant_pairs"], field="paired_binary.discordant_pairs"
    )
    if (
        regressions + improvements != discordant
        or regressions + improvements + both_pass + both_fail != record_count
    ):
        raise EvidenceReportError("canonical report paired_binary counts are invalid")
    baseline = [True] * both_pass + [True] * regressions
    subject = [True] * both_pass + [False] * regressions
    baseline += [False] * improvements + [False] * both_fail
    subject += [True] * improvements + [False] * both_fail
    try:
        replayed = paired_exact_match_statistics(baseline, subject)
    except PairedExactMatchError as exc:
        raise EvidenceReportError(
            f"canonical report paired_binary cannot be replayed: {exc}"
        ) from exc
    p_value = number(
        value["mcnemar_exact_two_sided_p_value"],
        field="paired_binary.mcnemar_exact_two_sided_p_value",
    )
    effect = number(value["effect_size_pp"], field="paired_binary.effect_size_pp")
    interval = value["effect_size_confidence_interval"]
    expected_interval = replayed.effect_size_confidence_interval
    if (
        not 0.0 <= p_value <= 1.0
        or not math.isclose(
            p_value,
            replayed.mcnemar_exact_two_sided_p_value,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        or not math.isclose(effect, replayed.effect_size_pp, abs_tol=1e-12)
        or not math.isclose(effect, comparison_value, abs_tol=1e-12)
        or not isinstance(interval, dict)
        or set(interval) != {"method", "confidence_level", "lower_pp", "upper_pp"}
        or interval.get("method") != expected_interval.method
        or interval.get("confidence_level") != expected_interval.confidence_level
        or not math.isclose(
            number(interval.get("lower_pp"), field="paired_binary.interval.lower_pp"),
            expected_interval.lower_pp,
            abs_tol=1e-12,
        )
        or not math.isclose(
            number(interval.get("upper_pp"), field="paired_binary.interval.upper_pp"),
            expected_interval.upper_pp,
            abs_tol=1e-12,
        )
        or not math.isclose(
            expected_interval.lower_pp,
            number(uncertainty.get("lower"), field="uncertainty.lower"),
            abs_tol=1e-12,
        )
        or not math.isclose(
            expected_interval.upper_pp,
            number(uncertainty.get("upper"), field="uncertainty.upper"),
            abs_tol=1e-12,
        )
    ):
        raise EvidenceReportError("canonical report paired_binary values are invalid")


def validate_sample_qualification(
    value: object,
    *,
    metric: str,
    record_count: int,
    interval_lower: float,
    interval_upper: float,
) -> bool:
    """Replay the closed sample-count and interval-precision qualification."""

    if not isinstance(value, dict) or set(value) != {
        "record_count",
        "interval_width",
        "passed",
    }:
        raise EvidenceReportError("canonical report sample_qualification is invalid")
    count_qualification = value.get("record_count")
    width_qualification = value.get("interval_width")
    if not isinstance(count_qualification, dict) or set(count_qualification) != {
        "minimum",
        "observed",
        "passed",
    }:
        raise EvidenceReportError(
            "canonical report sample_qualification record_count is invalid"
        )
    if not isinstance(width_qualification, dict) or set(width_qualification) != {
        "maximum",
        "observed",
        "unit",
        "passed",
    }:
        raise EvidenceReportError(
            "canonical report sample_qualification interval_width is invalid"
        )
    minimum = _nonnegative_integer(
        count_qualification.get("minimum"),
        field="sample_qualification.record_count.minimum",
    )
    observed_count = _nonnegative_integer(
        count_qualification.get("observed"),
        field="sample_qualification.record_count.observed",
    )
    maximum_width = number(
        width_qualification.get("maximum"),
        field="sample_qualification.interval_width.maximum",
    )
    observed_width = number(
        width_qualification.get("observed"),
        field="sample_qualification.interval_width.observed",
    )
    expected_unit = (
        "ratio" if metric == "normalized_nll_per_utf8_byte" else "percentage_points"
    )
    if (
        minimum < 1
        or minimum > 10_000
        or observed_count != record_count
        or maximum_width <= 0.0
        or (expected_unit == "percentage_points" and maximum_width > 200.0)
        or observed_width < 0.0
        or width_qualification.get("unit") != expected_unit
        or not math.isclose(
            observed_width,
            interval_upper - interval_lower,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    ):
        raise EvidenceReportError(
            "canonical report sample_qualification values are invalid"
        )
    count_passed = observed_count >= minimum
    width_passed = observed_width <= maximum_width
    qualified = count_passed and width_passed
    recorded_count_passed = count_qualification.get("passed")
    recorded_width_passed = width_qualification.get("passed")
    recorded_qualified = value.get("passed")
    if (
        not isinstance(recorded_count_passed, bool)
        or recorded_count_passed != count_passed
        or not isinstance(recorded_width_passed, bool)
        or recorded_width_passed != width_passed
        or not isinstance(recorded_qualified, bool)
        or recorded_qualified != qualified
    ):
        raise EvidenceReportError(
            "canonical report sample_qualification verdict is invalid"
        )
    return qualified


def validate_side_accuracy(
    value: object,
    *,
    metric: str,
    side_means: dict[str, float],
) -> bool:
    """Replay the signed per-side accuracy floor for exact-match reports."""

    if (
        metric != "exact_match"
        or not isinstance(value, dict)
        or set(value)
        != {
            "minimum",
            "baseline",
            "subject",
            "passed",
        }
    ):
        raise EvidenceReportError("canonical report side_accuracy is invalid")
    minimum = number(value.get("minimum"), field="side_accuracy.minimum")
    if not 0.0 <= minimum <= 1.0:
        raise EvidenceReportError("canonical report side_accuracy minimum is invalid")
    recorded: dict[str, bool] = {}
    for side in ("baseline", "subject"):
        qualification = value.get(side)
        if not isinstance(qualification, dict) or set(qualification) != {
            "observed",
            "passed",
        }:
            raise EvidenceReportError(
                f"canonical report side_accuracy {side} is invalid"
            )
        observed = number(
            qualification.get("observed"),
            field=f"side_accuracy.{side}.observed",
        )
        expected = side_means[side]
        passed = expected >= minimum
        recorded_passed = qualification.get("passed")
        if (
            not math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-12)
            or not isinstance(recorded_passed, bool)
            or recorded_passed != passed
        ):
            raise EvidenceReportError(
                f"canonical report side_accuracy {side} values are invalid"
            )
        recorded[side] = passed
    qualified = recorded["baseline"] and recorded["subject"]
    recorded_qualified = value.get("passed")
    if not isinstance(recorded_qualified, bool) or recorded_qualified != qualified:
        raise EvidenceReportError("canonical report side_accuracy verdict is invalid")
    return qualified
