"""Build the shared report view from validated native facts without file access."""

from __future__ import annotations

from typing import Any

from invarlock.evidence_explanation import core_policy_checks
from invarlock.report_presentation import (
    CheckView,
    IntervalView,
    MatchChanges,
    MetricView,
    ReportView,
    ScoreView,
    number,
)


def _native_policy_summary(
    report: dict[str, Any], checks: tuple[CheckView, ...]
) -> str:
    """Explain the recorded gate without treating a bound failure as degradation."""
    if report["verdict"] == "pass":
        return "The uncertainty interval is within the required range, and the other configured checks passed."
    comparison = report["comparison"]
    value = comparison["value"]
    if not checks[0].passed:
        if comparison["kind"] == "exact_match_delta_pp":
            minimum = comparison["minimum"]
            if minimum <= value < 0:
                return (
                    "The observed loss was within the allowance, but a loss greater than "
                    + number(-minimum)
                    + " percentage points could not be ruled out."
                )
            if minimum <= 0 <= value:
                return "The observed score did not decline, but a loss beyond the policy allowance could not be ruled out."
            if value < minimum <= 0:
                return "The observed loss exceeded the policy allowance."
            return "The comparison did not establish the improvement required by the policy."
        if comparison["kind"] == "normalized_nll_ratio":
            return (
                "The observed candidate-to-baseline NLL ratio was within the limit, but its uncertainty interval extended beyond it."
                if value <= comparison["maximum"]
                else "The observed candidate-to-baseline NLL ratio exceeded the policy limit."
            )
        return (
            "The comparison did not establish the score change required by the policy."
        )
    explanations = {
        "Record count": "There were too few paired records to meet the policy requirement.",
        "Interval width": "The uncertainty interval was wider than the policy permits.",
        "Baseline accuracy": "The baseline accuracy was below the required minimum.",
        "Candidate accuracy": "The candidate accuracy was below the required minimum.",
    }
    return next(
        explanations[check.name] for check in checks[1:] if check.passed is False
    )


def _metric_details(
    report: dict[str, Any],
    observations: list[dict[str, Any]],
    *,
    exact: bool,
    ratio: bool,
) -> tuple[tuple[str, ...], tuple[tuple[str, Any], ...]]:
    notes = [
        "Lower scores are better; the change is the candidate-to-baseline ratio."
        if ratio
        else "Higher scores are better; the change is candidate minus baseline in percentage points.",
        "The policy tests the interval bound, not just the observed change.",
    ]
    if "sample_qualification" not in report:
        notes.append(
            "This policy does not specify a minimum sample count or interval-width requirement."
        )
    if exact and "side_accuracy" not in report:
        notes.append("This policy does not specify an absolute accuracy floor.")
    details: list[tuple[str, Any]] = []
    if "paired_binary" in report:
        details.append(("Paired outcome analysis", report["paired_binary"]))
    if "derived_measurements" in report:
        details.append(
            ("Derived likelihood interpretation", report["derived_measurements"])
        )
        measurement = report["derived_measurements"]["perplexity_ratio"]
        if measurement["status"] == "available":
            notes.extend(
                (
                    "Baseline perplexity: "
                    + number(
                        measurement["baseline_perplexity"],
                        distinct_from=measurement["subject_perplexity"],
                    )
                    + ".",
                    "Candidate perplexity: "
                    + number(
                        measurement["subject_perplexity"],
                        distinct_from=measurement["baseline_perplexity"],
                    )
                    + ".",
                    "Perplexity ratio: "
                    + number(measurement["ratio"], distinct_from=1)
                    + ". These derived values do not affect acceptance.",
                )
            )
        else:
            notes.append(
                "Perplexity interpretation unavailable: "
                + measurement["reason"].replace("_", " ")
                + ". Acceptance uses normalized NLL per expected UTF-8 byte."
            )
    if observations:
        details.append(("Authenticated observations", observations))
        notes.append(
            "Authenticated observations are supplementary; the paired metric and policy remain the complete acceptance calculation."
        )
    return tuple(notes), tuple(details)


def _interval_view(
    report: dict[str, Any], *, paired_outcomes: str | None, ratio: bool
) -> IntervalView:
    comparison = report["comparison"]
    uncertainty = report["uncertainty"]
    label = (
        "Paired 95% confidence interval"
        if uncertainty["scope"] == "paired_binary_outcomes"
        else "95% finite-schedule resampling interval"
    )
    unit = "ratio" if ratio else "pp"
    basis: tuple[str, ...]
    if paired_outcomes is not None:
        basis = (
            f"Baseline and candidate are paired on the same {report['record_count']:,} cases. Newcombe hybrid score uses their paired match outcomes to form a nominal 95% confidence interval for the accuracy change.",
            paired_outcomes,
            "Change is candidate accuracy minus baseline accuracy in percentage points, not relative percent change. The 95% confidence level describes the interval method, not the share of correct answers.",
            "This exact-match method uses a fixed 95% confidence level; the allowed-loss threshold is a separate policy choice. Under suitable sampling and independent-pair assumptions, the method aims for intervals to cover the underlying accuracy difference in about 95% of repeated studies. This is not the probability that the candidate exceeds the allowed loss, and these cases are not automatically representative of production.",
        )
    else:
        basis = (
            f"The declared percentile method resamples the same {report['record_count']:,} paired records with replacement, keeping each baseline and candidate result together. Its retained resampling count is {uncertainty['replicates']:,}.",
            "The interval covers the central 95% of the paired resampling distribution for the candidate-to-baseline mean NLL ratio. Each side's NLL uses nats per expected UTF-8 byte."
            if ratio
            else "The interval covers the central 95% of the paired resampling distribution for candidate-minus-baseline mean score change, in the displayed change units.",
            "This describes resampling of the fixed recorded schedule; it is not a population confidence interval or a claim that the sample represents production traffic.",
        )
    return IntervalView(
        lower=uncertainty["lower"],
        upper=uncertainty["upper"],
        estimate=comparison["value"],
        threshold=comparison["maximum" if ratio else "minimum"],
        label=label,
        unit=unit,
        threshold_direction="maximum" if ratio else "minimum",
        neutral=1.0 if ratio else 0.0,
        method="Newcombe hybrid score"
        if paired_outcomes is not None
        else "Paired percentile resampling",
        basis=basis,
    )


def _explanations(
    record_count: int,
    observations: list[dict[str, Any]],
    *,
    paired_outcomes: str | None,
) -> tuple[tuple[str, str], ...]:
    explanations = [
        (
            "Retained population",
            f"{record_count} paired records. Attempted or excluded records outside the authenticated schedule are unknown.",
        )
    ]
    if paired_outcomes is not None:
        explanations.append(("Paired outcomes", paired_outcomes))
    for observation in observations:
        payload = observation["payload"]
        scalar = [
            (k, v)
            for k, v in payload.items()
            if isinstance(v, (str, int, float, bool)) or v is None
        ]
        explanations.append(
            (
                f"Observation {observation['observation_id']} ({observation['kind']}, {observation['scope']})",
                "; ".join(f"{k}: {v}" for k, v in scalar)
                + ". Bound supplementary observation, not an acceptance requirement. Structured fields and complete bindings remain in technical details.",
            )
        )
    return tuple(explanations)


def _report_view(
    report: dict[str, Any],
    *,
    evidence_signer: str,
    observations: list[dict[str, Any]],
    subjects: tuple[tuple[str, str], ...] = (),
    context: tuple[tuple[str, str], ...] = (),
    changes: tuple[str, ...] = (),
) -> ReportView:
    """Explain validated canonical facts without creating acceptance authority."""
    comparison = report["comparison"]
    kind = comparison["kind"]
    exact = kind == "exact_match_delta_pp"
    ratio = kind == "normalized_nll_ratio"
    checks = tuple(CheckView(**check) for check in core_policy_checks(report))
    summary = _native_policy_summary(report, checks)
    names = {
        "exact_match": "Exact-match accuracy",
        "normalized_nll_per_utf8_byte": "Normalized negative log-likelihood",
    }
    notes, details = _metric_details(report, observations, exact=exact, ratio=ratio)
    scores = ScoreView(
        "accuracy" if exact else "loss" if ratio else "score",
        report["baseline"]["mean_score"],
        report["subject"]["mean_score"],
        "lower" if ratio else "higher",
    )
    accuracy = report.get("side_accuracy")
    baseline, candidate = scores.labels(
        "nats / byte" if ratio else "score",
        percentage=exact,
        limits=(accuracy["minimum"],) if accuracy else (),
    )
    paired = report.get("paired_binary") if exact else None
    baseline_matches = (
        paired["both_pass"] + paired["baseline_pass_subject_fail"] if paired else None
    )
    subject_matches = (
        paired["both_pass"] + paired["baseline_fail_subject_pass"] if paired else None
    )
    paired_outcomes = None
    if exact:
        assert paired is not None
        paired_outcomes = (
            f"Both matched: {paired['both_pass']:,}; "
            f"baseline only: {paired['baseline_pass_subject_fail']:,}; "
            f"candidate only: {paired['baseline_fail_subject_pass']:,}; "
            f"neither matched: {paired['both_fail']:,}."
        )
    interval = _interval_view(report, paired_outcomes=paired_outcomes, ratio=ratio)

    metric = MetricView(
        match_changes=MatchChanges(
            paired["baseline_pass_subject_fail"],
            paired["baseline_fail_subject_pass"],
            both_matched=paired["both_pass"],
            both_missed=paired["both_fail"],
        )
        if paired
        else None,
        quality_floor="configured"
        if report.get("side_accuracy") is not None
        else "absent",
        evidence_source="reports/evaluation.report.json#",
        name=names.get(report["metric"], report["metric"]),
        scores=scores,
        scope="All paired records",
        decision=report["verdict"],
        baseline=baseline,
        candidate=candidate,
        change=number(
            comparison["value"], signed=not ratio, distinct_from=1 if ratio else None
        )
        + " "
        + interval.unit,
        count=f"{report['record_count']:,}",
        baseline_detail=f"{baseline_matches:,} of {report['record_count']:,} matched"
        if baseline_matches is not None
        else "",
        candidate_detail=f"{subject_matches:,} of {report['record_count']:,} matched"
        if subject_matches is not None
        else "",
        explanation=summary,
        checks=checks,
        interval=interval,
        notes=notes,
    )
    summary += (
        f" The candidate matched the expected answer in {subject_matches:,} of {metric.count} cases, "
        f"compared with {baseline_matches:,} for the baseline. "
        f"Accuracy changed from {metric.baseline} to {metric.candidate}, a change of {metric.change}."
        if exact
        else (
            f" Across {metric.count} paired records, the candidate scored {metric.candidate}, "
            f"compared with {metric.baseline} for the baseline, "
            + (
                f"a candidate-to-baseline ratio of {number(comparison['value'], distinct_from=1)}."
                if ratio
                else f"a change of {metric.change}."
            )
        )
    )
    return ReportView(
        explanations=_explanations(
            report["record_count"],
            observations,
            paired_outcomes=paired_outcomes,
        ),
        title="InvarLock comparison report",
        family="Runtime evaluation evidence",
        decision=report["verdict"],
        summary=summary,
        metrics=(metric,),
        assurance=(
            (
                "Bundle integrity",
                "Inventory, checksums and embedded evidence signature verified.",
            ),
            ("Recorded policy result", "Read from the authenticated canonical report."),
            (
                "Independent recipient acceptance",
                "Not performed by report. An embedded signer is not a recipient-owned trust anchor.",
            ),
        ),
        identity=(
            ("Comparison", report["comparison_id"]),
            ("Metric", report["metric"]),
            ("Policy", report["policy_digest"]),
            ("Evidence signer", evidence_signer),
        ),
        subjects=subjects,
        context=context,
        changes=changes,
        next_steps=(
            "Review the decision checks and their requirements.",
            "Run invarlock verify with your independently supplied trust profile and receipt destination to create the signed acceptance or rejection receipt.",
            "Keep this report alongside the original immutable evidence and the separate verification receipt.",
        ),
        limitations=(
            "This report summarizes the evidence bundle. Rendering checks its integrity and embedded signature; independent acceptance requires verification with your own trust inputs.",
            "Results apply to the recorded cases, metric and policy. A pass does not establish general model quality, safety or representative production performance.",
            "The interval describes paired binary outcomes under its stated method. Population interpretation requires an appropriate sampling design."
            if exact
            else "The resampling interval describes stability on the authenticated schedule, not population uncertainty or representativeness.",
        ),
        details=details,
        technical=report,
        technical_note=(
            "The exact two-sided McNemar p-value is positive. Very small values can round to 0.0. "
            "The accuracy change check uses the lower bound of the paired interval."
            if paired and paired["mcnemar_exact_two_sided_p_value"] == 0
            else ""
        ),
    )
