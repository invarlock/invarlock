"""Paired, multi-metric release checks with explicit scoring assurance."""

from __future__ import annotations

import hashlib
import math
import struct
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import cache, partial
from typing import Any, cast

from invarlock.core.scoring import MetricError, score
from invarlock.evaluation_comparison.capacity import (
    DEFAULT_MAX_BOOTSTRAP_DRAWS,
    check_missing_id_capacity,
    missing_pair,
)
from invarlock.evaluation_comparison.likelihood import (
    LIKELIHOOD_METRIC,
    likelihood_statistics,
    likelihood_value,
    validate_likelihood_bindings,
    validate_likelihood_record,
)
from invarlock.evaluation_comparison.policy import (
    validate_policy,
    validate_recorded_provenance,
)
from invarlock.evaluation_record_contracts import contracts
from invarlock.evaluation_record_contracts.contracts import (
    EvaluationRecordsError,
    digest,
    validate,
)
from invarlock.evaluation_records.cases import _check_case_membership
from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.paired_exact_match import paired_exact_match_statistics

_Pair = tuple[dict[str, Any], dict[str, Any]]
BOOTSTRAP_REPLICATES = 2048
_NUMPY_BOOTSTRAP_MIN_PAIRS = 4096
_NATIVE_LITTLE_ENDIAN_UINT64 = sys.byteorder == "little" and struct.calcsize("Q") == 8
_BINARY_METRICS = frozenset(
    ("exact_match", "normalized_match", "numeric_tolerance", "json_exact")
)


class LocalWorkBudgetExceeded(EvaluationRecordsError):
    """The caller's work allowance cannot cover the complete comparison."""

    reason = "local_work_budget_exceeded"


def check_bootstrap_budget(
    policy: dict[str, Any], scope_count: int, maximum: int | None
) -> int:
    required = (
        scope_count
        * sum(m["kind"] not in _BINARY_METRICS for m in policy["metrics"])
        * BOOTSTRAP_REPLICATES
    )
    if maximum is not None and required > maximum:
        raise LocalWorkBudgetExceeded(
            f"comparison plans {required} bootstrap draws; "
            f"local budget is {maximum}. Increase the local budget "
            "only on a suitable host; the complete policy has not been evaluated."
        )
    return required


def metric_summaries(comparison: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    """Expose completed counts/reasons without copying potentially large ID lists."""
    return tuple(
        {
            "name": metric["name"],
            "slice": metric["slice"],
            "decision": metric["decision"],
            "usable_count": metric["count"] - len(metric["missing_ids"]),
            "missing_count": len(metric["missing_ids"]),
            "reasons": list(metric["reasons"]),
        }
        for metric in comparison["metrics"]
    )


def make_run(
    records: list[dict[str, Any]],
    *,
    source: dict[str, str],
    run_id: str,
    artifact_digest: str | None,
    service_identity: Mapping[str, Any] | None = None,
    score_provenance: dict[str, Any] | None = None,
    source_digest: str | None = None,
) -> dict[str, Any]:
    """Capture existing results; never execute a model or infer a trust root."""
    normalized = []
    for row in records:
        if set(row) - {
            "id",
            "input",
            "expected",
            "output",
            "scores",
            "metadata",
            "error",
            "context",
            "likelihood",
        }:
            raise EvaluationRecordsError(
                "record has unknown fields; map them explicitly in the adapter"
            )
        normalized.append(
            {"scores": {}, "metadata": {}, "error": None, "context": {}, **row}
        )
    value = {
        "format": "invarlock/evaluation-run-v1",
        "source": source,
        "run_id": run_id,
        "artifact_digest": artifact_digest,
        "source_digest": source_digest,
        "score_provenance": score_provenance or {},
        "records": normalized,
    }
    if service_identity is not None:
        value["service_identity"] = dict(service_identity)
    _check_run(value)
    # Detach caller-owned dictionaries; later mutation must be an explicit new run.
    import json

    return cast(dict[str, Any], json.loads(canonical_json_bytes(value)))


def _check_run(value: dict[str, Any]) -> None:
    validate(value, "run")
    _check_run_contents(value)


def _check_run_contents(value: dict[str, Any]) -> None:
    """Check record identities, projections and scores after schema validation."""
    from invarlock.evaluator_capture import verify_input_projection

    service_identity_digest = None
    if "service_identity" in value:
        from invarlock.evaluation_records.identity import evaluated_subject_digest

        service_identity_digest = evaluated_subject_digest(value)
    for row in value["records"]:
        verify_input_projection(row)
        validate_likelihood_record(
            row, value, service_identity_digest=service_identity_digest
        )
    ids = [row["id"] for row in value["records"]]
    if len(ids) != len(set(ids)):
        raise EvaluationRecordsError(
            "duplicate record IDs; repeated trials need distinct paired IDs"
        )


def _bootstrap_seed(pairs: list[_Pair]) -> str:
    return digest(
        [
            {key: left[key] for key in ("id", "input", "expected", "metadata")}
            for left, _ in pairs
        ]
    )


def _bootstrap_words(stream: bytes) -> Iterable[int]:
    """Read unsigned little-endian words directly when the native layout matches."""
    if _NATIVE_LITTLE_ENDIAN_UINT64:
        return memoryview(stream).cast("Q")
    return (word for (word,) in struct.iter_unpack("<Q", stream))


def _bootstrap_sampler(differences: list[float]) -> Callable[[bytes], list[float]]:
    """Map each SHAKE block to paired differences without modulo bias."""
    count = len(differences)
    ceiling = (2**64 // count) * count

    def sample(stream: bytes) -> list[float]:
        # Bind once per block to avoid three closure lookups on every draw.
        scores, size, limit = differences, count, ceiling
        return [
            scores[word % size] for word in _bootstrap_words(stream) if word < limit
        ]

    if count < _NUMPY_BOOTSTRAP_MIN_PAIRS:
        return sample
    # A missing package or incompatible compiled extension must not prevent replay.
    unavailable = (
        ImportError,
        AttributeError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    )
    try:
        import numpy as np

        values = np.asarray(differences, dtype=np.float64)
        word_type = np.dtype(np.uint64).newbyteorder("<")
        divisor = np.uint64(count)
        # For powers of two every word is valid and the ceiling exceeds uint64.
        cutoff = np.uint64(ceiling) if ceiling < 2**64 else None
    except unavailable:
        return sample

    enabled = True

    def array_sample(stream: bytes) -> list[float]:
        nonlocal enabled
        if not enabled:
            return sample(stream)
        try:
            words = np.frombuffer(stream, dtype=word_type)
            if cutoff is not None and words.max() >= cutoff:
                words = words[words < cutoff]
            accepted: list[float] = values[words % divisor].tolist()
            return accepted
        except unavailable:
            enabled = False
            return sample(stream)

    return array_sample


def _bootstrap_mean(
    sample_block: Callable[[bytes], list[float]], count: int, seed: str, replicate: int
) -> float:
    sample: list[float] = []
    block = 0
    while len(sample) < count:
        stream = hashlib.shake_256(f"{seed}:{replicate}:{block}".encode()).digest(
            count * 8
        )
        accepted = sample_block(stream)
        if sample:
            # A rejected word requires a fresh block, but only fill the shortfall.
            sample.extend(accepted[: count - len(sample)])
        else:
            sample = accepted
        block += 1
    try:
        return math.fsum(sample) / count
    except OverflowError as exc:
        raise EvaluationRecordsError(
            "metric arithmetic exceeded finite numeric range"
        ) from exc


def _interval(
    baseline: list[float],
    candidate: list[float],
    bootstrap_seed: Callable[[], str],
    binary: bool,
) -> dict[str, Any]:
    if binary:
        interval = paired_exact_match_statistics(
            [bool(v) for v in baseline], [bool(v) for v in candidate]
        ).effect_size_confidence_interval
        return {
            "lower": interval.lower_pp / 100,
            "upper": interval.upper_pp / 100,
            "method": interval.method,
            "mass": 0.95,
            "replicates": 0,
        }
    differences = [c - b for b, c in zip(baseline, candidate, strict=True)]
    if not all(math.isfinite(value) for value in differences):
        raise EvaluationRecordsError("metric arithmetic exceeded finite numeric range")
    count = len(differences)
    if min(differences) == max(differences):
        lower = upper = differences[0]
    else:
        seed = bootstrap_seed()
        sample_block = _bootstrap_sampler(differences)
        draws = sorted(
            _bootstrap_mean(sample_block, count, seed, replicate)
            for replicate in range(BOOTSTRAP_REPLICATES)
        )

        def percentile(q: float) -> float:
            position = (len(draws) - 1) * q
            low = int(position)
            return draws[low] + (draws[min(low + 1, len(draws) - 1)] - draws[low]) * (
                position - low
            )

        lower, upper = percentile(0.025), percentile(0.975)
    return {
        "lower": lower,
        "upper": upper,
        "method": "paired_mean_shake256_percentile_v1",
        "mass": 0.95,
        "replicates": BOOTSTRAP_REPLICATES,
    }


def _record_score(row: dict[str, Any], metric: dict[str, Any]) -> float:
    try:
        if metric["kind"] == "recorded":
            value = float(row["scores"][metric["score_key"]])
        elif metric["kind"] == LIKELIHOOD_METRIC:
            value = likelihood_value(row)
        else:
            value = score(
                metric["kind"], row["expected"], row["output"], metric["configuration"]
            )
    except (MetricError, ValueError, OverflowError) as exc:
        raise EvaluationRecordsError(
            f"metric {metric['name']}, record {row['id']}: {exc}"
        ) from exc
    if not math.isfinite(value):
        raise EvaluationRecordsError("record score must be finite")
    return value


def _metric_decision(
    metric: dict[str, Any], subject_mean: float, interval: dict[str, Any]
) -> tuple[str, list[str]]:
    likelihood = metric["kind"] == LIKELIHOOD_METRIC
    reasons = []
    if (
        metric["direction"] == "higher"
        and interval["lower"] < -metric["maximum_regression"]
    ):
        reasons.append("lower interval bound exceeds allowed regression")
    if metric["direction"] == "lower" and interval["upper"] > (
        metric["ratio_max"] if likelihood else metric["maximum_regression"]
    ):
        reasons.append(
            "upper ratio interval bound exceeds ratio_max"
            if likelihood
            else "upper interval bound exceeds allowed regression"
        )
    if subject_mean < metric.get(
        "subject_minimum", -math.inf
    ) or subject_mean > metric.get("subject_maximum", math.inf):
        reasons.append("subject mean fails absolute bounds")
    if reasons:
        return "regression", reasons
    if interval["upper"] - interval["lower"] > metric["maximum_interval_width"]:
        return "insufficient_evidence", ["interval is too wide"]
    return "pass", []


def _metric_result(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    metric: dict[str, Any],
    slice_name: str,
    pairs: list[_Pair],
    bootstrap_seed: Callable[[], str],
) -> dict[str, Any]:
    recorded = metric["kind"] == "recorded"
    likelihood = metric["kind"] == LIKELIHOOD_METRIC
    if likelihood:
        validate_likelihood_bindings(pairs, metric)
    if recorded:
        validate_recorded_provenance(metric, baseline, candidate)
    left_values: list[float] = []
    right_values: list[float] = []
    missing = []
    for left, right in pairs:
        if missing_pair(left, right, metric):
            missing.append(left["id"])
            continue
        left_values.append(_record_score(left, metric))
        right_values.append(_record_score(right, metric))
    result: dict[str, Any] = {
        "name": metric["name"],
        "slice": slice_name,
        "kind": metric["kind"],
        "unit": metric["unit"],
        "direction": metric["direction"],
        "aggregation": "mean",
        "scoring_assurance": "recorded" if recorded else "recomputed",
        "count": len(pairs),
        "missing_ids": missing,
        "baseline_mean": None,
        "subject_mean": None,
        "delta": None,
        "interval": None,
        "decision": "insufficient_evidence",
        "reasons": [],
    }
    if likelihood:
        result.update(ratio=None, interval_unit="ratio")
    if missing or len(pairs) < metric["minimum_count"]:
        result["reasons"] = [
            "missing reference-continuation likelihood facts or errored results; supply typed likelihood for every pair"
            if missing and likelihood
            else "missing results"
            if missing
            else "minimum record count not met"
        ]
        return result
    try:
        b = math.fsum(left_values) / len(left_values)
        c = math.fsum(right_values) / len(right_values)
    except OverflowError as exc:
        raise EvaluationRecordsError(
            "metric arithmetic exceeded finite numeric range"
        ) from exc
    if likelihood:
        ratio, interval = likelihood_statistics(
            left_values, right_values, bootstrap_seed()
        )
        result["ratio"] = ratio
    else:
        interval = _interval(
            left_values,
            right_values,
            bootstrap_seed,
            metric["kind"] in _BINARY_METRICS,
        )
    if not all(
        math.isfinite(v) for v in (b, c, c - b, interval["lower"], interval["upper"])
    ):
        raise EvaluationRecordsError("metric arithmetic exceeded finite numeric range")
    result.update(baseline_mean=b, subject_mean=c, delta=c - b, interval=interval)
    result["decision"], result["reasons"] = _metric_decision(metric, c, interval)
    return result


@dataclass(frozen=True)
class ComparisonPlan:
    """Pairings and work limits for these inputs within one operation."""

    baseline: dict[str, Any]
    subject: dict[str, Any]
    policy: dict[str, Any]
    scopes: list[tuple[str, list[_Pair]]]
    required_bootstrap_draws: int
    missing_id_bytes: int


def _same_paired_value(left: object, right: object) -> bool:
    """Compare validated JSON values without conflating numbers and booleans."""
    # JSON escaping preserves validated text, and canonical object keys are sorted.
    if type(left) is str and type(right) is str:
        return left == right
    if (
        type(left) is dict
        and type(right) is dict
        and all(
            type(key) is str and type(value) is str
            for fields in (left, right)
            for key, value in fields.items()
        )
    ):
        return left == right
    return canonical_json_bytes(left) == canonical_json_bytes(right)


def plan_comparison(
    baseline: dict[str, Any],
    subject: dict[str, Any],
    policy: dict[str, Any],
    *,
    max_bootstrap_draws: int | None,
) -> ComparisonPlan:
    """Pair validated records and charge every slice without invoking a scorer."""
    baseline_rows = {r["id"]: r for r in baseline["records"]}
    candidate_rows = {r["id"]: r for r in subject["records"]}
    if baseline_rows.keys() != candidate_rows.keys():
        raise EvaluationRecordsError(
            "baseline/subject record IDs differ; export the complete paired schedule"
        )
    from invarlock.evaluator_capture import verify_input_pair

    pairs = []
    for record_id in sorted(baseline_rows):
        left, right = baseline_rows[record_id], candidate_rows[record_id]
        verify_input_pair(left, right)
        for key in ("input", "expected", "metadata"):
            if not _same_paired_value(left[key], right[key]):
                raise EvaluationRecordsError(
                    f"record {record_id}: {key} changed between runs"
                )
        pairs.append((left, right))
    scopes = [("overall", pairs)]
    for subset in policy["slices"]:
        selected = [
            pair
            for pair in pairs
            if all(pair[0]["metadata"].get(k) == v for k, v in subset["where"].items())
        ]
        scopes.append((subset["name"], selected))
    # Charge the complete planned policy before evaluating even its first metric.
    # This conservative bound includes overlapping scopes and does not depend on
    # favorable scores, constant differences, or missing observations.
    draws = check_bootstrap_budget(
        policy, sum(len(selected) for _, selected in scopes), max_bootstrap_draws
    )
    missing_bytes = check_missing_id_capacity(
        scopes, policy["metrics"], byte_limit=contracts.MAX_INPUT_BYTES
    )
    return ComparisonPlan(
        baseline=baseline,
        subject=subject,
        policy=policy,
        scopes=scopes,
        required_bootstrap_draws=draws,
        missing_id_bytes=missing_bytes,
    )


def compare_runs(
    baseline: dict[str, Any],
    subject: dict[str, Any],
    policy: dict[str, Any],
    *,
    max_bootstrap_draws: int | None = DEFAULT_MAX_BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    """Check an approved policy against captured paired records without inference."""
    if max_bootstrap_draws is not None and (
        type(max_bootstrap_draws) is not int or max_bootstrap_draws < 0
    ):
        raise EvaluationRecordsError(
            "max_bootstrap_draws must be a non-negative integer"
        )
    _check_run(baseline)
    _check_run(subject)
    validate_policy(policy, portable=False)
    if "expected_case_set_digest" in policy:
        for run in (baseline, subject):
            _check_case_membership(run, policy["expected_case_set_digest"])
    plan = plan_comparison(
        baseline, subject, policy, max_bootstrap_draws=max_bootstrap_draws
    )
    return _score_plan(plan)


def _score_plan(plan: ComparisonPlan) -> dict[str, Any]:
    """Compute each metric and its bindings from the current validated inputs."""
    baseline, subject, policy = plan.baseline, plan.subject, plan.policy
    results = []
    for slice_name, selected in plan.scopes:
        # All metrics in this scope use the same ordered cases. Only hash
        # that schedule if an interval needs it, once per scope.
        bootstrap_seed = cache(partial(_bootstrap_seed, selected))
        for metric in policy["metrics"]:
            results.append(
                _metric_result(
                    baseline, subject, metric, slice_name, selected, bootstrap_seed
                )
            )
    decisions = {r["decision"] for r in results}
    decision = (
        "regression"
        if "regression" in decisions
        else "insufficient_evidence"
        if "insufficient_evidence" in decisions
        else "pass"
    )
    result: dict[str, Any] = {
        "format": "invarlock/multi-metric-comparison-v1",
        "decision": decision,
        "bindings": {
            "baseline": digest(baseline),
            "subject": digest(subject),
            "policy": digest(policy),
        },
        "metrics": results,
        "limitations": [
            "Recorded scores retain source judgments; only their aggregation is recomputed.",
            "Intervals describe the paired schedule under the stated method; representativeness requires an external sampling design.",
            "Metric and slice intervals are marginal, not a simultaneous family-wide confidence guarantee.",
            "A policy pass does not establish truthful model execution, general quality, safety or compliance.",
        ],
    }
    if any("service_identity" in run for run in (baseline, subject)):
        result["limitations"].append(
            "Hosted identity digests authenticate declared service descriptors and observation windows; they do not identify underlying weights or establish hidden configuration or later service behavior."
        )
    if any(metric["kind"] == LIKELIHOOD_METRIC for metric in policy["metrics"]):
        result["limitations"].append(
            "Normalized NLL replays captured reference-continuation likelihood facts; their model execution, tokenizer and configuration claims are source assertions, not independently established runtime facts."
        )
    validate(result, "comparison")
    return result
