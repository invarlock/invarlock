"""Paired metric replay, derived perplexity and numerical boundaries."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import invarlock.evidence_pack_contract as evidence_pack_contract
from invarlock.evidence_pack import (
    EvidencePackError,
    InputIdentity,
    build_comparison_report,
    derive_paired_records,
    publish_comparison_evidence,
    verify_comparison_evidence,
)
from invarlock.evidence_pack_contract import (
    canonical_json_bytes,
    policy_sample_requirements,
    sha256_digest,
)
from invarlock.evidence_reporting import render_evidence
from tests.evidence_packs._support_publication import (
    _digest,
    _request,
    _schedule,
    _side_evidence,
    _signing_key,
)


def _nll_policy_bytes(ratio_limit: float) -> bytes:
    return (
        json.dumps(
            {
                "resolved_policy": {
                    "metrics": {
                        "normalized_nll_per_utf8_byte": {"ratio_max": ratio_limit}
                    }
                }
            },
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def test_normalized_nll_is_replayed_from_typed_observations(tmp_path: Path) -> None:
    schedule = _schedule()
    baseline_runtime = _digest("a")
    subject_runtime = _digest("b")
    policy = tmp_path / "nll-policy.json"
    policy.write_bytes(_nll_policy_bytes(1.3))
    policy_digest = sha256_digest(policy.read_bytes())
    baseline_side = _side_evidence(
        tmp_path / "nll-baseline",
        schedule=schedule,
        image_digest=baseline_runtime,
        artifact_marker="c",
        logprob_sums=(-2.0, -2.0),
        utf8_byte_counts=(1, 1),
        role="baseline",
        policy_digest=policy_digest,
    )
    subject_side = _side_evidence(
        tmp_path / "nll-subject",
        schedule=schedule,
        image_digest=subject_runtime,
        artifact_marker="d",
        logprob_sums=(-2.5, -2.0),
        utf8_byte_counts=(1, 1),
        role="subject",
        policy_digest=policy_digest,
    )
    key, fingerprint = _signing_key(tmp_path)
    request = _request("normalized_nll_per_utf8_byte")
    destination = tmp_path / "nll-evidence"

    publish_comparison_evidence(
        destination,
        comparison_id="nll-comparison",
        baseline=InputIdentity(
            sha256_digest(baseline_side.artifact_identity),
            locator="artifact://model-c.gguf",
        ),
        subject=InputIdentity(
            sha256_digest(subject_side.artifact_identity),
            locator="artifact://model-d.gguf",
        ),
        dataset=InputIdentity(
            "sha256:" + schedule.schedule_sha256,
            locator="schedule/runtime-behavioral-schedule.json",
        ),
        baseline_runtime=InputIdentity(
            baseline_runtime, locator=f"runtime:{baseline_runtime}"
        ),
        subject_runtime=InputIdentity(
            subject_runtime, locator=f"runtime:{subject_runtime}"
        ),
        policy=InputIdentity(
            sha256_digest(policy.read_bytes()), locator="inputs/policy.json"
        ),
        normalized_request=request,
        schedule=schedule,
        policy_bytes=policy.read_bytes(),
        baseline_evidence=baseline_side,
        subject_evidence=subject_side,
        signing_key_path=key,
    )

    result = verify_comparison_evidence(
        destination,
        policy_path=policy,
        expected_artifact_digests={
            "baseline": sha256_digest(baseline_side.artifact_identity),
            "subject": sha256_digest(subject_side.artifact_identity),
        },
        expected_schedule_digest="sha256:" + schedule.schedule_sha256,
        expected_runtime_digests={
            "baseline": baseline_runtime,
            "subject": subject_runtime,
        },
        expected_signer_fingerprint=fingerprint,
        expected_request_digest=sha256_digest(canonical_json_bytes(request)),
    )
    paired = json.loads(
        (destination / "records/paired-records.json").read_text(encoding="utf-8")
    )

    assert result.payload["ok"] is True
    assert [record["baseline"]["score"] for record in paired["records"]] == [
        2.0,
        2.0,
    ]
    assert [record["subject"]["score"] for record in paired["records"]] == [
        2.5,
        2.0,
    ]

    rendered = render_evidence(destination)
    metric = rendered.insights["metrics"][0]
    assert metric["decision"] == "pass"
    assert metric["counts"] == {"Regressed": 1, "Unchanged": 1}
    assert {row["id"]: row["delta"] for row in metric["cases"]} == {
        "example-001": 0.5,
        "example-002": 0.0,
    }
    assert "Paired median +0.25 nats/byte" in rendered.text
    assert "Planning estimate" not in rendered.text


def _likelihood_pairs(
    tmp_path: Path, *, subject_tokens: tuple[int, int], subject_tokenizer: str
) -> dict[str, Any]:
    schedule = _schedule()
    baseline = _side_evidence(
        tmp_path / "baseline",
        schedule=schedule,
        image_digest=_digest("a"),
        artifact_marker="c",
        logprob_sums=(-2.0, -6.0),
        token_counts=(2, 3),
        capability_metrics=("normalized_nll_per_utf8_byte",),
    )
    subject = _side_evidence(
        tmp_path / "subject",
        schedule=schedule,
        image_digest=_digest("b"),
        artifact_marker="d",
        logprob_sums=(-2.2, -6.6),
        token_counts=subject_tokens,
        tokenizer_marker=subject_tokenizer,
        capability_metrics=("normalized_nll_per_utf8_byte",),
    )

    return derive_paired_records(
        schedule=schedule,
        metric="normalized_nll_per_utf8_byte",
        baseline=baseline,
        subject=subject,
        baseline_identity_digest=sha256_digest(baseline.artifact_identity),
        subject_identity_digest=sha256_digest(subject.artifact_identity),
        baseline_runtime_digest=_digest("a"),
        subject_runtime_digest=_digest("b"),
    )


def test_normalized_nll_reports_derived_perplexity_when_token_facts_are_comparable(
    tmp_path: Path,
) -> None:
    policy = {
        "resolved_policy": {
            "metrics": {"normalized_nll_per_utf8_byte": {"ratio_max": 1.25}}
        }
    }
    paired = _likelihood_pairs(tmp_path, subject_tokens=(2, 3), subject_tokenizer="3")
    report = build_comparison_report(
        comparison_id="likelihood-comparison",
        paired_records=paired,
        policy=policy,
        policy_digest=_digest("f"),
    )

    derived = paired["derived_measurements"]["perplexity_ratio"]
    assert derived["status"] == "available"
    assert derived["tokenizer_metadata_sha256"] == "3" * 64
    assert derived["target_token_count"] == 5
    assert derived["baseline_perplexity"] == pytest.approx(math.exp(1.6))
    assert derived["subject_perplexity"] == pytest.approx(math.exp(1.76))
    assert derived["ratio"] == pytest.approx(math.exp(0.16))
    assert report["baseline"]["mean_score"] == pytest.approx(4.0)
    assert report["subject"]["mean_score"] == pytest.approx(4.4)
    assert report["comparison"] == {
        "kind": "normalized_nll_ratio",
        "value": pytest.approx(1.1),
        "maximum": 1.25,
    }
    assert report["derived_measurements"] == paired["derived_measurements"]
    assert report["verdict"] == "pass"


@pytest.mark.parametrize("mismatch", ["tokenizer", "token_count"])
def test_normalized_nll_marks_derived_perplexity_unavailable_when_incomparable(
    tmp_path: Path, mismatch: str
) -> None:
    reason = (
        "tokenizer_contracts_differ"
        if mismatch == "tokenizer"
        else "target_token_counts_differ"
    )
    paired = _likelihood_pairs(
        tmp_path,
        subject_tokens=(2, 4) if mismatch == "token_count" else (2, 3),
        subject_tokenizer="4" if mismatch == "tokenizer" else "3",
    )

    assert paired["derived_measurements"]["perplexity_ratio"] == {
        "status": "unavailable",
        "basis": "authenticated_target_likelihood",
        "method": "target_token_weighted_perplexity_ratio_v1",
        "reason": reason,
    }


@pytest.mark.parametrize(
    ("tokens", "logprob", "reason"),
    [
        (None, -1.0, "target_token_counts_unavailable"),
        (1, -1000.0, "derived_value_non_finite"),
        (1, -1.7e308, "derived_value_non_finite"),
    ],
)
def test_derived_perplexity_fails_closed_for_missing_and_nonfinite_facts(
    tokens: int | None, logprob: float, reason: str
) -> None:
    record = SimpleNamespace(token_count=tokens, logprob_sum=logprob)
    result = evidence_pack_contract._derived_perplexity_measurement(
        baseline_records=(record, record),
        subject_records=(record, record),
        baseline_tokenizer_sha256="a" * 64,
        subject_tokenizer_sha256="a" * 64,
    )
    assert result["status"] == "unavailable"
    assert result["reason"] == reason


def test_score_overflow_is_reported_as_an_evidence_error() -> None:
    with pytest.raises(EvidencePackError, match="finite number"):
        evidence_pack_contract._finite_number(10**400, label="score")


@pytest.mark.parametrize(
    ("metric", "baseline", "subject"),
    [
        ("normalized_nll_per_utf8_byte", [1.7e308, 1.7e308], [1.0, 1.0]),
        ("normalized_nll_per_utf8_byte", [1e-320], [1.0]),
        ("exact_match", [1.7e308, 1.7e308], [0.0, 0.0]),
        ("exact_match", [1.7e308], [0.0]),
    ],
)
def test_comparison_must_fit_finite_range(
    metric: str, baseline: list[float], subject: list[float]
) -> None:
    with pytest.raises(EvidencePackError, match="finite numeric range"):
        evidence_pack_contract._comparison_value(metric, baseline, subject)


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        ("normalized_nll_per_utf8_byte", (0.535866724738676, 2.2105263157894735)),
        ("custom", (-28.83214285714285, 30.71428571428571)),
    ],
)
def test_fixed_schedule_keeps_paired_draws_and_percentiles(
    metric: str, expected: tuple[float, float]
) -> None:
    # Pin both endpoints independently of the shared native and captured code.
    assert (
        evidence_pack_contract._paired_resampling_interval(
            metric=metric,
            baseline_scores=[0.01, 0.75, 0.65, 0.98, 0.32, 0.4, 0.11],
            subject_scores=[0.1, 0.66, 0.1, 0.5, 0.5, 0.5, 0.86],
            schedule_sha256="a7" * 32,
        )
        == expected
    )


def test_comparison_math_and_derived_contract_reject_invalid_boundaries() -> None:
    assert evidence_pack_contract._ordered_percentile([0.5], 0.95) == 0.5
    with pytest.raises(EvidencePackError, match="schedule_sha256 is invalid"):
        evidence_pack_contract._paired_resampling_interval(
            metric="exact_match",
            baseline_scores=(1.0, 0.0),
            subject_scores=(1.0, 0.0),
            schedule_sha256="invalid",
        )
    with pytest.raises(EvidencePackError, match="must be an object"):
        evidence_pack_contract.validated_derived_measurements({"perplexity_ratio": []})


def test_normalized_nll_rejects_receipt_without_metric_capability(
    tmp_path: Path,
) -> None:
    schedule = _schedule()
    side = _side_evidence(
        tmp_path / "exact-only-side",
        schedule=schedule,
        image_digest=_digest("a"),
        artifact_marker="c",
        logprob_sums=(-2.0, -2.0),
        capability_metrics=("exact_match",),
    )

    with pytest.raises(EvidencePackError, match="does not declare metric"):
        derive_paired_records(
            schedule=schedule,
            metric="normalized_nll_per_utf8_byte",
            baseline=side,
            subject=side,
            baseline_identity_digest=sha256_digest(side.artifact_identity),
            subject_identity_digest=sha256_digest(side.artifact_identity),
            baseline_runtime_digest=_digest("a"),
            subject_runtime_digest=_digest("a"),
        )


def test_likelihood_sampling_limits_use_ratios_and_exclude_side_accuracy() -> None:
    metric = "normalized_nll_per_utf8_byte"
    policy = json.loads(_nll_policy_bytes(1.25))
    assert policy_sample_requirements(policy, metric=metric) == {}
    selected = policy["resolved_policy"]["metrics"][metric]
    limits = {"minimum_record_count": 3, "maximum_interval_width_ratio": 0.5}
    selected.update(limits)
    assert policy_sample_requirements(policy, metric=metric) == limits

    selected["minimum_side_accuracy"] = 0.9
    with pytest.raises(EvidencePackError, match="only supported for exact_match"):
        policy_sample_requirements(policy, metric=metric)
