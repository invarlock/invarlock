"""Paired observations and evidence manifests."""

from __future__ import annotations

from invarlock.evidence_pack_contract import PAIRED_RECORDS_FORMAT


def _pairs(
    *, metric: str = "exact_match", baseline: float = 1.0, subject: float = 0.0
) -> dict[str, object]:
    second_baseline = baseline if metric == "normalized_nll_per_utf8_byte" else 1.0
    second_subject = subject if metric == "normalized_nll_per_utf8_byte" else 1.0
    payload: dict[str, object] = {
        "format": PAIRED_RECORDS_FORMAT,
        "metric": metric,
        "schedule_sha256": "0" * 64,
        "records": [
            {
                "record_id": "one",
                "baseline": {"score": baseline},
                "subject": {"score": subject},
            },
            {
                "record_id": "two",
                "baseline": {"score": second_baseline},
                "subject": {"score": second_subject},
            },
        ],
    }
    if metric == "normalized_nll_per_utf8_byte":
        payload["derived_measurements"] = {
            "perplexity_ratio": {
                "status": "unavailable",
                "basis": "authenticated_target_likelihood",
                "method": "target_token_weighted_perplexity_ratio_v1",
                "reason": "target_token_counts_unavailable",
            }
        }
    return payload


def _digest(marker: str) -> str:
    return "sha256:" + marker * 64


def _manifest() -> dict[str, object]:
    input_names = (
        "baseline",
        "subject",
        "dataset",
        "baseline_runtime",
        "subject_runtime",
        "policy",
    )
    evidence_paths = {
        "request": "request.json",
        "schedule": "schedule/runtime-behavioral-schedule.json",
        "evaluation_report": "reports/evaluation.report.json",
        "baseline_run_report": "runs/baseline/report.json",
        "subject_run_report": "runs/subject/report.json",
        "baseline_runtime_manifest": "providers/baseline/runtime.manifest.json",
        "subject_runtime_manifest": "providers/subject/runtime.manifest.json",
        "baseline_runtime_config": "providers/baseline/run.yaml",
        "subject_runtime_config": "providers/subject/run.yaml",
        "baseline_provider_identity": (
            "providers/baseline/model-artifact.identity.json"
        ),
        "subject_provider_identity": ("providers/subject/model-artifact.identity.json"),
        "baseline_provider_receipt": (
            "providers/baseline/runtime-provider.receipt.json"
        ),
        "subject_provider_receipt": ("providers/subject/runtime-provider.receipt.json"),
        "baseline_scoring_observation": (
            "providers/baseline/runtime-scoring.observation.json"
        ),
        "subject_scoring_observation": (
            "providers/subject/runtime-scoring.observation.json"
        ),
    }
    return {
        "format": "invarlock/evidence-pack-v1",
        "comparison_id": "acceptance-001",
        "inputs": {
            name: {
                "path": f"inputs/{name}.json",
                "digest": _digest("a"),
                "material_digest": _digest("b"),
            }
            for name in input_names
        },
        "evidence": {
            role: {"path": path, "digest": _digest("c")}
            for role, path in evidence_paths.items()
        },
        "paired_records": {
            "path": "records/paired-records.json",
            "digest": _digest("d"),
            "count": 2,
        },
        "checksums_sha256": "checksums.sha256",
        "checksums_sha256_digest": "e" * 64,
        "signing_key_fingerprint": _digest("f"),
    }
