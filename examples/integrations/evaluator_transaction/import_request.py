"""Build exact-match import requests from comparisons validated by each bridge."""

from __future__ import annotations

from typing import Any


def imported(role: str) -> dict[str, str]:
    root = f"imports/{role}"
    return {
        "identity": f"{root}/model-artifact.identity.json",
        "receipt": f"{root}/runtime-provider.receipt.json",
        "observation": f"{root}/runtime-scoring.observation.json",
        "run_report": f"{root}/report.json",
        "runtime_manifest": f"{root}/runtime.manifest.json",
        "runtime_config": f"{root}/run.yaml",
    }


def _request_side(side: dict[str, Any]) -> dict[str, Any]:
    # The prepared checkpoint path belongs to the worker's filesystem.
    return {
        "artifact": {key: side["artifact"][key] for key in ("model_id", "locator")},
        "runtime": side["runtime"],
    }


def build_import_request(
    comparison: dict[str, Any], *, observation: dict[str, str]
) -> dict[str, Any]:
    return {
        "format_version": "invarlock/evaluation-request-v1",
        "comparison": {
            "baseline": _request_side(comparison["baseline"]),
            "subject": _request_side(comparison["subject"]),
            "dataset": "inputs/schedule.json",
            "policy": "inputs/acceptance.json",
            "task": "text_causal",
            "metric": "exact_match",
        },
        "execution": {
            "mode": "import",
            "records": "imports/paired-records.json",
            "schedule": "inputs/schedule.json",
            "baseline": imported("baseline"),
            "subject": imported("subject"),
        },
        "observations": [observation],
        "output": {"evidence": "evidence"},
    }
