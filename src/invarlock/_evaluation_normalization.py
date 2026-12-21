"""Portable request normalization and comparison identity for paired evaluations."""

from __future__ import annotations

import hashlib
import re

from invarlock._evaluation_results import EvaluationTransactionError
from invarlock.core.evaluation_request import ComparisonSideRequest, EvaluationRequest
from invarlock.core.runtime_provider import RuntimeBehavioralSchedule
from invarlock.core.schedule_preparation import (
    LocalDatasetRequest,
    local_dataset_preparation_payload,
)
from invarlock.core.scorer_extension import scorer_binding_payload
from invarlock.evidence_pack_contract import (
    EVIDENCE_PATHS,
    EvidenceObservation,
    canonical_json_bytes,
    sha256_digest,
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _stable_locator(value: str | None, *, label: str) -> str:
    locator = value.strip() if isinstance(value, str) else ""
    if (
        not locator
        or locator.startswith(("/", "~", "\\"))
        or _WINDOWS_DRIVE_RE.match(locator) is not None
        or locator.lower().startswith("file://")
    ):
        raise EvaluationTransactionError(f"{label} must be a stable non-file locator")
    return locator


def _normalized_side(side: ComparisonSideRequest) -> dict[str, object]:
    return {
        "artifact": {
            "model_id": side.artifact.model_id,
            "locator": _stable_locator(
                side.artifact.locator,
                label=f"{side.artifact.model_id} artifact locator",
            ),
        },
        "runtime": {
            "provider": side.runtime.provider,
            "settings": dict(side.runtime.settings),
        },
    }


def _normalized_request(
    request: EvaluationRequest,
    schedule: RuntimeBehavioralSchedule,
    observations: tuple[EvidenceObservation, ...],
) -> dict[str, object]:
    """Replace local paths with evidence paths and bind optional observation bytes."""

    def imported(side: str) -> dict[str, str]:
        return {
            "identity": EVIDENCE_PATHS[f"{side}_provider_identity"],
            "receipt": EVIDENCE_PATHS[f"{side}_provider_receipt"],
            "observation": EVIDENCE_PATHS[f"{side}_scoring_observation"],
            "run_report": EVIDENCE_PATHS[f"{side}_run_report"],
            "runtime_manifest": EVIDENCE_PATHS[f"{side}_runtime_manifest"],
            "runtime_config": EVIDENCE_PATHS[f"{side}_runtime_config"],
        }

    execution: dict[str, object]
    dataset: object
    if request.execution.mode == "run":
        execution = {"mode": "run"}
        source = request.comparison.dataset
        assert isinstance(source, LocalDatasetRequest)
        dataset = local_dataset_preparation_payload(source, schedule)
    else:
        execution = {
            "mode": "import",
            "records": "records/paired-records.json",
            "schedule": EVIDENCE_PATHS["schedule"],
            "baseline": imported("baseline"),
            "subject": imported("subject"),
        }
        dataset = EVIDENCE_PATHS["schedule"]
    comparison: dict[str, object] = {
        "baseline": _normalized_side(request.comparison.baseline),
        "subject": _normalized_side(request.comparison.subject),
        "dataset": dataset,
        "policy": "inputs/policy.json",
        "task": request.comparison.task,
    }
    normalized: dict[str, object] = {
        "format_version": request.format_version,
        "comparison": comparison,
        "execution": execution,
        "output": {"evidence": "evidence"},
    }
    if request.comparison.scorer_extension is None:
        comparison["metric"] = request.comparison.metric
    else:
        comparison["scorer_extension"] = scorer_binding_payload(
            request.comparison.scorer_extension
        )
    if observations:
        normalized["observations"] = [
            {
                "id": observation.observation_id,
                "kind": observation.kind,
                "scope": observation.scope,
                "payload_digest": sha256_digest(observation.payload),
            }
            for observation in observations
        ]
    if request.comparison.judge is not None:
        comparison["judge"] = {
            "workspace": "judge-workspace",
            "signer_identity": request.comparison.judge.signer_identity,
            **(
                {"model": _normalized_side(request.comparison.judge.model)}
                if request.comparison.judge.model is not None
                else {}
            ),
        }
    return normalized


def _comparison_id(
    normalized_request: dict[str, object],
    *,
    baseline_identity: bytes,
    subject_identity: bytes,
    schedule_payload: bytes,
    policy_payload: bytes,
    baseline_runtime_digest: str,
    subject_runtime_digest: str,
    paired_records: dict[str, object],
) -> str:
    """Hash the ordered, length-prefixed inputs to the published comparison."""
    digest = hashlib.sha256()
    for payload in (
        canonical_json_bytes(normalized_request),
        baseline_identity,
        subject_identity,
        schedule_payload,
        policy_payload,
        baseline_runtime_digest.encode("ascii"),
        subject_runtime_digest.encode("ascii"),
        canonical_json_bytes(paired_records),
    ):
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return f"comparison-{digest.hexdigest()[:32]}"
