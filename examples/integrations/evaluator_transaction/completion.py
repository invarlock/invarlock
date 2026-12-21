"""Caller-owned inputs and execution steps for exact-match transactions."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict

from cryptography.hazmat.primitives.asymmetric import ed25519

from invarlock.core.runtime_provider import (
    ModelArtifactIdentity,
    RuntimeBackendIdentity,
    RuntimeBehavioralSchedule,
    RuntimeDeviceFacts,
    RuntimeExecutionSettings,
    RuntimeProviderPluginIdentity,
    canonical_runtime_behavioral_schedule_json,
    load_runtime_behavioral_schedule,
)
from invarlock.core.schedule_preparation import (
    LocalDatasetRequest,
    prepare_local_evaluation_schedule_bytes,
)
from invarlock.evidence_pack_support import EvidencePackStatus
from invarlock.runtime_import_authoring import (
    RuntimeImportSideEvidence,
    load_external_scoring_records_jsonl,
    write_runtime_import_side,
)
from invarlock.runtime_providers.hf_transformers import HFTransformersProvider


class BoundRun(TypedDict):
    manifest: dict[str, Any]
    sample_bindings: list[dict[str, object]]


def validate_completion_paths(
    root: Path,
    *,
    error_type: type[ValueError],
    build_attestation: Path,
    trust_root: Path,
    key_paths: tuple[tuple[Path, str], ...],
) -> None:
    if build_attestation.is_symlink():
        raise error_type("build attestation must not be a symlink")
    if build_attestation.is_relative_to(root):
        raise error_type("build attestation must remain outside the transaction")
    if trust_root.exists() or trust_root.is_symlink():
        raise error_type("trust root must be new and outside the transaction")
    if trust_root.is_relative_to(root):
        raise error_type("trust root must remain outside the transaction")
    for key_path, label in key_paths:
        if key_path.is_relative_to(root):
            raise error_type(f"{label} must remain outside the transaction")


class _LabeledReader[T](Protocol):
    def __call__(self, path: Path, *, label: str) -> T:
        """Read a checked path and identify its role in any error."""


def load_signers(
    root: Path,
    *,
    build_attestation: Path,
    trust_root: Path,
    evidence: Path,
    verifier: Path,
    builder: Path,
    validate_paths: Callable[..., None],
    private_key: _LabeledReader[ed25519.Ed25519PrivateKey],
    public_key: _LabeledReader[ed25519.Ed25519PublicKey],
) -> tuple[
    ed25519.Ed25519PrivateKey, ed25519.Ed25519PrivateKey, ed25519.Ed25519PublicKey
]:
    """Check all external paths before using the bridge's own key readers."""
    validate_paths(
        root,
        build_attestation=build_attestation,
        trust_root=trust_root,
        key_paths=(
            (evidence, "evidence signing key"),
            (verifier, "verifier signing key"),
            (builder, "builder public key"),
        ),
    )
    return (
        private_key(evidence, label="evidence signing key"),
        private_key(verifier, label="verifier signing key"),
        public_key(builder, label="builder public key"),
    )


def prepare_schedule(
    dataset_path: Path,
    raw_dataset: bytes,
    dataset: dict[str, Any],
    *,
    sha256: str,
) -> RuntimeBehavioralSchedule:
    return prepare_local_evaluation_schedule_bytes(
        LocalDatasetRequest(
            path=dataset_path,
            sha256=sha256,
            format="jsonl",
            name=dataset["name"],
            split=dataset["split"],
            input_field=dataset["input_field"],
            expected_output_field=dataset["expected_output_field"],
            id_field=dataset["id_field"],
        ),
        raw_dataset,
    )


def initialize_workspace(
    root: Path, schedule: RuntimeBehavioralSchedule
) -> RuntimeBehavioralSchedule:
    """Stage the schedule and use the same on-disk representation as the recipient."""
    root.mkdir(parents=True)
    for directory in ("inputs", "imports", "upstream", "verifier"):
        (root / directory).mkdir()
    schedule_path = root / "inputs/schedule.json"
    schedule_path.write_bytes(canonical_runtime_behavioral_schedule_json(schedule))
    return load_runtime_behavioral_schedule(schedule_path)


def execution_matches(
    settings: Mapping[str, object], execution: Mapping[str, object]
) -> bool:
    return (
        settings.get("seed") == execution["seed"]
        and settings.get("batch_size") == execution["batch_size"]
        and settings.get("max_output_tokens") == execution["max_generation_tokens"]
    )


def write_import_side(
    root: Path,
    *,
    role: Literal["baseline", "subject"],
    schedule: RuntimeBehavioralSchedule,
    policy_digest: str,
    artifact_identity: ModelArtifactIdentity,
    provider: HFTransformersProvider,
    invarlock_version: str,
    backend: str,
    version: str,
    provenance_digest: str,
    manifest: dict[str, Any],
    settings: dict[str, Any],
    image: str,
) -> RuntimeImportSideEvidence:
    """Bind the role's scoring records to its authenticated checkpoint and runtime."""
    records = load_external_scoring_records_jsonl(
        root / f"imports/{role}-records.jsonl", schedule=schedule
    )
    execution = manifest["execution_config"]
    return write_runtime_import_side(
        root / f"imports/{role}",
        role=role,
        schedule=schedule,
        policy_digest=policy_digest,
        artifact_identity=artifact_identity,
        records=records,
        plugin=RuntimeProviderPluginIdentity(
            "hf_transformers", "invarlock", invarlock_version
        ),
        backend=RuntimeBackendIdentity(
            backend, version, provenance_digest, None, manifest["task_config_sha256"]
        ),
        capabilities=provider.capabilities(),
        execution_settings=RuntimeExecutionSettings(
            settings["seed"],
            settings["context_length"],
            settings["batch_size"],
            settings["max_output_tokens"],
            settings["timeout_seconds"],
            False,
        ),
        device=RuntimeDeviceFacts(
            str(execution["device"]), f"container-{execution['device']}"
        ),
        runtime_image_ref=image,
        runtime_image_digest=image,
        generated_at_utc=datetime.now(tz=UTC).isoformat(),
    )


def trust_anchors(
    *,
    baseline: str,
    subject: str,
    schedule: RuntimeBehavioralSchedule,
    image: str,
    evidence_fingerprint: str,
) -> dict[str, str]:
    return {
        "baseline_artifact_digest": baseline,
        "subject_artifact_digest": subject,
        "schedule_digest": f"sha256:{schedule.schedule_sha256}",
        "baseline_runtime_digest": image,
        "subject_runtime_digest": image,
        "evidence_signer_fingerprint": evidence_fingerprint,
    }


class _Runner(Protocol):
    def __call__(self, command: list[str], *, allow_policy_failure: bool) -> object:
        """Raise on command failure unless verification returned an allowed rejection."""


def run_commands(
    root: Path,
    *,
    request_path: Path,
    evidence_signing_key: Path,
    trust_path: Path,
    allow_policy_fail: bool,
    run_cli: _Runner,
) -> tuple[Path, Path, Path]:
    """Only verification can return an explicitly permitted policy rejection."""
    evidence, receipt, report = (
        root / "evidence",
        root / "verifier/verification.receipt.json",
        root / "comparison-report.html",
    )
    commands = [
        [
            "evaluate",
            str(request_path),
            "--signing-key",
            str(evidence_signing_key),
            "--json",
        ],
        [
            "verify",
            str(evidence),
            "--trust-profile",
            str(trust_path),
            "--receipt",
            str(receipt),
            "--json",
        ],
        ["report", str(evidence), "--html", str(report)],
    ]
    for arguments in commands:
        run_cli(
            [sys.executable, "-m", "invarlock", *arguments],
            allow_policy_failure=(allow_policy_fail and arguments[0] == "verify"),
        )
    return evidence, receipt, report


def _has_score(section: object, key: str) -> bool:
    value = section.get(key) if isinstance(section, dict) else None
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_completed_outputs(
    evidence: Path,
    receipt: Path,
    report: Path,
    *,
    require_policy_pass: bool,
    require_scores: bool,
    read_file: _LabeledReader[bytes],
    error_type: type[ValueError],
) -> None:
    """Match the receipt to the report before enforcing the requested policy outcome."""
    try:
        evaluation = json.loads(
            read_file(
                evidence / "reports/evaluation.report.json",
                label="evaluation report",
            )
        )
        signed = json.loads(read_file(receipt, label="verification receipt"))
    except (error_type, OSError, json.JSONDecodeError) as exc:
        raise error_type(
            "the completed transaction is missing verified outputs"
        ) from exc
    if require_scores and (
        not isinstance(evaluation, dict) or not isinstance(signed, dict)
    ):
        raise error_type("the completed transaction returned invalid outputs")
    statement = signed.get("statement") if isinstance(signed, dict) else None
    verdict = statement.get("verdict") if isinstance(statement, dict) else None
    policy_verdict = (
        verdict.get("policy_verdict") if isinstance(verdict, dict) else None
    )
    evaluation_verdict = (
        evaluation.get("verdict") if isinstance(evaluation, dict) else None
    )
    expected_status = (
        int(EvidencePackStatus.OK)
        if policy_verdict == "pass"
        else int(EvidencePackStatus.REPORTS)
    )
    if (
        not isinstance(evaluation, dict)
        or evaluation_verdict not in {"pass", "fail"}
        or evaluation.get("metric") != "exact_match"
        or (
            require_scores
            and not (
                _has_score(evaluation.get("comparison"), "value")
                and _has_score(evaluation.get("baseline"), "mean_score")
                and _has_score(evaluation.get("subject"), "mean_score")
            )
        )
        or not isinstance(verdict, dict)
        or verdict.get("integrity_ok") is not True
        or policy_verdict != evaluation_verdict
        or verdict.get("ok") is not (policy_verdict == "pass")
        or type(verdict.get("verification_status")) is not int
        or verdict.get("verification_status") != expected_status
        or not report.is_file()
        or report.is_symlink()
    ):
        raise error_type("the completed transaction did not verify a coherent result")
    if require_policy_pass and policy_verdict != "pass":
        raise error_type("the completed transaction did not verify a passing result")
