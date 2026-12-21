"""Atomic publication for the canonical InvarLock evidence-pack envelope."""

from __future__ import annotations

import base64
import hashlib
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from invarlock import evidence_pack_integrity as integrity
from invarlock.core.runtime_provider import (
    GGUFArtifactIdentity,
    HFSnapshotArtifactIdentity,
    RuntimeBehavioralSchedule,
    TensorRTLLMArtifactIdentity,
    artifact_identity_sha256,
)
from invarlock.core.scorer_extension import ScorerExtensionRegistry
from invarlock.evidence_pack_contract import (
    EVIDENCE_PACK_FORMAT,
    EVIDENCE_PATHS,
    INPUT_ROLES,
    MAX_EVIDENCE_BYTES,
    MAX_OBSERVATIONS,
    EvidenceObservation,
    EvidencePackError,
    InputIdentity,
    RuntimeSideEvidence,
    build_comparison_report,
    canonical_json_bytes,
    dataset_preparation_binding_errors,
    derive_paired_records,
    evaluation_request_errors,
    evidence_observation_bytes,
    identity_payload,
    normalize_digest,
    parse_json_object,
    request_metric,
    request_scorer_binding,
    runtime_side_config_errors,
    schedule_bytes,
    sha256_digest,
)
from invarlock.evidence_pack_json import StrictJsonError, read_regular_file_bytes
from invarlock.filesystem import (
    AtomicDirectoryExistsError,
    AtomicDirectoryPublicationError,
    publish_directory_no_replace,
)
from invarlock.filesystem.staged_directory import StagedDirectory, staged_directory
from invarlock.runtime_provider_evidence import (
    RuntimeProviderEvidenceError,
    decode_artifact_identity,
)
from invarlock.runtime_verify import verify_runtime_manifest_snapshot


@dataclass(frozen=True)
class EvidencePublication:
    """One atomically published pack and its pre-publication manifest identity."""

    evidence_path: Path
    pack_manifest_digest: str
    policy_verdict: str | None = field(default=None, compare=False)


def _write_new(path: Path, payload: bytes, *, mode: int = 0o444) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        path.chmod(mode)
    except OSError as exc:
        raise EvidencePackError(f"could not write {path.name}: {exc}") from exc


def _load_private_key(path: Path) -> ed25519.Ed25519PrivateKey:
    try:
        payload = read_regular_file_bytes(
            path,
            label="evidence-pack signing key",
            max_bytes=64 * 1024,
        )
        key = serialization.load_pem_private_key(payload, password=None)
    except (StrictJsonError, TypeError, ValueError) as exc:
        raise EvidencePackError(f"could not load signing key: {exc}") from exc
    if not isinstance(key, ed25519.Ed25519PrivateKey):
        raise EvidencePackError("evidence-pack signing key must be Ed25519")
    return key


def _signature_bytes(
    manifest_bytes: bytes, *, private_key: ed25519.Ed25519PrivateKey
) -> tuple[bytes, str]:
    public_key = private_key.public_key()
    fingerprint = integrity.public_key_fingerprint(public_key)
    payload = {
        "format": integrity.EVIDENCE_PACK_SIGNATURE_FORMAT,
        "algorithm": "ed25519",
        "signing_key_fingerprint": fingerprint,
        "public_key": {
            "encoding": "pem",
            "value": public_key.public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            ).decode("ascii"),
        },
        "signature": {
            "encoding": "base64",
            "value": base64.b64encode(private_key.sign(manifest_bytes)).decode("ascii"),
        },
    }
    return canonical_json_bytes(payload), fingerprint


def _checksum_bytes(files: Mapping[str, bytes]) -> bytes:
    return "".join(
        f"{hashlib.sha256(payload).hexdigest()}  {relative}\n"
        for relative, payload in sorted(files.items())
    ).encode("utf-8")


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_directory_no_clobber(
    staging: Path,
    destination: Path,
    *,
    expected_source_fd: int | None = None,
    expected_source_parent_fd: int | None = None,
) -> None:
    try:
        publish_directory_no_replace(
            staging,
            destination,
            expected_source_fd=expected_source_fd,
            expected_source_parent_fd=expected_source_parent_fd,
        )
    except AtomicDirectoryExistsError as exc:
        raise EvidencePackError(
            f"evidence destination already exists: {destination}"
        ) from exc
    except AtomicDirectoryPublicationError as exc:
        raise EvidencePackError(
            f"could not atomically publish evidence pack: {exc}"
        ) from exc
    _fsync_directory(destination.parent)


def _side_payloads(side: str, evidence: RuntimeSideEvidence) -> dict[str, bytes]:
    return {
        EVIDENCE_PATHS[f"{side}_run_report"]: evidence.run_report,
        EVIDENCE_PATHS[f"{side}_runtime_manifest"]: evidence.runtime_manifest,
        EVIDENCE_PATHS[f"{side}_runtime_config"]: evidence.runtime_config,
        EVIDENCE_PATHS[f"{side}_provider_identity"]: evidence.artifact_identity,
        EVIDENCE_PATHS[f"{side}_provider_receipt"]: evidence.provider_receipt,
        EVIDENCE_PATHS[f"{side}_scoring_observation"]: (evidence.scoring_observation),
    }


def _preflight_runtime_side(
    staging: Path,
    *,
    side: str,
    runtime_digest: str,
    provider_name: str,
    schedule_sha256: str,
    policy_digest: str,
    payload_files: Mapping[str, bytes] | None = None,
) -> None:
    def payload(relative: str, *, label: str) -> bytes:
        if payload_files is not None:
            return payload_files[relative]
        return read_regular_file_bytes(
            staging / relative, label=label, max_bytes=MAX_EVIDENCE_BYTES
        )

    manifest_path = staging / EVIDENCE_PATHS[f"{side}_runtime_manifest"]
    report_path = staging / EVIDENCE_PATHS[f"{side}_run_report"]
    manifest = parse_json_object(
        payload(
            EVIDENCE_PATHS[f"{side}_runtime_manifest"],
            label=f"{side} runtime manifest",
        ),
        label=f"{side} runtime manifest",
    )
    result = verify_runtime_manifest_snapshot(
        payload(EVIDENCE_PATHS[f"{side}_run_report"], label=f"{side} run report"),
        manifest,
        report=report_path,
        manifest=manifest_path,
        expected_image_digest=runtime_digest,
        require_strict_runtime=True,
    )
    if result.errors:
        raise EvidencePackError(
            f"{side} runtime snapshot is invalid: " + "; ".join(result.errors)
        )
    try:
        identity = decode_artifact_identity(
            payload(
                EVIDENCE_PATHS[f"{side}_provider_identity"],
                label=f"{side} artifact identity",
            )
        )
    except (RuntimeProviderEvidenceError, StrictJsonError) as exc:
        raise EvidencePackError(str(exc)) from exc
    config_errors = runtime_side_config_errors(
        payload(
            EVIDENCE_PATHS[f"{side}_runtime_config"],
            label=f"{side} runtime config",
        ),
        role=side,
        provider_name=provider_name,
        artifact_identity_sha256=artifact_identity_sha256(identity),
        schedule_sha256=schedule_sha256,
        policy_digest=policy_digest,
    )
    if config_errors:
        raise EvidencePackError(config_errors[0])


def _validate_input_bindings(
    request: Mapping[str, object],
    *,
    schedule: RuntimeBehavioralSchedule,
    identities: Mapping[str, InputIdentity],
    baseline_evidence: RuntimeSideEvidence,
    subject_evidence: RuntimeSideEvidence,
) -> None:
    comparison = request.get("comparison")
    if not isinstance(comparison, Mapping):
        raise EvidencePackError("normalized request comparison is invalid")
    dataset_errors = dataset_preparation_binding_errors(request, schedule)
    if dataset_errors:
        raise EvidencePackError(dataset_errors[0])
    if comparison.get("policy") != "inputs/policy.json":
        raise EvidencePackError(
            "normalized request policy must name the canonical policy identity"
        )
    expected_locators: dict[str, object] = {
        "dataset": EVIDENCE_PATHS["schedule"],
        "policy": "inputs/policy.json",
        "baseline_runtime": f"runtime:{identities['baseline_runtime'].digest}",
        "subject_runtime": f"runtime:{identities['subject_runtime'].digest}",
    }
    for side, evidence in (
        ("baseline", baseline_evidence),
        ("subject", subject_evidence),
    ):
        side_request = comparison.get(side)
        artifact_request = (
            side_request.get("artifact") if isinstance(side_request, Mapping) else None
        )
        if not isinstance(artifact_request, Mapping):
            raise EvidencePackError(f"normalized request {side} artifact is invalid")
        expected_locators[side] = artifact_request.get("locator")
        try:
            artifact = decode_artifact_identity(evidence.artifact_identity)
        except RuntimeProviderEvidenceError as exc:
            raise EvidencePackError(
                f"{side} provider artifact identity is invalid: {exc}"
            ) from exc
        if isinstance(artifact, HFSnapshotArtifactIdentity):
            authenticated_model_id = artifact.model_id
        elif isinstance(artifact, GGUFArtifactIdentity):
            authenticated_model_id = artifact.artifact_name
        else:
            assert isinstance(artifact, TensorRTLLMArtifactIdentity)
            authenticated_model_id = artifact.bundle_name
        if artifact_request.get("model_id") != authenticated_model_id:
            raise EvidencePackError(
                f"{side} request model_id does not match provider artifact identity"
            )
    for role, expected in expected_locators.items():
        if identities[role].locator != expected:
            raise EvidencePackError(
                f"{role} input locator does not match the normalized request binding"
            )


def _publish_staged_evidence(
    stage: StagedDirectory,
    payload_files: dict[str, bytes],
    *,
    checksums: bytes,
    manifest_bytes: bytes,
    signature_bytes: bytes,
) -> None:
    """Write signed controls after preflight and check the retained tree across rename."""
    control_files = {
        "checksums.sha256": checksums,
        "manifest.json": manifest_bytes,
        integrity.MANIFEST_SIGNATURE_FILENAME: signature_bytes,
    }
    for relative, payload in control_files.items():
        _write_new(stage.path / relative, payload)
    expected_files = payload_files | control_files
    try:
        stage.require_exact_files(expected_files)
    except OSError as exc:
        raise EvidencePackError(
            f"could not validate staged evidence pack: {exc}"
        ) from exc
    stage.publish(_publish_directory_no_clobber)
    try:
        stage.make_read_only()
        stage.require_exact_files(expected_files)
        stage.require_published_binding()
    except OSError as exc:
        raise EvidencePackError(f"could not finalize evidence pack: {exc}") from exc


def _validate_publication_request(
    normalized_request: Mapping[str, object],
    observations: Sequence[EvidenceObservation],
) -> None:
    request_errors = evaluation_request_errors(normalized_request)
    if request_errors:
        raise EvidencePackError(request_errors[0])
    requested_observations = normalized_request.get("observations", [])
    expected_observations = [
        {
            "id": observation.observation_id,
            "kind": observation.kind,
            "scope": observation.scope,
            "payload_digest": sha256_digest(observation.payload),
        }
        for observation in sorted(observations, key=lambda item: item.observation_id)
    ]
    if requested_observations != expected_observations:
        raise EvidencePackError(
            "normalized request observations do not match publication inputs"
        )


def _input_payloads(
    identities: Mapping[str, InputIdentity],
) -> tuple[dict[str, bytes], dict[str, object]]:
    """Record both the serialized input digest and the material it identifies."""
    payload_files: dict[str, bytes] = {}
    input_manifest: dict[str, object] = {}
    for role in INPUT_ROLES:
        identity = identity_payload(role, identities[role])
        payload = canonical_json_bytes(identity)
        relative = f"inputs/{role}.json"
        payload_files[relative] = payload
        input_manifest[role] = {
            "path": relative,
            "digest": sha256_digest(payload),
            "material_digest": identity["digest"],
        }
    return payload_files, input_manifest


def _add_observations(
    payload_files: dict[str, bytes],
    observations: Sequence[EvidenceObservation],
    *,
    comparison_id: str,
    identities: Mapping[str, InputIdentity],
) -> dict[str, object]:
    """Add the bound envelopes to the payloads and return their manifest entries."""
    if len(observations) > MAX_OBSERVATIONS:
        raise EvidencePackError(
            f"evidence pack supports at most {MAX_OBSERVATIONS} observations"
        )
    observation_manifest: dict[str, object] = {}
    for observation in observations:
        if observation.observation_id in observation_manifest:
            raise EvidencePackError(
                f"duplicate observation_id: {observation.observation_id!r}"
            )
        relative = f"observations/{observation.observation_id}.json"
        envelope = evidence_observation_bytes(
            observation,
            comparison_id=comparison_id,
            schedule_digest=identities["dataset"].digest,
            policy_digest=identities["policy"].digest,
            artifact_digests={
                "baseline": identities["baseline"].digest,
                "subject": identities["subject"].digest,
            },
        )
        payload_files[relative] = envelope
        observation_manifest[observation.observation_id] = {
            "path": relative,
            "digest": sha256_digest(envelope),
            "kind": observation.kind,
            "scope": observation.scope,
        }
    return observation_manifest


def _evidence_manifest(payload_files: Mapping[str, bytes]) -> dict[str, object]:
    """Check all input, evidence and observation bytes before indexing evidence."""
    for relative, payload in payload_files.items():
        if not isinstance(payload, bytes) or not payload:
            raise EvidencePackError(f"{relative} must contain non-empty bytes")
        if len(payload) > MAX_EVIDENCE_BYTES:
            raise EvidencePackError(
                f"{relative} exceeds the {MAX_EVIDENCE_BYTES}-byte limit"
            )

    return {
        role: {
            "path": relative,
            "digest": sha256_digest(payload_files[relative]),
        }
        for role, relative in EVIDENCE_PATHS.items()
    }


def publish_comparison_evidence(
    destination: Path,
    *,
    comparison_id: str,
    baseline: InputIdentity,
    subject: InputIdentity,
    dataset: InputIdentity,
    baseline_runtime: InputIdentity,
    subject_runtime: InputIdentity,
    policy: InputIdentity,
    normalized_request: Mapping[str, object],
    schedule: RuntimeBehavioralSchedule,
    policy_bytes: bytes,
    baseline_evidence: RuntimeSideEvidence,
    subject_evidence: RuntimeSideEvidence,
    signing_key_path: Path | ed25519.Ed25519PrivateKey,
    observations: Sequence[EvidenceObservation] = (),
    scorer_registry: ScorerExtensionRegistry | None = None,
    expected_paired_records: Mapping[str, object] | None = None,
) -> EvidencePublication:
    """Derive, preflight, sign, and atomically publish one comparison."""

    destination = Path(destination)
    if destination.name in {"", ".", ".."}:
        raise EvidencePackError("evidence destination must name a directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.parent.is_symlink():
        raise EvidencePackError("evidence destination parent must not be a symlink")
    if os.path.lexists(destination):
        raise EvidencePackError(f"evidence destination already exists: {destination}")
    _validate_publication_request(normalized_request, observations)
    metric = request_metric(normalized_request)
    scorer_binding = request_scorer_binding(normalized_request)
    schedule_payload = schedule_bytes(schedule)
    expected_dataset = f"sha256:{schedule.schedule_sha256}"
    if normalize_digest(dataset.digest, label="dataset digest") != expected_dataset:
        raise EvidencePackError(
            "dataset identity must equal the canonical evaluation schedule digest"
        )
    if sha256_digest(policy_bytes) != normalize_digest(
        policy.digest, label="policy digest"
    ):
        raise EvidencePackError("policy identity does not match policy bytes")
    policy_payload = parse_json_object(policy_bytes, label="policy")
    comparison = normalized_request["comparison"]
    assert isinstance(comparison, Mapping)

    paired = derive_paired_records(
        schedule=schedule,
        metric=metric,
        baseline=baseline_evidence,
        subject=subject_evidence,
        baseline_identity_digest=baseline.digest,
        subject_identity_digest=subject.digest,
        baseline_runtime_digest=baseline_runtime.digest,
        subject_runtime_digest=subject_runtime.digest,
        scorer_binding=scorer_binding,
        scorer_registry=scorer_registry,
    )
    if expected_paired_records is not None and paired != dict(expected_paired_records):
        raise EvidencePackError(
            "publication paired records do not match transaction-derived records"
        )
    report = build_comparison_report(
        comparison_id=comparison_id,
        paired_records=paired,
        policy=policy_payload,
        policy_digest=policy.digest,
    )

    identities = {
        "baseline": baseline,
        "subject": subject,
        "dataset": dataset,
        "baseline_runtime": baseline_runtime,
        "subject_runtime": subject_runtime,
        "policy": policy,
    }
    _validate_input_bindings(
        normalized_request,
        schedule=schedule,
        identities=identities,
        baseline_evidence=baseline_evidence,
        subject_evidence=subject_evidence,
    )
    payload_files, input_manifest = _input_payloads(identities)
    payload_files[EVIDENCE_PATHS["request"]] = canonical_json_bytes(
        dict(normalized_request)
    )
    payload_files[EVIDENCE_PATHS["schedule"]] = schedule_payload
    payload_files[EVIDENCE_PATHS["evaluation_report"]] = canonical_json_bytes(report)
    payload_files.update(_side_payloads("baseline", baseline_evidence))
    payload_files.update(_side_payloads("subject", subject_evidence))
    observation_manifest = _add_observations(
        payload_files, observations, comparison_id=comparison_id, identities=identities
    )
    evidence_manifest = _evidence_manifest(payload_files)
    paired_payload = canonical_json_bytes(paired)
    records_path = "records/paired-records.json"
    payload_files[records_path] = paired_payload
    records = paired["records"]
    assert isinstance(records, list)

    private_key = (
        signing_key_path
        if isinstance(signing_key_path, ed25519.Ed25519PrivateKey)
        else _load_private_key(Path(signing_key_path))
    )
    fingerprint = integrity.public_key_fingerprint(private_key.public_key())
    checksums = _checksum_bytes(payload_files)
    manifest = {
        "format": EVIDENCE_PACK_FORMAT,
        "comparison_id": comparison_id,
        "inputs": input_manifest,
        "evidence": evidence_manifest,
        "paired_records": {
            "path": records_path,
            "digest": sha256_digest(paired_payload),
            "count": len(records),
        },
        "checksums_sha256": "checksums.sha256",
        "checksums_sha256_digest": hashlib.sha256(checksums).hexdigest(),
        "signing_key_fingerprint": fingerprint,
    }
    # Only the serialized pairs and their count are needed during staging.
    del paired, records
    if observation_manifest:
        manifest["observations"] = observation_manifest
    manifest_bytes = canonical_json_bytes(manifest)
    signature_bytes, derived_fingerprint = _signature_bytes(
        manifest_bytes, private_key=private_key
    )
    assert fingerprint == derived_fingerprint

    with staged_directory(destination, prefix=f".{destination.name}.staging-") as stage:
        staging = stage.path
        for relative, payload in sorted(payload_files.items()):
            _write_new(staging / relative, payload)
        for side in ("baseline", "subject"):
            runtime_digest = normalize_digest(
                identities[f"{side}_runtime"].digest, label=f"{side} runtime digest"
            )
            side_request = comparison[side]
            assert isinstance(side_request, Mapping)
            runtime = side_request["runtime"]
            assert isinstance(runtime, Mapping)
            provider_name = runtime["provider"]
            assert isinstance(provider_name, str)
            _preflight_runtime_side(
                staging,
                side=side,
                runtime_digest=runtime_digest,
                provider_name=provider_name,
                schedule_sha256=schedule.schedule_sha256,
                policy_digest=policy.digest,
                payload_files=payload_files,
            )
        _publish_staged_evidence(
            stage,
            payload_files,
            checksums=checksums,
            manifest_bytes=manifest_bytes,
            signature_bytes=signature_bytes,
        )
    return EvidencePublication(
        evidence_path=destination,
        pack_manifest_digest=sha256_digest(manifest_bytes),
        policy_verdict=cast(str, report["verdict"]),
    )


__all__ = ["EvidencePublication", "publish_comparison_evidence"]
