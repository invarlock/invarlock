"""Portable in-toto/DSSE transport for one InvarLock technical decision.

The embedded signed receipt remains the authoritative replayable result.  This
module authenticates and transports that result; it does not replace evidence
replay or make a recipient's deployment decision.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jsonschema
from cryptography.hazmat.primitives.asymmetric import ed25519

from invarlock._acceptance_signatures import (
    DSSE_PAYLOAD_TYPE,
    AcceptanceAttestationError,
    _authenticate_receipt,
    _authenticated_statement,
    _canonical_json_bytes,
    _digest,
    _dsse_pae,
    _load_object,
    _load_private_key,
    _normalized_digest,
    _safe_identity,
)
from invarlock._acceptance_signatures import (
    SIGNED_RECEIPT_SIGNATURE_FORMAT as SIGNED_RECEIPT_SIGNATURE_FORMAT,
)
from invarlock._acceptance_signatures import (
    _load_public_key as _load_public_key,
)
from invarlock._schema_diagnostics import abbreviate
from invarlock.core.checkpoint_identity import checkpoint_tree_sha256
from invarlock.evidence_pack_integrity import public_key_fingerprint
from invarlock.evidence_pack_json import (
    StrictJsonError,
    parse_json_bytes,
)
from invarlock.filesystem.atomic_file import write_file_no_replace
from invarlock.filesystem.paths import UnsafePathError, pinned_directory
from invarlock.public_contracts import (
    ACCEPTANCE_PREDICATE_FORMAT_VERSION,
    RECIPIENT_ACCEPTANCE_POLICY_FORMAT_VERSION,
    load_acceptance_predicate_schema,
    load_model_artifact_identity_schema,
    load_recipient_acceptance_policy_schema,
)
from invarlock.runtime_providers.tensorrt_llm_identity import (
    read_tensorrt_llm_engine_tree_sha256,
)

ACCEPTANCE_PREDICATE_TYPE = "https://invarlock.dev/attestations/acceptance/v2"
ACCEPTANCE_PREDICATE_FORMAT = ACCEPTANCE_PREDICATE_FORMAT_VERSION
RECIPIENT_POLICY_FORMAT = RECIPIENT_ACCEPTANCE_POLICY_FORMAT_VERSION
IN_TOTO_STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
RECEIPT_MEDIA_TYPE = "application/vnd.invarlock.verification-receipt+json"


@dataclass(frozen=True)
class AcceptanceAttestation:
    """A newly written canonical DSSE envelope."""

    path: Path
    statement: dict[str, Any]
    signer_fingerprint: str


@dataclass(frozen=True)
class AcceptanceDecision:
    """Recipient-side authentication and current-policy result."""

    envelope_authenticated: bool
    receipt_authenticated: bool
    subject_bound: bool
    historical_technical_verdict: str | None
    accepted: bool
    statement: dict[str, Any] | None
    errors: tuple[str, ...]


def _timestamp(value: datetime | None, *, label: str) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise AcceptanceAttestationError(f"{label} must include a timezone")
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _parse_timestamp(value: object, *, label: str) -> datetime:
    if not isinstance(value, str):
        raise AcceptanceAttestationError(f"{label} is invalid")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise AcceptanceAttestationError(f"{label} is invalid") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise AcceptanceAttestationError(f"{label} must include a timezone")
    return parsed.astimezone(UTC)


def _write_no_clobber(path: Path, payload: bytes) -> None:
    try:
        write_file_no_replace(path, payload, mode=0o444)
    except FileExistsError as exc:
        raise AcceptanceAttestationError(
            f"attestation destination already exists: {path.name}"
        ) from exc
    except OSError as exc:
        raise AcceptanceAttestationError(
            "could not write acceptance attestation"
        ) from exc


def _bound_object(
    evidence: Path,
    reference: object,
    *,
    label: str,
) -> tuple[bytes, dict[str, Any]]:
    if not isinstance(reference, dict) or set(reference) != {"path", "digest"}:
        raise AcceptanceAttestationError(f"{label} reference is invalid")
    relative = reference.get("path")
    if (
        not isinstance(relative, str)
        or relative.startswith("/")
        or ".." in Path(relative).parts
    ):
        raise AcceptanceAttestationError(f"{label} path is invalid")
    raw, value = _load_object(evidence / relative, label=label)
    if reference.get("digest") != _digest(raw):
        raise AcceptanceAttestationError(f"{label} digest does not match manifest")
    return raw, value


def _artifact(
    identity_raw: bytes,
    identity: dict[str, Any],
    *,
    anchor: object,
) -> dict[str, Any]:
    identity_digest = _digest(identity_raw)
    if identity_digest != anchor:
        raise AcceptanceAttestationError(
            "artifact identity does not match receipt anchor"
        )
    try:
        jsonschema.Draft202012Validator(load_model_artifact_identity_schema()).validate(
            identity
        )
    except jsonschema.ValidationError as exc:
        raise AcceptanceAttestationError(
            abbreviate(f"artifact identity is invalid: {exc.message}")
        ) from exc
    artifact_format = identity.get("artifact_format")
    if artifact_format == "hf_snapshot":
        exact = identity.get("checkpoint_tree_sha256")
        name = identity.get("model_id")
        digest_kind = "hf_snapshot_tree_sha256"
    elif artifact_format == "gguf":
        exact = identity.get("sha256")
        name = identity.get("artifact_name")
        digest_kind = "file_sha256"
    elif artifact_format == "tensorrt_llm_engine":
        exact = identity.get("engine_bundle_tree_sha256")
        name = identity.get("bundle_name")
        digest_kind = "tensorrt_llm_engine_tree_sha256"
    else:  # pragma: no cover - schema closes this branch
        raise AcceptanceAttestationError("artifact format is unsupported")
    if not isinstance(exact, str) or re.fullmatch(r"[a-f0-9]{64}", exact) is None:
        raise AcceptanceAttestationError(
            "artifact identity lacks an exact content digest"
        )
    if not isinstance(name, str) or not name:
        raise AcceptanceAttestationError("artifact identity name is invalid")
    return {
        "name": name,
        "artifact_format": artifact_format,
        "artifact_digest": "sha256:" + exact,
        "digest_kind": digest_kind,
        "artifact_identity_digest": identity_digest,
        "artifact_identity": identity,
        "artifact_identity_payload": base64.b64encode(identity_raw).decode("ascii"),
    }


def _metric(request: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    comparison = request.get("comparison")
    if not isinstance(comparison, dict):
        raise AcceptanceAttestationError("evidence request comparison is invalid")
    report_metric = report.get("metric")
    if not isinstance(report_metric, str):
        raise AcceptanceAttestationError("comparison report metric is invalid")
    scorer = comparison.get("scorer_extension")
    if scorer is None:
        if comparison.get("metric") != report_metric:
            raise AcceptanceAttestationError(
                "request metric disagrees with comparison report"
            )
        return {"kind": "built_in_metric", "name": report_metric, "scorer": None}
    if not isinstance(scorer, dict):
        raise AcceptanceAttestationError("scorer extension binding is invalid")
    required = (
        "scorer_id",
        "scorer_version",
        "descriptor_sha256",
        "configuration_sha256",
    )
    if any(not isinstance(scorer.get(field), str) for field in required):
        raise AcceptanceAttestationError("scorer extension identity is incomplete")
    return {
        "kind": "scorer_extension",
        "name": report_metric,
        "scorer": {
            field: (
                "sha256:" + scorer[field]
                if field.endswith("_sha256")
                and not str(scorer[field]).startswith("sha256:")
                else scorer[field]
            )
            for field in required
        },
    }


@dataclass(frozen=True)
class _BoundEvidence:
    artifacts: dict[str, dict[str, Any]]
    contracts: dict[str, Any]
    schedule_format: object
    schedule_digest: str
    dataset_identity: dict[str, Any]
    request: dict[str, Any]
    report: dict[str, Any]
    policy_digest: object
    verdict: dict[str, Any]


def _bind_receipt_evidence(
    evidence: Path, receipt_statement: dict[str, Any]
) -> _BoundEvidence:
    """Check the manifest and its referenced bytes before opening the signing key."""
    manifest_raw, manifest = _load_object(
        evidence / "manifest.json", label="evidence manifest"
    )
    if receipt_statement.get("pack_manifest_digest") != _digest(manifest_raw):
        raise AcceptanceAttestationError(
            "receipt does not bind the supplied evidence manifest"
        )
    references = manifest.get("evidence")
    if not isinstance(references, dict):
        raise AcceptanceAttestationError("evidence manifest references are invalid")

    def read(role: str, label: str) -> tuple[bytes, dict[str, Any]]:
        return _bound_object(evidence, references.get(role), label=label)

    identities = {
        side: read(f"{side}_provider_identity", f"{side} artifact identity")
        for side in ("baseline", "subject")
    }
    schedule_raw, schedule = read("schedule", "evaluation schedule")
    _, report = read("evaluation_report", "comparison report")
    _, request = read("request", "evaluation request")

    anchors = receipt_statement.get("anchors")
    if not isinstance(anchors, dict):
        raise AcceptanceAttestationError("receipt anchors are invalid")
    artifact_anchors = anchors.get("artifact_digests")
    if not isinstance(artifact_anchors, dict):
        raise AcceptanceAttestationError("receipt artifact anchors are invalid")
    artifacts = {
        side: _artifact(*identity, anchor=artifact_anchors.get(side))
        for side, identity in identities.items()
    }
    schedule_digest = _digest(schedule_raw)
    if anchors.get("schedule_digest") != schedule_digest:
        raise AcceptanceAttestationError(
            "evaluation schedule does not match receipt anchor"
        )
    dataset_identity = schedule.get("dataset_identity")
    if not isinstance(dataset_identity, dict) or not dataset_identity:
        raise AcceptanceAttestationError(
            "evaluation schedule source identity is invalid"
        )
    verdict = receipt_statement.get("verdict")
    assert isinstance(verdict, dict)
    if verdict.get("integrity_ok") is not True:
        raise AcceptanceAttestationError(
            "only integrity-verified receipts can be transported"
        )
    if verdict.get("policy_verdict") is None:
        raise AcceptanceAttestationError(
            "receipt has no completed technical policy verdict"
        )
    if report.get("verdict") != verdict.get("policy_verdict"):
        raise AcceptanceAttestationError(
            "comparison report verdict disagrees with receipt"
        )
    policy_digest = anchors.get("policy_digest")
    if report.get("policy_digest") != policy_digest:
        raise AcceptanceAttestationError(
            "comparison report policy disagrees with receipt"
        )
    return _BoundEvidence(
        artifacts=artifacts,
        contracts={
            "invarlock_release": "0.15.0",
            "evidence_pack": manifest.get("format"),
            "comparison_report": report.get("format"),
            "receipt": receipt_statement.get("format"),
        },
        schedule_format=schedule.get("format_version"),
        schedule_digest=schedule_digest,
        dataset_identity=dataset_identity,
        request=request,
        report=report,
        policy_digest=policy_digest,
        verdict=verdict,
    )


def write_acceptance_attestation(
    receipt_path: Path,
    evidence_path: Path,
    output_path: Path,
    *,
    signing_key_path: Path,
    signer_identity: str,
    policy_identity: str,
    issued_at: datetime,
    evaluation_completed_at: datetime | None = None,
) -> AcceptanceAttestation:
    """Wrap one signed receipt in a canonical in-toto Statement and DSSE envelope."""

    evidence = Path(evidence_path)
    if not evidence.is_dir() or evidence.is_symlink():
        raise AcceptanceAttestationError("evidence must be a real directory")
    receipt_raw, receipt = _load_object(
        Path(receipt_path), label="verification receipt"
    )
    receipt_statement, receipt_identity, receipt_fingerprint = _authenticate_receipt(
        receipt
    )
    bound = _bind_receipt_evidence(evidence, receipt_statement)
    key = _load_private_key(Path(signing_key_path))
    envelope_fingerprint = public_key_fingerprint(key.public_key())
    envelope_identity = _safe_identity(
        signer_identity, label="attestation signer identity"
    )
    relationship = (
        "same_signer"
        if envelope_fingerprint == receipt_fingerprint
        and envelope_identity == receipt_identity
        else "countersigned"
    )
    predicate: dict[str, Any] = {
        "format": ACCEPTANCE_PREDICATE_FORMAT,
        "subject": bound.artifacts["subject"],
        "baseline": bound.artifacts["baseline"],
        "contracts": bound.contracts,
        "evaluation_source": {
            "schedule_format": bound.schedule_format,
            "schedule_digest": bound.schedule_digest,
            "identity_digest": _digest(_canonical_json_bytes(bound.dataset_identity)),
            "identity": bound.dataset_identity,
        },
        "metric": _metric(bound.request, bound.report),
        "policy": {
            "identity": _safe_identity(
                policy_identity, label="evaluated policy identity"
            ),
            "digest": bound.policy_digest,
        },
        "technical_verdict": dict(bound.verdict),
        "timestamps": {
            "evaluation_completed_at": _timestamp(
                evaluation_completed_at, label="evaluation completion timestamp"
            ),
            # Native receipts do not authenticate an issuance time.
            "receipt_issued_at": None,
            "attestation_issued_at": _timestamp(
                issued_at, label="attestation issuance timestamp"
            ),
        },
        "signers": {
            "receipt": {
                "identity": receipt_identity,
                "fingerprint": receipt_fingerprint,
            },
            "envelope": {
                "identity": envelope_identity,
                "fingerprint": envelope_fingerprint,
            },
            "relationship": relationship,
        },
        "receipt": {
            "representation": "embedded",
            "media_type": RECEIPT_MEDIA_TYPE,
            "digest": _digest(receipt_raw),
            "raw_base64": base64.b64encode(receipt_raw).decode("ascii"),
            "content": receipt,
        },
    }
    return _write_signed_predicate(output_path, predicate, key, envelope_fingerprint)


def _write_signed_predicate(
    output_path: Path,
    predicate: dict[str, Any],
    key: ed25519.Ed25519PrivateKey,
    envelope_fingerprint: str,
) -> AcceptanceAttestation:
    try:
        jsonschema.Draft202012Validator(load_acceptance_predicate_schema()).validate(
            predicate
        )
    except jsonschema.ValidationError as exc:
        raise AcceptanceAttestationError(
            abbreviate(f"acceptance predicate is invalid: {exc.message}")
        ) from exc
    subject = predicate["subject"]
    subject_digest = subject["artifact_digest"].removeprefix("sha256:")
    statement = {
        "_type": IN_TOTO_STATEMENT_TYPE,
        "subject": [
            {
                "name": subject["name"],
                "digest": {"sha256": subject_digest},
            }
        ],
        "predicateType": ACCEPTANCE_PREDICATE_TYPE,
        "predicate": predicate,
    }
    payload = _canonical_json_bytes(statement)
    signature = key.sign(_dsse_pae(DSSE_PAYLOAD_TYPE, payload))
    envelope = {
        "payloadType": DSSE_PAYLOAD_TYPE,
        "payload": base64.b64encode(payload).decode("ascii"),
        "signatures": [
            {
                "keyid": envelope_fingerprint,
                "sig": base64.b64encode(signature).decode("ascii"),
            }
        ],
    }
    output = Path(output_path)
    _write_no_clobber(output, _canonical_json_bytes(envelope))
    return AcceptanceAttestation(
        path=output.resolve(),
        statement=statement,
        signer_fingerprint=envelope_fingerprint,
    )


def _load_policy(
    policy: Mapping[str, Any] | Path,
) -> dict[str, Any]:
    if isinstance(policy, Path):
        _raw, value = _load_object(policy, label="recipient acceptance policy")
        return value
    if not isinstance(policy, Mapping):
        raise AcceptanceAttestationError(
            "recipient acceptance policy must be an object"
        )
    return dict(policy)


def _validate_policy_trust_registries(policy: dict[str, Any]) -> None:
    for registry_name in ("trusted_signers", "trusted_receipt_verifiers"):
        seen: set[tuple[str, str]] = set()
        for record in policy[registry_name]:
            trust_key = (record["identity"], record["fingerprint"])
            if trust_key in seen:
                raise AcceptanceAttestationError(
                    f"{registry_name} contains a duplicate identity/fingerprint pair"
                )
            seen.add(trust_key)


def _file_sha256(path: Path) -> str:
    def identity(value: os.stat_result) -> tuple[int, ...]:
        return (
            value.st_dev,
            value.st_ino,
            value.st_mode,
            value.st_size,
            value.st_mtime_ns,
            value.st_ctime_ns,
        )

    descriptor: int | None = None
    try:
        with pinned_directory(path.parent) as parent:
            before = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            if stat.S_ISLNK(before.st_mode):
                raise AcceptanceAttestationError(
                    "subject artifact must not be a symlink"
                )
            if not stat.S_ISREG(before.st_mode):
                raise AcceptanceAttestationError(
                    "file-bound subject artifact must be a regular file"
                )
            flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
            descriptor = os.open(path.name, flags, dir_fd=parent)
            opened = os.fstat(descriptor)
            if not stat.S_ISREG(opened.st_mode) or identity(before) != identity(opened):
                raise AcceptanceAttestationError(
                    "subject artifact changed before it could be hashed"
                )
            digest = hashlib.sha256()
            try:
                handle = os.fdopen(descriptor, "rb")
            except BaseException:
                owned_descriptor = descriptor
                descriptor = None
                os.close(owned_descriptor)
                raise
            descriptor = None
            with handle:
                while chunk := handle.read(1024 * 1024):
                    digest.update(chunk)
                after = os.fstat(handle.fileno())
                rebound = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
                if identity(before) != identity(after) or identity(before) != identity(
                    rebound
                ):
                    raise AcceptanceAttestationError(
                        "subject artifact changed while it was being hashed"
                    )
    except AcceptanceAttestationError:
        raise
    except UnsafePathError as exc:
        raise AcceptanceAttestationError(
            f"subject artifact could not be read safely: {exc}"
        ) from exc
    except OSError as exc:
        raise AcceptanceAttestationError(
            "subject artifact could not be read safely"
        ) from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return "sha256:" + digest.hexdigest()


def _artifact_path_digest(path: Path, *, digest_kind: object) -> str:
    if digest_kind == "file_sha256":
        return _file_sha256(path)
    if digest_kind == "hf_snapshot_tree_sha256":
        return checkpoint_tree_sha256(path)
    if digest_kind == "tensorrt_llm_engine_tree_sha256":
        return "sha256:" + read_tensorrt_llm_engine_tree_sha256(path)
    raise AcceptanceAttestationError("subject artifact digest kind is unsupported")


def _receipt_bytes_errors(receipt_block: dict[str, Any]) -> list[str]:
    """Check the original bytes independently of the signature over the statement."""
    errors: list[str] = []
    try:
        receipt_raw = base64.b64decode(
            receipt_block["raw_base64"],
            validate=True,
        )
        digest_matches = receipt_block["digest"] == _digest(receipt_raw)
        if not digest_matches:
            errors.append("embedded receipt digest over raw bytes is invalid")
        parsed_receipt = parse_json_bytes(
            receipt_raw,
            label="embedded receipt raw bytes",
        )
        if parsed_receipt != receipt_block["content"]:
            errors.append("embedded receipt raw bytes disagree with content")
    except (StrictJsonError, TypeError, ValueError):
        errors.append("embedded receipt raw bytes are invalid")
    return errors


def _transported_artifact_errors(
    predicate: dict[str, Any], artifact_anchors: object
) -> list[str]:
    if not isinstance(artifact_anchors, dict):
        return ["embedded receipt artifact anchors are invalid"]
    errors: list[str] = []
    for role in ("baseline", "subject"):
        transported = predicate[role]
        try:
            identity_raw = base64.b64decode(
                transported["artifact_identity_payload"],
                validate=True,
            )
            parsed_identity = parse_json_bytes(
                identity_raw,
                label=f"{role} transported artifact identity",
            )
            if parsed_identity != transported["artifact_identity"]:
                raise AcceptanceAttestationError(
                    f"{role} artifact identity payload disagrees with its object"
                )
            reconstructed = _artifact(
                identity_raw,
                transported["artifact_identity"],
                anchor=artifact_anchors.get(role),
            )
        except (
            AcceptanceAttestationError,
            StrictJsonError,
            ValueError,
        ) as exc:
            errors.append(str(exc))
            continue
        if transported != reconstructed:
            errors.append(f"{role} artifact disagrees with embedded identity")
    return errors


def _receipt_consistency_errors(
    predicate: dict[str, Any],
) -> tuple[bool, list[str]]:
    receipt_block = predicate["receipt"]
    errors = _receipt_bytes_errors(receipt_block)
    try:
        receipt_statement, receipt_identity, receipt_fingerprint = (
            _authenticate_receipt(receipt_block["content"])
        )
        # Projection errors below do not invalidate an authentic receipt.
        authenticated = not errors
    except AcceptanceAttestationError as exc:
        errors.append(str(exc).replace("embedded ", "", 1))
        receipt_statement = {}
        receipt_identity = ""
        receipt_fingerprint = ""
        authenticated = False
    if predicate["signers"]["receipt"] != {
        "identity": receipt_identity,
        "fingerprint": receipt_fingerprint,
    }:
        errors.append("predicate receipt signer disagrees with embedded receipt")
    if predicate["contracts"]["receipt"] != receipt_statement.get("format"):
        errors.append("predicate receipt contract disagrees with embedded receipt")
    if predicate["technical_verdict"] != receipt_statement.get("verdict"):
        errors.append("technical verdict disagrees with embedded receipt")
    if predicate["timestamps"]["receipt_issued_at"] is not None:
        errors.append(
            "receipt issuance timestamp is not authenticated by the embedded receipt"
        )
    receipt_anchors = receipt_statement.get("anchors")
    if not isinstance(receipt_anchors, dict):
        return authenticated, errors
    errors.extend(
        _transported_artifact_errors(predicate, receipt_anchors.get("artifact_digests"))
    )
    source = predicate["evaluation_source"]
    if source["identity_digest"] != _digest(_canonical_json_bytes(source["identity"])):
        errors.append("evaluation source identity digest does not match its identity")
    if source["schedule_digest"] != receipt_anchors.get("schedule_digest"):
        errors.append("evaluation source digest disagrees with embedded receipt")
    if predicate["policy"]["digest"] != receipt_anchors.get("policy_digest"):
        errors.append("policy digest disagrees with embedded receipt")
    return authenticated, errors


def _subject_binding_errors(
    statement: dict[str, Any],
    predicate: dict[str, Any],
    *,
    expected_subject_digest: str | None,
    subject_artifact_path: Path | None,
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    subject = predicate["subject"]
    expected_in_toto = [
        {
            "name": subject["name"],
            "digest": {"sha256": subject["artifact_digest"].removeprefix("sha256:")},
        }
    ]
    if statement.get("subject") != expected_in_toto:
        errors.append("in-toto subject disagrees with acceptance predicate")
    if (expected_subject_digest is None) == (subject_artifact_path is None):
        raise AcceptanceAttestationError(
            "provide exactly one expected subject digest or subject artifact path"
        )
    if expected_subject_digest is not None:
        observed = _normalized_digest(
            expected_subject_digest, label="expected subject digest"
        )
    else:
        assert subject_artifact_path is not None
        observed = _artifact_path_digest(
            Path(subject_artifact_path),
            digest_kind=subject["digest_kind"],
        )
    bound = subject["artifact_digest"] == observed
    if not bound:
        errors.append("subject digest does not match recipient artifact")
    return bound, errors


def _recipient_freshness_errors(
    timestamps: dict[str, Any], policy: dict[str, Any], *, now: datetime | None
) -> list[str]:
    """Apply the same clock and skew to the envelope and optional evidence age limits."""
    errors: list[str] = []
    envelope_issued_at = _parse_timestamp(
        timestamps["attestation_issued_at"], label="attestation issuance timestamp"
    )
    current = now or datetime.now(tz=UTC)
    if current.tzinfo is None or current.utcoffset() is None:
        raise AcceptanceAttestationError(
            "recipient current time must include a timezone"
        )
    current = current.astimezone(UTC)
    freshness = policy["freshness"]
    skew = freshness["clock_skew_seconds"]
    envelope_age = (current - envelope_issued_at).total_seconds()
    if envelope_age < -skew:
        errors.append("attestation issuance timestamp is in the future")
    if envelope_age > freshness["max_envelope_age_seconds"] + skew:
        errors.append("attestation envelope is stale under recipient policy")

    max_evidence_age = freshness["max_evidence_age_seconds"]
    if max_evidence_age is None:
        return errors
    receipt_issued_at = timestamps["receipt_issued_at"]
    if receipt_issued_at is None:
        errors.append(
            "authoritative evidence timestamp is unavailable under recipient policy"
        )
        return errors

    evidence_issued_at = _parse_timestamp(
        receipt_issued_at, label="authoritative evidence timestamp"
    )
    evidence_age = (current - evidence_issued_at).total_seconds()
    if evidence_age < -skew:
        errors.append("authoritative evidence timestamp is in the future")
    if evidence_age > max_evidence_age + skew:
        errors.append("technical evidence is stale under recipient policy")
    return errors


def _recipient_policy_errors(
    statement: dict[str, Any],
    predicate: dict[str, Any],
    policy: dict[str, Any],
    *,
    keyid: str,
    now: datetime | None,
) -> list[str]:
    errors: list[str] = []
    if statement.get("_type") != IN_TOTO_STATEMENT_TYPE:
        errors.append("in-toto Statement type is invalid")
    if statement.get("predicateType") != ACCEPTANCE_PREDICATE_TYPE:
        errors.append("acceptance predicate type is invalid")

    signers = predicate["signers"]
    envelope_signer = signers["envelope"]
    if envelope_signer["fingerprint"] != keyid:
        errors.append("predicate envelope signer disagrees with DSSE key ID")
    receipt_signer = signers["receipt"]
    # Use the authenticated DSSE key ID even if the predicate claims another key.
    for label, registry, identity, fingerprint in (
        ("envelope signer", "trusted_signers", envelope_signer["identity"], keyid),
        (
            "receipt verifier",
            "trusted_receipt_verifiers",
            receipt_signer["identity"],
            receipt_signer["fingerprint"],
        ),
    ):
        matches = [
            record
            for record in policy[registry]
            if record["fingerprint"] == fingerprint and record["identity"] == identity
        ]
        if not matches:
            errors.append(f"{label} is not trusted by recipient policy")
        elif len(matches) != 1:
            errors.append(f"{label} has multiple matching recipient trust records")
        elif matches[0]["status"] == "revoked":
            errors.append(f"{label} is revoked by recipient policy")

    expected_profile_digest = policy.get("expected_receipt_trust_profile_digest")
    if expected_profile_digest is not None:
        receipt_statement = predicate["receipt"]["content"].get("statement")
        verifier = (
            receipt_statement.get("verifier")
            if isinstance(receipt_statement, dict)
            else None
        )
        if (
            not isinstance(verifier, dict)
            or verifier.get("trust_profile_digest") != expected_profile_digest
        ):
            errors.append(
                "receipt trust-profile digest does not satisfy recipient policy"
            )

    if policy["expected_predicate_type"] != statement.get("predicateType"):
        errors.append("predicate type is not allowed by recipient policy")
    if (
        predicate["contracts"]["invarlock_release"]
        not in policy["allowed_contract_versions"]
    ):
        errors.append("contract version is not allowed by recipient policy")
    technical = predicate["technical_verdict"]
    if (
        technical["policy_verdict"] != policy["required_technical_verdict"]
        or technical["ok"] is not True
        or technical["integrity_ok"] is not True
    ):
        errors.append("technical verdict does not satisfy recipient policy")
    relationship = signers["relationship"]
    actual_relationship = (
        "same_signer" if receipt_signer == envelope_signer else "countersigned"
    )
    if relationship != actual_relationship:
        errors.append("declared signer relationship is inconsistent")
    if relationship == "countersigned" and not policy["allow_countersigned_receipts"]:
        errors.append("countersigned receipts are not allowed by recipient policy")

    errors.extend(_recipient_freshness_errors(predicate["timestamps"], policy, now=now))
    return errors


def verify_acceptance_attestation(
    envelope_path: Path,
    *,
    trusted_public_keys: Mapping[str, Path | bytes | ed25519.Ed25519PublicKey],
    recipient_policy: Mapping[str, Any] | Path,
    expected_subject_digest: str | None = None,
    subject_artifact_path: Path | None = None,
    now: datetime | None = None,
) -> AcceptanceDecision:
    """Authenticate an envelope and apply one independently supplied policy."""

    errors: list[str] = []
    envelope_authenticated = False
    receipt_authenticated = False
    subject_bound = False
    statement: dict[str, Any] | None = None
    verdict: str | None = None
    try:
        statement, keyid = _authenticated_statement(
            Path(envelope_path), trusted_public_keys
        )
        envelope_authenticated = True
        policy = _load_policy(recipient_policy)
        jsonschema.Draft202012Validator(
            load_recipient_acceptance_policy_schema()
        ).validate(policy)
        _validate_policy_trust_registries(policy)
        if set(statement) != {"_type", "subject", "predicateType", "predicate"}:
            raise AcceptanceAttestationError("in-toto Statement fields are invalid")
        predicate = statement.get("predicate")
        if not isinstance(predicate, dict):
            raise AcceptanceAttestationError("acceptance predicate is invalid")
        jsonschema.Draft202012Validator(load_acceptance_predicate_schema()).validate(
            predicate
        )
        receipt_authenticated, receipt_errors = _receipt_consistency_errors(predicate)
        errors.extend(receipt_errors)
        if receipt_authenticated:
            receipt_statement = predicate["receipt"]["content"]["statement"]
            verdict = receipt_statement["verdict"]["policy_verdict"]
        subject_bound, subject_errors = _subject_binding_errors(
            statement,
            predicate,
            expected_subject_digest=expected_subject_digest,
            subject_artifact_path=subject_artifact_path,
        )
        errors.extend(subject_errors)
        errors.extend(
            _recipient_policy_errors(
                statement,
                predicate,
                policy,
                keyid=keyid,
                now=now,
            )
        )
    except (
        AcceptanceAttestationError,
        StrictJsonError,
        jsonschema.ValidationError,
    ) as exc:
        message = (
            abbreviate(exc.message)
            if isinstance(exc, jsonschema.ValidationError)
            else str(exc)
        )
        errors.append(message)
    accepted = (
        envelope_authenticated
        and receipt_authenticated
        and subject_bound
        and not errors
    )
    return AcceptanceDecision(
        envelope_authenticated=envelope_authenticated,
        receipt_authenticated=receipt_authenticated,
        subject_bound=subject_bound,
        historical_technical_verdict=verdict,
        accepted=accepted,
        statement=statement,
        errors=tuple(errors),
    )


__all__ = [
    "ACCEPTANCE_PREDICATE_FORMAT",
    "ACCEPTANCE_PREDICATE_TYPE",
    "DSSE_PAYLOAD_TYPE",
    "IN_TOTO_STATEMENT_TYPE",
    "RECIPIENT_POLICY_FORMAT",
    "AcceptanceAttestation",
    "AcceptanceAttestationError",
    "AcceptanceDecision",
    "verify_acceptance_attestation",
    "write_acceptance_attestation",
]
