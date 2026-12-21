"""Load caller-owned trust anchors and compare them with embedded identities."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from invarlock import evidence_pack_integrity as integrity
from invarlock.evidence_pack_contract import (
    EvidencePackError,
    normalize_digest,
    parse_json_object,
    sha256_digest,
)
from invarlock.evidence_pack_json import StrictJsonError, read_regular_file_bytes


@dataclass(frozen=True)
class _IndependentAnchors:
    policy_payload: dict[str, Any] | None
    policy_digest: str | None
    artifact_digests: dict[str, str]
    schedule_digest: str | None
    runtime_digests: dict[str, str]
    signer_fingerprint: str | None
    request_digest: str | None
    errors: tuple[str, ...]

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "policy_digest": self.policy_digest,
            "artifact_digests": self.artifact_digests,
            "schedule_digest": self.schedule_digest,
            "runtime_digests": self.runtime_digests,
            "signer_fingerprint": self.signer_fingerprint,
        }
        if self.request_digest is not None:
            payload["request_digest"] = self.request_digest
        return payload


def _load_independent_policy(
    *, policy_path: Path | None, policy_bytes: bytes | None
) -> tuple[dict[str, Any] | None, str | None, list[str]]:
    if policy_bytes is not None:
        if len(policy_bytes) > 4 * 1024 * 1024:
            return (
                None,
                None,
                ["independent policy anchor exceeds the 4194304-byte size limit"],
            )
        raw = policy_bytes
    elif policy_path is None:
        return None, None, ["independent policy_path anchor is required"]
    else:
        try:
            raw = read_regular_file_bytes(
                Path(policy_path),
                label="independent policy anchor",
                max_bytes=4 * 1024 * 1024,
            )
        except StrictJsonError as exc:
            return None, None, [str(exc)]
    try:
        return (
            parse_json_object(raw, label="independent policy anchor"),
            sha256_digest(raw),
            [],
        )
    except (EvidencePackError, StrictJsonError) as exc:
        return None, None, [str(exc)]


def _normalize_side_anchors(
    values: Mapping[str, str] | None, *, kind: str
) -> tuple[dict[str, str], list[str]]:
    if not isinstance(values, Mapping) or set(values) != {"baseline", "subject"}:
        return {}, [
            f"independent {kind} anchors must contain exactly baseline and subject"
        ]
    normalized: dict[str, str] = {}
    errors: list[str] = []
    for side in ("baseline", "subject"):
        try:
            normalized[side] = normalize_digest(
                values[side], label=f"independent {side} {kind} anchor"
            )
        except EvidencePackError as exc:
            errors.append(str(exc))
    return normalized, errors


def _load_independent_anchors(
    *,
    policy_path: Path | None,
    policy_bytes: bytes | None,
    expected_artifact_digests: Mapping[str, str] | None,
    expected_schedule_digest: str | None,
    expected_runtime_digests: Mapping[str, str] | None,
    expected_signer_fingerprint: str | None,
    expected_request_digest: str | None,
) -> _IndependentAnchors:
    policy, policy_digest, errors = _load_independent_policy(
        policy_path=policy_path, policy_bytes=policy_bytes
    )
    artifacts, artifact_errors = _normalize_side_anchors(
        expected_artifact_digests, kind="artifact"
    )
    errors.extend(artifact_errors)
    try:
        schedule_digest = normalize_digest(
            expected_schedule_digest or "", label="independent schedule anchor"
        )
    except EvidencePackError as exc:
        errors.append(str(exc))
        schedule_digest = None
    runtimes, runtime_errors = _normalize_side_anchors(
        expected_runtime_digests, kind="runtime"
    )
    errors.extend(runtime_errors)
    signer = integrity.normalize_expected_fingerprint(expected_signer_fingerprint)
    if signer is None:
        errors.append("independent signer anchor must be a sha256:... fingerprint")
    request_digest: str | None = None
    if expected_request_digest is not None:
        try:
            request_digest = normalize_digest(
                expected_request_digest, label="independent request anchor"
            )
        except EvidencePackError as exc:
            errors.append(str(exc))
    return _IndependentAnchors(
        policy_payload=policy,
        policy_digest=policy_digest,
        artifact_digests=artifacts,
        schedule_digest=schedule_digest,
        runtime_digests=runtimes,
        signer_fingerprint=signer,
        request_digest=request_digest,
        errors=tuple(errors),
    )


def _identity_anchor_errors(
    identity_digests: Mapping[str, object],
    *,
    canonical_schedule_digest: str,
    artifact_digests: Mapping[str, str],
    schedule_digest: str | None,
    policy_digest: str | None,
    runtime_digests: Mapping[str, str],
) -> list[str]:
    errors: list[str] = []
    for side in ("baseline", "subject"):
        if (
            artifact_digests.get(side) is not None
            and identity_digests.get(side) != artifact_digests[side]
        ):
            errors.append(
                f"embedded {side} artifact identity does not match caller artifact anchor"
            )
    if identity_digests.get("dataset") != canonical_schedule_digest:
        errors.append("dataset identity does not match the canonical schedule")
    if (
        schedule_digest is not None
        and identity_digests.get("dataset") != schedule_digest
    ):
        errors.append(
            "embedded canonical schedule identity does not match caller schedule anchor"
        )
    if policy_digest is not None and identity_digests.get("policy") != policy_digest:
        errors.append("embedded policy identity does not match caller policy anchor")
    for side in ("baseline", "subject"):
        if (
            runtime_digests.get(side) is not None
            and identity_digests.get(f"{side}_runtime") != runtime_digests[side]
        ):
            errors.append(
                f"embedded {side} runtime identity does not match caller runtime anchor"
            )
    return errors
