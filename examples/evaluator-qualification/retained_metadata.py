"""Validate matrix claims and retained transaction metadata before verification."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from invarlock.evidence_pack_json import (
    StrictJsonError,
    parse_json_bytes,
    read_regular_file_bytes,
)

_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_PACKAGE_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_TRANSACTION_FIELDS = {
    "base_image_id",
    "entrypoint",
    "evaluator_version",
    "executed_on",
    "format",
    "lock_sha256",
    "profile_id",
    "runtime_image_id",
    "source_bundle_sha256",
    "source_commit",
    "verification",
}
_VERIFICATION_FIELDS = {
    "artifact_digests",
    "evidence_signer_fingerprint",
    "policy_verdict",
    "runtime_digests",
    "schedule_digest",
    "trust_profile_digest",
    "verifier_fingerprint",
    "verifier_identity",
}
_RETAINED_CLAIM_FIELDS = {"dataset_name", "package_id", "record_count", "role"}
_RETAINED_ROLES = {"deployment_approval", "flagship", "portability"}


def positive_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def retained_transactions(value: object, *, profile_id: str) -> list[dict[str, object]]:
    """Validate every explicitly retained signed transaction for one adapter."""

    if not isinstance(value, list):
        raise ValueError(f"{profile_id}: demonstration status is invalid")
    retained: list[dict[str, object]] = []
    package_ids: set[str] = set()
    roles: set[str] = set()
    for claim in value:
        if not isinstance(claim, dict) or set(claim) != _RETAINED_CLAIM_FIELDS:
            raise ValueError(f"{profile_id}: demonstration status is invalid")
        dataset_name = claim.get("dataset_name")
        package_id = claim.get("package_id")
        record_count = claim.get("record_count")
        role = claim.get("role")
        if (
            not isinstance(dataset_name, str)
            or not dataset_name.strip()
            or not isinstance(package_id, str)
            or _PACKAGE_ID.fullmatch(package_id) is None
            or package_id in package_ids
            or not positive_count(record_count)
            or role not in _RETAINED_ROLES
            or role in roles
        ):
            raise ValueError(f"{profile_id}: demonstration status is invalid")
        package_ids.add(package_id)
        assert isinstance(role, str)
        roles.add(role)
        retained.append(
            {
                "dataset_name": dataset_name,
                "package_id": package_id,
                "record_count": record_count,
                "role": role,
            }
        )
    return retained


def _sha256(value: object, *, label: str) -> str:
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise ValueError(f"{label} must be a sha256 digest")
    return value


def _side_digests(value: object, *, label: str) -> dict[str, str]:
    if not isinstance(value, dict) or set(value) != {"baseline", "subject"}:
        raise ValueError(f"{label} must contain exactly baseline and subject")
    return {
        side: _sha256(value[side], label=f"{label}.{side}")
        for side in ("baseline", "subject")
    }


def load_retained_transaction(path: Path, *, profile_id: str) -> dict[str, Any]:
    """Load strict, bounded metadata that selects retained trust inputs."""

    try:
        payload = read_regular_file_bytes(
            path,
            label=f"{profile_id} retained transaction metadata",
            max_bytes=1024 * 1024,
        )
        value = parse_json_bytes(
            payload, label=f"{profile_id} retained transaction metadata"
        )
    except StrictJsonError as exc:
        raise ValueError(str(exc)) from exc
    if not isinstance(value, dict) or set(value) != _TRANSACTION_FIELDS:
        raise ValueError(f"{profile_id}: retained transaction fields are invalid")
    if (
        value.get("format") != "invarlock/retained-evaluator-transaction-v1"
        or value.get("profile_id") != profile_id
    ):
        raise ValueError(f"{profile_id}: retained transaction metadata is invalid")
    for field in (
        "base_image_id",
        "lock_sha256",
        "runtime_image_id",
        "source_bundle_sha256",
    ):
        _sha256(value.get(field), label=f"{profile_id} {field}")
    if (
        not isinstance(value.get("source_commit"), str)
        or _COMMIT.fullmatch(value["source_commit"]) is None
    ):
        raise ValueError(f"{profile_id}: source commit is invalid")
    if (
        not isinstance(value.get("executed_on"), str)
        or _DATE.fullmatch(value["executed_on"]) is None
    ):
        raise ValueError(f"{profile_id}: execution date is invalid")
    if (
        not isinstance(value.get("evaluator_version"), str)
        or not value["evaluator_version"]
    ):
        raise ValueError(f"{profile_id}: evaluator version is invalid")
    entrypoint = value.get("entrypoint")
    if (
        not isinstance(entrypoint, list)
        or not entrypoint
        or any(
            not isinstance(part, str) or not part or "\x00" in part
            for part in entrypoint
        )
    ):
        raise ValueError(f"{profile_id}: entrypoint is invalid")
    verification = value.get("verification")
    if not isinstance(verification, dict) or set(verification) != _VERIFICATION_FIELDS:
        raise ValueError(f"{profile_id}: retained verification fields are invalid")
    _side_digests(verification.get("artifact_digests"), label="artifact digests")
    _side_digests(verification.get("runtime_digests"), label="runtime digests")
    for field in (
        "evidence_signer_fingerprint",
        "schedule_digest",
        "trust_profile_digest",
        "verifier_fingerprint",
    ):
        _sha256(verification.get(field), label=f"{profile_id} {field}")
    if (
        not isinstance(verification.get("verifier_identity"), str)
        or not verification["verifier_identity"].strip()
    ):
        raise ValueError(f"{profile_id}: verifier identity is invalid")
    if verification.get("policy_verdict") not in {"pass", "fail"}:
        raise ValueError(f"{profile_id}: policy verdict is invalid")
    return value
