"""Validate the closed manifest and its paths before reading pack entries."""

from __future__ import annotations

import re
from typing import Any

from invarlock._schema_diagnostics import schema_issue
from invarlock.evidence_pack_contract import (
    EVIDENCE_PACK_FORMAT,
    EVIDENCE_PATHS,
    INPUT_ROLES,
)
from invarlock.public_contracts import load_evidence_pack_schema

_DIGEST_RE = re.compile(r"sha256:[a-f0-9]{64}\Z")
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")


def _reference_errors(reference: dict[str, Any], *, label: str, path: str) -> list[str]:
    errors: list[str] = []
    if reference.get("path") != path:
        errors.append(f"{label} path is invalid")
    digest = reference.get("digest")
    if not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest):
        errors.append(f"{label} digest is invalid")
    return errors


def _validate_manifest_inputs(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    inputs = payload.get("inputs")
    if not isinstance(inputs, dict) or set(inputs) != set(INPUT_ROLES):
        return [
            "manifest inputs must contain baseline, subject, dataset, both "
            "runtimes, and policy"
        ]
    for role in INPUT_ROLES:
        reference = inputs.get(role)
        if not isinstance(reference, dict) or set(reference) != {
            "path",
            "digest",
            "material_digest",
        }:
            errors.append(f"manifest input {role} fields are invalid")
            continue
        errors.extend(
            _reference_errors(
                reference, label=f"manifest input {role}", path=f"inputs/{role}.json"
            )
        )
        material = reference.get("material_digest")
        if not isinstance(material, str) or not _DIGEST_RE.fullmatch(material):
            errors.append(f"manifest input {role} material_digest is invalid")
    return errors


def _validate_manifest_evidence(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    evidence = payload.get("evidence")
    if not isinstance(evidence, dict) or set(evidence) != set(EVIDENCE_PATHS):
        return ["manifest evidence roles are invalid"]
    for role, relative in EVIDENCE_PATHS.items():
        reference = evidence.get(role)
        if not isinstance(reference, dict) or set(reference) != {"path", "digest"}:
            errors.append(f"manifest evidence {role} fields are invalid")
            continue
        errors.extend(
            _reference_errors(
                reference, label=f"manifest evidence {role}", path=relative
            )
        )
    return errors


def _validate_manifest_paired_records(payload: dict[str, Any]) -> list[str]:
    paired = payload.get("paired_records")
    if not isinstance(paired, dict) or set(paired) != {"path", "digest", "count"}:
        return ["manifest paired_records fields are invalid"]
    errors = _reference_errors(
        paired, label="manifest paired_records", path="records/paired-records.json"
    )
    count = paired.get("count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        errors.append("manifest paired_records count is invalid")
    return errors


def _validate_manifest_observations(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    observations = payload.get("observations")
    if observations is None:
        return errors
    if not isinstance(observations, dict) or not 1 <= len(observations) <= 64:
        return ["manifest observations must contain between 1 and 64 entries"]
    for observation_id, reference in observations.items():
        if (
            not isinstance(observation_id, str)
            or _IDENTIFIER_RE.fullmatch(observation_id) is None
        ):
            errors.append("manifest observation identifier is invalid")
            continue
        if not isinstance(reference, dict) or set(reference) != {
            "path",
            "digest",
            "kind",
            "scope",
        }:
            errors.append(f"manifest observation {observation_id!r} fields are invalid")
            continue
        errors.extend(
            _reference_errors(
                reference,
                label=f"manifest observation {observation_id!r}",
                path=f"observations/{observation_id}.json",
            )
        )
    return errors


def _validate_manifest(payload: object) -> list[str]:
    if not isinstance(payload, dict):
        return ["manifest must decode to a JSON object"]
    manifest_format = payload.get("format")
    if manifest_format != EVIDENCE_PACK_FORMAT:
        return [
            f"unsupported manifest format {manifest_format!r}; expected "
            f"{EVIDENCE_PACK_FORMAT!r}"
        ]
    issue = schema_issue(payload, load_evidence_pack_schema(), "manifest schema failed")
    errors = [issue] if issue else []
    expected_fields = {
        "format",
        "comparison_id",
        "inputs",
        "evidence",
        "paired_records",
        "checksums_sha256",
        "checksums_sha256_digest",
        "signing_key_fingerprint",
    }
    actual_fields = frozenset(payload)
    if actual_fields not in {
        frozenset(expected_fields),
        frozenset({*expected_fields, "observations"}),
    }:
        errors.append("manifest fields are invalid")
    comparison_id = payload.get("comparison_id")
    if not isinstance(comparison_id, str) or not _IDENTIFIER_RE.fullmatch(
        comparison_id
    ):
        errors.append("manifest comparison_id is invalid")
    if payload.get("checksums_sha256") != "checksums.sha256":
        errors.append("manifest checksums_sha256 is invalid")
    checksums_digest = payload.get("checksums_sha256_digest")
    if not isinstance(checksums_digest, str) or not re.fullmatch(
        r"[a-f0-9]{64}", checksums_digest
    ):
        errors.append("manifest checksums_sha256_digest is invalid")
    fingerprint = payload.get("signing_key_fingerprint")
    if not isinstance(fingerprint, str) or not _DIGEST_RE.fullmatch(fingerprint):
        errors.append("manifest signing_key_fingerprint is invalid")

    errors.extend(_validate_manifest_inputs(payload))
    errors.extend(_validate_manifest_evidence(payload))
    errors.extend(_validate_manifest_paired_records(payload))
    errors.extend(_validate_manifest_observations(payload))
    return errors
