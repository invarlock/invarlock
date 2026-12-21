"""Authenticate native pack contents before reading the canonical comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from jsonschema import Draft202012Validator

from invarlock import evidence_pack_integrity as integrity
from invarlock._native_report.validation import validate_comparison_report
from invarlock._schema_diagnostics import format_schema_error
from invarlock.evidence_pack_contract import (
    canonical_json_bytes,
    evidence_observation_errors,
    sha256_digest,
)
from invarlock.evidence_pack_json import (
    StrictJsonError,
    parse_json_bytes,
    read_regular_file_bytes,
)
from invarlock.public_contracts import load_evidence_pack_schema
from invarlock.report_result import EvidenceReportError

_MAX_MANIFEST_BYTES = 256 * 1024
_MAX_REPORT_BYTES = 64 * 1024 * 1024


def load_object_with_bytes(
    path: Path, *, label: str, max_bytes: int = _MAX_REPORT_BYTES
) -> tuple[dict[str, Any], bytes]:
    try:
        raw = read_regular_file_bytes(path, label=label, max_bytes=max_bytes)
        payload = parse_json_bytes(raw, label=label)
    except StrictJsonError as exc:
        raise EvidenceReportError(str(exc)) from exc
    if not isinstance(payload, dict):
        raise EvidenceReportError(f"{label} must be a JSON object")
    return cast(dict[str, Any], payload), raw


def _manifest_schema_errors(manifest: dict[str, Any]) -> list[str]:
    errors = sorted(
        Draft202012Validator(load_evidence_pack_schema()).iter_errors(manifest),
        key=lambda error: tuple(str(part) for part in error.absolute_path),
    )
    return [
        format_schema_error(error, "evidence manifest schema failed at")
        for error in errors
    ]


def _manifest_payload_paths(manifest: dict[str, Any]) -> set[str]:
    paths: set[str] = set()
    for block_name in ("inputs", "evidence", "observations"):
        block = manifest.get(block_name)
        if not isinstance(block, dict):
            continue
        for reference in block.values():
            if isinstance(reference, dict) and isinstance(reference.get("path"), str):
                paths.add(reference["path"])
    paired = manifest.get("paired_records")
    if isinstance(paired, dict) and isinstance(paired.get("path"), str):
        paths.add(paired["path"])
    return paths


def _requested_observations(
    evidence: Path, manifest: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Keep only the observation descriptors while loading their files."""
    block = manifest.get("evidence")
    entry = block.get("request") if isinstance(block, dict) else None
    relative = entry.get("path") if isinstance(entry, dict) else None
    if not isinstance(relative, str):
        raise EvidenceReportError("manifest request reference is invalid")
    path = integrity._normalize_pack_path(evidence, relative)
    if path is None:
        raise EvidenceReportError("manifest request path is unsafe")
    raw = read_regular_file_bytes(
        path, label="normalized request", max_bytes=_MAX_REPORT_BYTES
    )
    request = parse_json_bytes(raw, label="normalized request")
    if not isinstance(request, dict) or canonical_json_bytes(request) != raw:
        raise EvidenceReportError("normalized request is not canonical JSON")
    items = request.get("observations", [])
    if not isinstance(items, list):
        raise EvidenceReportError("normalized request observations are invalid")
    requested: dict[str, dict[str, Any]] = {}
    for item in items:
        observation_id = item.get("id") if isinstance(item, dict) else None
        if not isinstance(observation_id, str) or observation_id in requested:
            raise EvidenceReportError("normalized request observation entry is invalid")
        requested[observation_id] = item
    return requested


def _observation_digests(inputs: dict[str, Any]) -> dict[str, str] | None:
    roles = ("dataset", "policy", "baseline", "subject")
    digests: dict[str, str] = {}
    for role in roles:
        entry = inputs.get(role)
        value = entry.get("material_digest") if isinstance(entry, dict) else None
        if isinstance(value, str):
            digests[role] = value
    return digests if len(digests) == len(roles) else None


def _read_observation(
    evidence: Path, observation_id: str, reference: dict[str, Any]
) -> tuple[dict[str, Any], bytes]:
    relative = reference.get("path")
    if not isinstance(relative, str):
        raise EvidenceReportError(f"observation {observation_id!r} path is invalid")
    safe_path = integrity._normalize_pack_path(evidence, relative)
    if safe_path is None:
        raise EvidenceReportError(f"observation {observation_id!r} path is unsafe")
    label = f"observation {observation_id}"
    raw = read_regular_file_bytes(safe_path, label=label, max_bytes=_MAX_REPORT_BYTES)
    payload = parse_json_bytes(raw, label=label)
    if not isinstance(payload, dict):
        raise EvidenceReportError(
            f"observation {observation_id!r} must be a JSON object"
        )
    return payload, raw


def _observation_descriptor(
    observation_id: str, payload: dict[str, Any]
) -> dict[str, Any]:
    observation_payload = payload.get("payload")
    payload_digest = (
        sha256_digest(canonical_json_bytes(observation_payload))
        if isinstance(observation_payload, dict)
        else None
    )
    return {
        "id": observation_id,
        "kind": payload.get("kind"),
        "scope": payload.get("scope"),
        "payload_digest": payload_digest,
    }


def _load_observations(
    evidence: Path,
    manifest: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    try:
        requested = _requested_observations(evidence, manifest)
    except (EvidenceReportError, StrictJsonError) as exc:
        return [], [str(exc)]
    references = manifest.get("observations")
    if references is None:
        if requested:
            return [], ["normalized request observations are missing from manifest"]
        return [], []
    if not isinstance(references, dict):
        return [], ["manifest observations are invalid"]
    if references.keys() != requested.keys():
        return [], ["manifest observations do not match normalized request"]
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict):
        return [], ["manifest inputs are invalid"]

    digests = _observation_digests(inputs)
    comparison_id = manifest.get("comparison_id")
    if not isinstance(comparison_id, str) or digests is None:
        return [], ["manifest observation bindings are unavailable"]
    artifacts = {side: digests[side] for side in ("baseline", "subject")}

    loaded: list[dict[str, Any]] = []
    errors: list[str] = []
    for observation_id, reference in sorted(references.items()):
        if not isinstance(observation_id, str) or not isinstance(reference, dict):
            errors.append("manifest observation entry is invalid")
            continue
        try:
            payload, raw = _read_observation(evidence, observation_id, reference)
        except (EvidenceReportError, StrictJsonError) as exc:
            errors.append(str(exc))
            continue
        local_errors: list[str] = []
        if canonical_json_bytes(payload) != raw:
            local_errors.append(
                f"observation {observation_id!r} must use canonical JSON"
            )
        if sha256_digest(raw) != reference.get("digest"):
            local_errors.append(
                f"manifest digest does not bind observation {observation_id!r}"
            )
        if requested[observation_id] != _observation_descriptor(
            observation_id, payload
        ):
            local_errors.append(
                f"observation {observation_id!r} does not match normalized request"
            )
        local_errors.extend(
            evidence_observation_errors(
                payload,
                observation_id=observation_id,
                reference=reference,
                comparison_id=comparison_id,
                schedule_digest=digests["dataset"],
                policy_digest=digests["policy"],
                artifact_digests=artifacts,
            )
        )
        errors.extend(local_errors)
        if not local_errors:
            loaded.append(payload)
    return loaded, errors


def _reference_binding_errors(evidence: Path, manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for block_name in ("inputs", "evidence"):
        block = manifest.get(block_name)
        if not isinstance(block, dict):
            continue
        for role, reference in block.items():
            if not isinstance(reference, dict):
                continue
            relative = reference.get("path")
            if not isinstance(relative, str):
                continue
            try:
                raw = read_regular_file_bytes(
                    evidence / relative,
                    label=f"{block_name}.{role}",
                    max_bytes=_MAX_REPORT_BYTES,
                )
            except StrictJsonError as exc:
                errors.append(str(exc))
                continue
            if reference.get("digest") != sha256_digest(raw):
                errors.append(f"manifest digest does not bind {relative}")
            if block_name == "inputs":
                try:
                    identity = parse_json_bytes(raw, label=f"input identity {role}")
                except StrictJsonError as exc:
                    errors.append(str(exc))
                    continue
                if not isinstance(identity, dict):
                    errors.append(f"input identity {role} must be a JSON object")
                elif reference.get("material_digest") != identity.get("digest"):
                    errors.append(f"manifest material digest does not bind {relative}")
    errors.extend(_paired_record_errors(evidence, manifest.get("paired_records")))
    return errors


def _paired_record_errors(evidence: Path, paired: object) -> list[str]:
    if not isinstance(paired, dict) or not isinstance(paired.get("path"), str):
        return []
    try:
        raw = read_regular_file_bytes(
            evidence / paired["path"],
            label="paired records",
            max_bytes=_MAX_REPORT_BYTES,
        )
        payload = parse_json_bytes(raw, label="paired records")
    except StrictJsonError as exc:
        return [str(exc)]
    errors = []
    if paired.get("digest") != sha256_digest(raw):
        errors.append("manifest digest does not bind paired records")
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list) or len(records) != paired.get("count"):
        errors.append("manifest count does not bind paired records")
    return errors


def _inventory_errors(evidence: Path, manifest: dict[str, Any]) -> list[str]:
    inventory_errors, covered = integrity._verify_bound_inventory(evidence, manifest)
    errors = list(inventory_errors)
    expected_payloads = _manifest_payload_paths(manifest)
    expected_inventory = {
        *expected_payloads,
        "checksums.sha256",
        "manifest.json",
        integrity.MANIFEST_SIGNATURE_FILENAME,
    }
    actual_inventory = {
        path.relative_to(evidence).as_posix()
        for path in evidence.rglob("*")
        if path.is_file()
    }
    unexpected_files = sorted(actual_inventory - expected_inventory)
    missing_files = sorted(expected_inventory - actual_inventory)
    if unexpected_files:
        errors.append(
            "evidence pack contains files outside the evidence manifest: "
            + ", ".join(unexpected_files)
        )
    if missing_files:
        errors.append(
            "evidence pack is missing closed inventory files: "
            + ", ".join(missing_files)
        )
    missing_coverage = sorted(expected_payloads - covered)
    unexpected_coverage = sorted(covered - expected_payloads)
    if missing_coverage:
        errors.append(
            "checksums.sha256 does not cover manifest payloads: "
            + ", ".join(missing_coverage)
        )
    if unexpected_coverage:
        errors.append(
            "checksums.sha256 covers files outside the evidence manifest: "
            + ", ".join(unexpected_coverage)
        )
    return errors


def read_signed_report(
    evidence: Path,
) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    """Check the embedded signature and bindings without assuming recipient trust."""
    manifest, manifest_raw = load_object_with_bytes(
        evidence / "manifest.json",
        label="evidence manifest",
        max_bytes=_MAX_MANIFEST_BYTES,
    )
    errors = _manifest_schema_errors(manifest)
    if canonical_json_bytes(manifest) != manifest_raw:
        errors.append("evidence manifest is not canonical JSON")
    signature_errors, signature_warnings, signer = integrity.verify_signature(
        evidence,
        strict=True,
        expected_fingerprints=None,
    )
    errors.extend(signature_errors)
    errors.extend(signature_warnings)
    # Do not interpret any manifest-controlled path until the signed manifest
    # has passed the closed schema. The schema pins every payload path.
    if errors:
        raise EvidenceReportError("; ".join(dict.fromkeys(errors)))
    errors.extend(_inventory_errors(evidence, manifest))
    errors.extend(_reference_binding_errors(evidence, manifest))
    observations, observation_errors = _load_observations(evidence, manifest)
    errors.extend(observation_errors)
    if errors:
        raise EvidenceReportError("; ".join(dict.fromkeys(errors)))
    if not isinstance(signer, str):
        raise EvidenceReportError("evidence signature fingerprint is unavailable")
    evidence_block = manifest.get("evidence")
    reference = (
        evidence_block.get("evaluation_report")
        if isinstance(evidence_block, dict)
        else None
    )
    relative = reference.get("path") if isinstance(reference, dict) else None
    if relative != "reports/evaluation.report.json":
        raise EvidenceReportError("manifest does not bind the canonical report role")
    report_path = evidence / "reports/evaluation.report.json"
    try:
        report_path.resolve().relative_to(evidence.resolve())
    except ValueError as exc:
        raise EvidenceReportError(
            "canonical report path escapes the evidence pack"
        ) from exc
    report, report_raw = load_object_with_bytes(
        evidence / "reports/evaluation.report.json",
        label="canonical evaluation report",
    )
    if canonical_json_bytes(report) != report_raw:
        raise EvidenceReportError("canonical evaluation report is not canonical JSON")
    return validate_comparison_report(report), signer, observations
