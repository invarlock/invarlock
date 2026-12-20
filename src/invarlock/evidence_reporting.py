"""Render the canonical report inside an evidence pack."""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from xml.etree.ElementTree import Element, SubElement, tostring

from jsonschema import Draft202012Validator

from invarlock import evidence_pack_integrity as integrity
from invarlock._numeric import finite_float
from invarlock._schema_diagnostics import format_schema_error
from invarlock.core.scorer_extension import (
    ScorerExtensionError,
    decode_scorer_binding,
)
from invarlock.evidence_explanation import core_policy_checks
from invarlock.evidence_pack_contract import (
    COMPARISON_REPORT_FORMAT,
    EvidencePackError,
    canonical_json_bytes,
    evidence_observation_errors,
    validated_derived_measurements,
)
from invarlock.evidence_pack_json import (
    StrictJsonError,
    parse_json_bytes,
    read_regular_file_bytes,
)
from invarlock.evidence_pack_snapshot import PackSnapshot
from invarlock.paired_exact_match import (
    PAIRED_CONFIDENCE_INTERVAL_METHOD,
    PairedExactMatchError,
    paired_exact_match_statistics,
)
from invarlock.public_contracts import load_evidence_pack_schema
from invarlock.report_data import bind_report
from invarlock.report_presentation import (
    CheckView,
    IntervalView,
    MetricView,
    ReportView,
    ScoreView,
    number,
    xml_text,
)
from invarlock.report_presentation import (
    render_html as render_report_html,
)
from invarlock.report_presentation import (
    render_markdown as render_report_markdown,
)
from invarlock.report_publication import (
    ReportPublicationError,
    _publish_report_view,
    _requested_report_outputs,
    validate_report_destinations,
)

if TYPE_CHECKING:
    from invarlock.report_trajectory import Trace

_REPORT_FORMAT = "invarlock/evidence-report-v2"

_MAX_MANIFEST_BYTES = 256 * 1024
_MAX_REPORT_BYTES = 64 * 1024 * 1024
_DIRECTORY_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
)


class EvidenceReportError(ValueError):
    """Raised when canonical evidence cannot be rendered safely."""

    def __init__(
        self, message: str, *, exit_code: int = 2, payload: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.payload = payload
        self.written_outputs = (
            dict(payload.get("written_outputs", {})) if payload else {}
        )
        self.failed_output = payload.get("failed_output") if payload else None

    @classmethod
    def _from_render_failure(
        cls,
        cause: Exception,
        *,
        format_version: str,
        kind: str,
        requested: dict[str, str],
        manifest_digest: str | None = None,
    ) -> EvidenceReportError:
        """Report partial writes only when the publisher reached the write step."""
        publication = cause if isinstance(cause, ReportPublicationError) else None
        outputs = {
            "requested_outputs": requested,
            "written_outputs": dict(publication.written_outputs) if publication else {},
            "failed_output": publication.failed_output if publication else None,
        }
        payload: dict[str, Any] = {
            "format_version": format_version,
            "kind": kind,
            "ok": False,
        }
        errors = [str(cause)[:1024]]
        if format_version == _REPORT_FORMAT:
            payload.update(
                pack_manifest_digest=manifest_digest, **outputs, errors=errors
            )
        else:
            payload.update(errors=errors, **outputs)
        return cls(str(cause), payload=payload)


@dataclass(frozen=True)
class EvidenceReportV2:
    text: str
    kind: str
    pack_manifest_digest: str
    requested_outputs: dict[str, str]
    written_outputs: dict[str, str]
    failed_output: str | None = None
    errors: tuple[str, ...] = ()

    _terminal_view: ReportView | None = dataclass_field(
        default=None, kw_only=True, repr=False, compare=False
    )

    @property
    def insights(self) -> dict[str, Any]:
        """Read local diagnostic findings and retest references without parsing a report."""
        from invarlock.report_data import insights

        return insights(self._terminal_view) if self._terminal_view else {}

    def as_json(self) -> str:
        return canonical_json_bytes(
            {
                "format_version": _REPORT_FORMAT,
                "kind": self.kind,
                "ok": not self.errors,
                "pack_manifest_digest": self.pack_manifest_digest,
                "requested_outputs": self.requested_outputs,
                "written_outputs": self.written_outputs,
                "failed_output": self.failed_output,
                "errors": list(self.errors),
            }
        ).decode("utf-8")


def _load_object_with_bytes(
    path: Path, *, label: str, max_bytes: int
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
    for block_name in ("inputs", "evidence"):
        block = manifest.get(block_name)
        if not isinstance(block, dict):
            continue
        for reference in block.values():
            if isinstance(reference, dict) and isinstance(reference.get("path"), str):
                paths.add(reference["path"])
    paired = manifest.get("paired_records")
    if isinstance(paired, dict) and isinstance(paired.get("path"), str):
        paths.add(paired["path"])
    observations = manifest.get("observations")
    if isinstance(observations, dict):
        for reference in observations.values():
            if isinstance(reference, dict) and isinstance(reference.get("path"), str):
                paths.add(reference["path"])
    return paths


def _load_observations(
    evidence: Path,
    manifest: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    references = manifest.get("observations")
    request_reference = manifest.get("evidence")
    request_entry = (
        request_reference.get("request")
        if isinstance(request_reference, dict)
        else None
    )
    request_path = (
        request_entry.get("path") if isinstance(request_entry, dict) else None
    )
    if not isinstance(request_path, str):
        return [], ["manifest request reference is invalid"]
    safe_request_path = integrity._normalize_pack_path(evidence, request_path)
    if safe_request_path is None:
        return [], ["manifest request path is unsafe"]
    try:
        request_raw = read_regular_file_bytes(
            safe_request_path,
            label="normalized request",
            max_bytes=_MAX_REPORT_BYTES,
        )
        request = parse_json_bytes(request_raw, label="normalized request")
    except StrictJsonError as exc:
        return [], [str(exc)]
    if not isinstance(request, dict) or canonical_json_bytes(request) != request_raw:
        return [], ["normalized request is not canonical JSON"]
    requested_items = request.get("observations", [])
    if not isinstance(requested_items, list):
        return [], ["normalized request observations are invalid"]
    requested: dict[str, dict[str, Any]] = {}
    for item in requested_items:
        observation_id = item.get("id") if isinstance(item, dict) else None
        if not isinstance(observation_id, str) or observation_id in requested:
            return [], ["normalized request observation entry is invalid"]
        requested[observation_id] = item
    if references is None:
        return (
            ([], [])
            if not requested
            else ([], ["normalized request observations are missing from manifest"])
        )
    if not isinstance(references, dict):
        return [], ["manifest observations are invalid"]
    if set(references) != set(requested):
        return [], ["manifest observations do not match normalized request"]
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict):
        return [], ["manifest inputs are invalid"]

    def material_digest(role: str) -> str | None:
        reference = inputs.get(role)
        value = (
            reference.get("material_digest") if isinstance(reference, dict) else None
        )
        return value if isinstance(value, str) else None

    schedule_digest = material_digest("dataset")
    policy_digest = material_digest("policy")
    artifacts = {
        side: digest
        for side in ("baseline", "subject")
        if isinstance((digest := material_digest(side)), str)
    }
    comparison_id = manifest.get("comparison_id")
    if (
        not isinstance(comparison_id, str)
        or not isinstance(schedule_digest, str)
        or not isinstance(policy_digest, str)
        or len(artifacts) != 2
    ):
        return [], ["manifest observation bindings are unavailable"]
    loaded: list[dict[str, Any]] = []
    errors: list[str] = []
    for observation_id, reference in sorted(references.items()):
        if not isinstance(observation_id, str) or not isinstance(reference, dict):
            errors.append("manifest observation entry is invalid")
            continue
        relative = reference.get("path")
        if not isinstance(relative, str):
            errors.append(f"observation {observation_id!r} path is invalid")
            continue
        safe_path = integrity._normalize_pack_path(evidence, relative)
        if safe_path is None:
            errors.append(f"observation {observation_id!r} path is unsafe")
            continue
        try:
            raw = read_regular_file_bytes(
                safe_path,
                label=f"observation {observation_id}",
                max_bytes=_MAX_REPORT_BYTES,
            )
            payload = parse_json_bytes(raw, label=f"observation {observation_id}")
        except StrictJsonError as exc:
            errors.append(str(exc))
            continue
        if not isinstance(payload, dict):
            errors.append(f"observation {observation_id!r} must be a JSON object")
            continue
        local_errors: list[str] = []
        if canonical_json_bytes(payload) != raw:
            local_errors.append(
                f"observation {observation_id!r} must use canonical JSON"
            )
        digest = f"sha256:{hashlib.sha256(raw).hexdigest()}"
        if digest != reference.get("digest"):
            local_errors.append(
                f"manifest digest does not bind observation {observation_id!r}"
            )
        observation_payload = payload.get("payload")
        payload_digest = (
            f"sha256:{hashlib.sha256(canonical_json_bytes(observation_payload)).hexdigest()}"
            if isinstance(observation_payload, dict)
            else None
        )
        expected_descriptor = {
            "id": observation_id,
            "kind": payload.get("kind"),
            "scope": payload.get("scope"),
            "payload_digest": payload_digest,
        }
        if requested[observation_id] != expected_descriptor:
            local_errors.append(
                f"observation {observation_id!r} does not match normalized request"
            )
        local_errors.extend(
            evidence_observation_errors(
                payload,
                observation_id=observation_id,
                reference=reference,
                comparison_id=comparison_id,
                schedule_digest=schedule_digest,
                policy_digest=policy_digest,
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
            digest = f"sha256:{hashlib.sha256(raw).hexdigest()}"
            if reference.get("digest") != digest:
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
    paired = manifest.get("paired_records")
    if isinstance(paired, dict) and isinstance(paired.get("path"), str):
        relative = paired["path"]
        try:
            raw = read_regular_file_bytes(
                evidence / relative,
                label="paired records",
                max_bytes=_MAX_REPORT_BYTES,
            )
            payload = parse_json_bytes(raw, label="paired records")
        except StrictJsonError as exc:
            errors.append(str(exc))
        else:
            digest = f"sha256:{hashlib.sha256(raw).hexdigest()}"
            if paired.get("digest") != digest:
                errors.append("manifest digest does not bind paired records")
            records = payload.get("records") if isinstance(payload, dict) else None
            if not isinstance(records, list) or len(records) != paired.get("count"):
                errors.append("manifest count does not bind paired records")
    return errors


def _signature_verified_report(
    evidence: Path,
) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    manifest, manifest_raw = _load_object_with_bytes(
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
    try:
        checksums = read_regular_file_bytes(
            evidence / "checksums.sha256",
            label="checksums.sha256",
            max_bytes=1024 * 1024,
        )
    except StrictJsonError as exc:
        errors.append(str(exc))
        checksums = b""
    errors.extend(
        integrity.verify_manifest_binds_checksums_payload(manifest, checksums)
    )
    checksum_errors, covered = integrity.verify_checksums(evidence)
    errors.extend(checksum_errors)
    extra_errors, _warnings = integrity.verify_no_extra_files(
        evidence, covered_paths=covered, strict=True
    )
    errors.extend(extra_errors)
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
    report, report_raw = _load_object_with_bytes(
        evidence / "reports/evaluation.report.json",
        label="canonical evaluation report",
        max_bytes=_MAX_REPORT_BYTES,
    )
    if canonical_json_bytes(report) != report_raw:
        raise EvidenceReportError("canonical evaluation report is not canonical JSON")
    return _closed_comparison_report(report), signer, observations


def _number(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceReportError(f"canonical report {field} must be a number")
    result = finite_float(value)
    if result is None:
        raise EvidenceReportError(f"canonical report {field} must be finite")
    return result


def _nonnegative_integer(value: object, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise EvidenceReportError(
            f"canonical report {field} must be a non-negative integer"
        )
    return value


def _validate_paired_binary(
    value: object,
    *,
    record_count: int,
    comparison_value: float,
    uncertainty: dict[str, Any],
) -> None:
    expected_fields = {
        "baseline_pass_subject_fail",
        "baseline_fail_subject_pass",
        "both_pass",
        "both_fail",
        "discordant_pairs",
        "mcnemar_exact_two_sided_p_value",
        "effect_size_pp",
        "effect_size_confidence_interval",
    }
    if not isinstance(value, dict) or set(value) != expected_fields:
        raise EvidenceReportError("canonical report paired_binary is invalid")
    regressions = _nonnegative_integer(
        value["baseline_pass_subject_fail"],
        field="paired_binary.baseline_pass_subject_fail",
    )
    improvements = _nonnegative_integer(
        value["baseline_fail_subject_pass"],
        field="paired_binary.baseline_fail_subject_pass",
    )
    both_pass = _nonnegative_integer(
        value["both_pass"], field="paired_binary.both_pass"
    )
    both_fail = _nonnegative_integer(
        value["both_fail"], field="paired_binary.both_fail"
    )
    discordant = _nonnegative_integer(
        value["discordant_pairs"], field="paired_binary.discordant_pairs"
    )
    if (
        regressions + improvements != discordant
        or regressions + improvements + both_pass + both_fail != record_count
    ):
        raise EvidenceReportError("canonical report paired_binary counts are invalid")
    baseline = [True] * both_pass + [True] * regressions
    subject = [True] * both_pass + [False] * regressions
    baseline += [False] * improvements + [False] * both_fail
    subject += [True] * improvements + [False] * both_fail
    try:
        replayed = paired_exact_match_statistics(baseline, subject)
    except PairedExactMatchError as exc:
        raise EvidenceReportError(
            f"canonical report paired_binary cannot be replayed: {exc}"
        ) from exc
    p_value = _number(
        value["mcnemar_exact_two_sided_p_value"],
        field="paired_binary.mcnemar_exact_two_sided_p_value",
    )
    effect = _number(value["effect_size_pp"], field="paired_binary.effect_size_pp")
    interval = value["effect_size_confidence_interval"]
    expected_interval = replayed.effect_size_confidence_interval
    if (
        not 0.0 <= p_value <= 1.0
        or not math.isclose(
            p_value,
            replayed.mcnemar_exact_two_sided_p_value,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        or not math.isclose(effect, replayed.effect_size_pp, abs_tol=1e-12)
        or not math.isclose(effect, comparison_value, abs_tol=1e-12)
        or not isinstance(interval, dict)
        or set(interval) != {"method", "confidence_level", "lower_pp", "upper_pp"}
        or interval.get("method") != expected_interval.method
        or interval.get("confidence_level") != expected_interval.confidence_level
        or not math.isclose(
            _number(interval.get("lower_pp"), field="paired_binary.interval.lower_pp"),
            expected_interval.lower_pp,
            abs_tol=1e-12,
        )
        or not math.isclose(
            _number(interval.get("upper_pp"), field="paired_binary.interval.upper_pp"),
            expected_interval.upper_pp,
            abs_tol=1e-12,
        )
        or not math.isclose(
            expected_interval.lower_pp,
            _number(uncertainty.get("lower"), field="uncertainty.lower"),
            abs_tol=1e-12,
        )
        or not math.isclose(
            expected_interval.upper_pp,
            _number(uncertainty.get("upper"), field="uncertainty.upper"),
            abs_tol=1e-12,
        )
    ):
        raise EvidenceReportError("canonical report paired_binary values are invalid")


def _validate_sample_qualification(
    value: object,
    *,
    metric: str,
    record_count: int,
    interval_lower: float,
    interval_upper: float,
) -> bool:
    """Replay the closed sample-count and interval-precision qualification."""

    if not isinstance(value, dict) or set(value) != {
        "record_count",
        "interval_width",
        "passed",
    }:
        raise EvidenceReportError("canonical report sample_qualification is invalid")
    count_qualification = value.get("record_count")
    width_qualification = value.get("interval_width")
    if not isinstance(count_qualification, dict) or set(count_qualification) != {
        "minimum",
        "observed",
        "passed",
    }:
        raise EvidenceReportError(
            "canonical report sample_qualification record_count is invalid"
        )
    if not isinstance(width_qualification, dict) or set(width_qualification) != {
        "maximum",
        "observed",
        "unit",
        "passed",
    }:
        raise EvidenceReportError(
            "canonical report sample_qualification interval_width is invalid"
        )
    minimum = _nonnegative_integer(
        count_qualification.get("minimum"),
        field="sample_qualification.record_count.minimum",
    )
    observed_count = _nonnegative_integer(
        count_qualification.get("observed"),
        field="sample_qualification.record_count.observed",
    )
    maximum_width = _number(
        width_qualification.get("maximum"),
        field="sample_qualification.interval_width.maximum",
    )
    observed_width = _number(
        width_qualification.get("observed"),
        field="sample_qualification.interval_width.observed",
    )
    expected_unit = (
        "ratio" if metric == "normalized_nll_per_utf8_byte" else "percentage_points"
    )
    if (
        minimum < 1
        or minimum > 10_000
        or observed_count != record_count
        or maximum_width <= 0.0
        or (expected_unit == "percentage_points" and maximum_width > 200.0)
        or observed_width < 0.0
        or width_qualification.get("unit") != expected_unit
        or not math.isclose(
            observed_width,
            interval_upper - interval_lower,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    ):
        raise EvidenceReportError(
            "canonical report sample_qualification values are invalid"
        )
    count_passed = observed_count >= minimum
    width_passed = observed_width <= maximum_width
    qualified = count_passed and width_passed
    recorded_count_passed = count_qualification.get("passed")
    recorded_width_passed = width_qualification.get("passed")
    recorded_qualified = value.get("passed")
    if (
        not isinstance(recorded_count_passed, bool)
        or recorded_count_passed != count_passed
        or not isinstance(recorded_width_passed, bool)
        or recorded_width_passed != width_passed
        or not isinstance(recorded_qualified, bool)
        or recorded_qualified != qualified
    ):
        raise EvidenceReportError(
            "canonical report sample_qualification verdict is invalid"
        )
    return qualified


def _validate_side_accuracy(
    value: object,
    *,
    metric: str,
    side_means: dict[str, float],
) -> bool:
    """Replay the signed per-side accuracy floor for exact-match reports."""

    if (
        metric != "exact_match"
        or not isinstance(value, dict)
        or set(value)
        != {
            "minimum",
            "baseline",
            "subject",
            "passed",
        }
    ):
        raise EvidenceReportError("canonical report side_accuracy is invalid")
    minimum = _number(value.get("minimum"), field="side_accuracy.minimum")
    if not 0.0 <= minimum <= 1.0:
        raise EvidenceReportError("canonical report side_accuracy minimum is invalid")
    recorded: dict[str, bool] = {}
    for side in ("baseline", "subject"):
        qualification = value.get(side)
        if not isinstance(qualification, dict) or set(qualification) != {
            "observed",
            "passed",
        }:
            raise EvidenceReportError(
                f"canonical report side_accuracy {side} is invalid"
            )
        observed = _number(
            qualification.get("observed"),
            field=f"side_accuracy.{side}.observed",
        )
        expected = side_means[side]
        passed = expected >= minimum
        recorded_passed = qualification.get("passed")
        if (
            not math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-12)
            or not isinstance(recorded_passed, bool)
            or recorded_passed != passed
        ):
            raise EvidenceReportError(
                f"canonical report side_accuracy {side} values are invalid"
            )
        recorded[side] = passed
    qualified = recorded["baseline"] and recorded["subject"]
    recorded_qualified = value.get("passed")
    if not isinstance(recorded_qualified, bool) or recorded_qualified != qualified:
        raise EvidenceReportError("canonical report side_accuracy verdict is invalid")
    return qualified


def _comparison_report_shape(
    report: dict[str, Any],
) -> tuple[str, int, dict[str, float], dict[str, Any], str, float, float]:
    if report.get("format") != COMPARISON_REPORT_FORMAT:
        raise EvidenceReportError(
            f"canonical comparison report format is invalid, expected {COMPARISON_REPORT_FORMAT}"
        )
    expected = {
        "format",
        "comparison_id",
        "metric",
        "record_count",
        "baseline",
        "subject",
        "comparison",
        "uncertainty",
        "policy_digest",
        "verdict",
    }
    metric = report.get("metric")
    if metric == "exact_match":
        expected.add("paired_binary")
    elif metric == "normalized_nll_per_utf8_byte":
        expected.add("derived_measurements")
    else:
        expected.update({"scorer_extension", "scorer_replay"})
    if "sample_qualification" in report:
        expected.add("sample_qualification")
    if "side_accuracy" in report:
        expected.add("side_accuracy")
    if set(report) != expected:
        raise EvidenceReportError("canonical comparison report fields are invalid")
    for field in ("comparison_id", "metric", "policy_digest"):
        if not isinstance(report.get(field), str) or not report[field]:
            raise EvidenceReportError(f"canonical report {field} is invalid")
    metric = cast(str, report["metric"])
    count = report.get("record_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise EvidenceReportError("canonical report record_count is invalid")
    side_means: dict[str, float] = {}
    for side in ("baseline", "subject"):
        value = report.get(side)
        if not isinstance(value, dict) or set(value) != {"mean_score"}:
            raise EvidenceReportError(f"canonical report {side} is invalid")
        side_means[side] = _number(value["mean_score"], field=f"{side}.mean_score")
    comparison = report.get("comparison")
    if not isinstance(comparison, dict):
        raise EvidenceReportError("canonical report comparison is invalid")
    kind = comparison.get("kind")
    expected_comparison_fields = (
        {"kind", "value", "minimum"}
        if kind in {"exact_match_delta_pp", "scorer_extension_delta_pp"}
        else {"kind", "value", "maximum"}
    )
    if (
        kind
        not in {
            "exact_match_delta_pp",
            "normalized_nll_ratio",
            "scorer_extension_delta_pp",
        }
        or set(comparison) != expected_comparison_fields
    ):
        raise EvidenceReportError("canonical report comparison is invalid")
    comparison_value = _number(comparison["value"], field="comparison.value")
    limit_field = (
        "minimum"
        if kind in {"exact_match_delta_pp", "scorer_extension_delta_pp"}
        else "maximum"
    )
    limit = _number(comparison[limit_field], field=f"comparison.{limit_field}")
    expected_kind = {
        "exact_match": "exact_match_delta_pp",
        "normalized_nll_per_utf8_byte": "normalized_nll_ratio",
    }.get(metric)
    if expected_kind is None:
        try:
            binding = decode_scorer_binding(report.get("scorer_extension"))
        except ScorerExtensionError as exc:
            raise EvidenceReportError(str(exc)) from exc
        replay = report.get("scorer_replay")
        if (
            binding.scorer_id != metric
            or not isinstance(replay, dict)
            or set(replay) != {"baseline", "subject"}
        ):
            raise EvidenceReportError("canonical report scorer binding is invalid")
        expected_kind = "scorer_extension_delta_pp"
    if kind != expected_kind:
        raise EvidenceReportError(
            "canonical report metric and comparison kind do not agree"
        )
    if report.get("verdict") not in {"pass", "fail"}:
        raise EvidenceReportError("canonical report verdict is invalid")
    return (
        metric,
        count,
        side_means,
        comparison,
        kind,
        comparison_value,
        limit,
    )


def _comparison_uncertainty(
    report: dict[str, Any], *, metric: str
) -> tuple[dict[str, Any], float, float]:
    uncertainty = report.get("uncertainty")
    if not isinstance(uncertainty, dict):
        raise EvidenceReportError("canonical report uncertainty is invalid")
    if metric == "exact_match":
        if set(uncertainty) != {
            "method",
            "scope",
            "interval_mass",
            "lower",
            "upper",
        }:
            raise EvidenceReportError("canonical report uncertainty is invalid")
        if uncertainty.get("method") != PAIRED_CONFIDENCE_INTERVAL_METHOD:
            raise EvidenceReportError("canonical report uncertainty method is invalid")
        if uncertainty.get("scope") != "paired_binary_outcomes":
            raise EvidenceReportError("canonical report uncertainty scope is invalid")
    else:
        if set(uncertainty) != {
            "method",
            "scope",
            "interval_mass",
            "replicates",
            "lower",
            "upper",
        }:
            raise EvidenceReportError("canonical report uncertainty is invalid")
        if uncertainty.get("method") != "paired_percentile_bootstrap_sha256_v1":
            raise EvidenceReportError("canonical report uncertainty method is invalid")
        if uncertainty.get("scope") != "authenticated_schedule":
            raise EvidenceReportError("canonical report uncertainty scope is invalid")
        if uncertainty.get("replicates") != 2048:
            raise EvidenceReportError(
                "canonical report uncertainty replicates are invalid"
            )
    if uncertainty.get("interval_mass") != 0.95:
        raise EvidenceReportError("canonical report uncertainty mass is invalid")
    lower = _number(uncertainty.get("lower"), field="uncertainty.lower")
    upper = _number(uncertainty.get("upper"), field="uncertainty.upper")
    if lower > upper:
        raise EvidenceReportError("canonical report uncertainty bounds are invalid")
    return uncertainty, lower, upper


def _comparison_acceptance(
    report: dict[str, Any],
    *,
    metric: str,
    count: int,
    side_means: dict[str, float],
    kind: str,
    comparison_value: float,
    limit: float,
    uncertainty: dict[str, Any],
    lower: float,
    upper: float,
) -> bool:
    baseline_mean = side_means["baseline"]
    subject_mean = side_means["subject"]
    if kind in {"exact_match_delta_pp", "scorer_extension_delta_pp"}:
        if not 0.0 <= baseline_mean <= 1.0 or not 0.0 <= subject_mean <= 1.0:
            raise EvidenceReportError(
                "canonical report score means must be between zero and one"
            )
        if not -100.0 <= comparison_value <= 100.0:
            raise EvidenceReportError(
                "canonical report score comparison is out of range"
            )
        if not -100.0 <= limit <= 100.0:
            raise EvidenceReportError(
                "canonical report score policy limit is out of range"
            )
        if not -100.0 <= lower <= upper <= 100.0:
            raise EvidenceReportError(
                "canonical report score uncertainty is out of range"
            )
        expected_value = (subject_mean - baseline_mean) * 100.0
        if not math.isclose(
            comparison_value, expected_value, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise EvidenceReportError(
                "canonical report comparison value does not match the side means"
            )
        if kind == "exact_match_delta_pp":
            _validate_paired_binary(
                report.get("paired_binary"),
                record_count=count,
                comparison_value=comparison_value,
                uncertainty=uncertainty,
            )
            paired = report["paired_binary"]
            for side, discordant in (
                ("baseline", "baseline_pass_subject_fail"),
                ("subject", "baseline_fail_subject_pass"),
            ):
                expected_mean = (paired["both_pass"] + paired[discordant]) / count
                if not math.isclose(
                    side_means[side], expected_mean, rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise EvidenceReportError(
                        "canonical report side means do not match paired outcome counts"
                    )
        passed = lower >= limit
    else:
        if baseline_mean <= 0.0 or subject_mean < 0.0:
            raise EvidenceReportError(
                "canonical report ratio means must be non-negative with a positive baseline"
            )
        if comparison_value < 0.0 or limit <= 0.0 or lower < 0.0:
            raise EvidenceReportError(
                "canonical report ratio comparison and uncertainty are invalid"
            )
        expected_value = subject_mean / baseline_mean
        try:
            validated_derived_measurements(report.get("derived_measurements"))
        except EvidencePackError as exc:
            raise EvidenceReportError(
                f"canonical report derived measurements are invalid: {exc}"
            ) from exc
        passed = upper <= limit
    if not math.isclose(comparison_value, expected_value, rel_tol=1e-12, abs_tol=1e-12):
        raise EvidenceReportError(
            "canonical report comparison value does not match the side means"
        )
    if "sample_qualification" in report:
        sample_passed = _validate_sample_qualification(
            report["sample_qualification"],
            metric=metric,
            record_count=count,
            interval_lower=lower,
            interval_upper=upper,
        )
        passed = passed and sample_passed
    if "side_accuracy" in report:
        accuracy_passed = _validate_side_accuracy(
            report["side_accuracy"], metric=metric, side_means=side_means
        )
        passed = passed and accuracy_passed
    return passed


def _closed_comparison_report(report: dict[str, Any]) -> dict[str, Any]:
    (
        metric,
        count,
        side_means,
        comparison,
        kind,
        comparison_value,
        limit,
    ) = _comparison_report_shape(report)
    uncertainty, lower, upper = _comparison_uncertainty(report, metric=metric)
    passed = _comparison_acceptance(
        report,
        metric=metric,
        count=count,
        side_means=side_means,
        kind=kind,
        comparison_value=comparison_value,
        limit=limit,
        uncertainty=uncertainty,
        lower=lower,
        upper=upper,
    )
    expected_verdict = "pass" if passed else "fail"
    if report["verdict"] != expected_verdict:
        raise EvidenceReportError(
            "canonical report verdict does not match the uncertainty bound and policy limit"
        )
    return report


def _format_number(value: object) -> str:
    return format(_number(value, field="numeric value"), ".8g")


def _native_report_context(
    evidence: Path,
    report: dict[str, Any],
    identities: dict[str, dict[str, Any]],
) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...]]:
    """Project descriptive facts only after the materialized pack is authenticated."""

    def mapping(value: Any) -> dict[str, Any]:
        return value if isinstance(value, dict) else {}

    def text(value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            return "Unavailable in evidence"
        return value[:256] + ("… (preview)" if len(value) > 256 else "")

    request_path = evidence / "request.json"
    request = (
        _load_object_with_bytes(
            request_path, label="normalized request", max_bytes=_MAX_REPORT_BYTES
        )[0]
        if request_path.exists()
        else {}
    )
    comparison = mapping(request.get("comparison"))
    mode = mapping(request.get("execution")).get("mode")
    context = [
        (
            "Workflow",
            {"run": "Runtime execution", "import": "Imported runtime evidence"}.get(
                mode, "Unavailable in evidence"
            )
            if isinstance(mode, str)
            else "Unavailable in evidence",
        ),
        ("Task", text(comparison.get("task"))),
        ("Paired records", f"{report['record_count']:,}"),
    ]
    for side, label in (("baseline", "Baseline"), ("subject", "Candidate")):
        selected = mapping(comparison.get(side))
        context.extend(
            (
                (
                    label + " model ID",
                    text(mapping(selected.get("artifact")).get("model_id")),
                ),
                (
                    label + " provider",
                    text(mapping(selected.get("runtime")).get("provider")),
                ),
            )
        )
    dataset, _ = _load_object_with_bytes(
        evidence / "inputs" / "dataset.json",
        label="dataset identity",
        max_bytes=_MAX_REPORT_BYTES,
    )
    context.append(("Schedule digest", text(dataset.get("digest"))))
    preparation = mapping(comparison.get("dataset"))
    context.extend(
        (
            ("Dataset", text(preparation.get("name") or dataset.get("locator"))),
            ("Dataset split", text(preparation.get("split"))),
        )
    )
    if mode == "run" and preparation:
        context.extend(
            (
                ("Dataset source SHA-256", text(preparation.get("source_sha256"))),
                ("Dataset source format", text(preparation.get("source_format"))),
            )
        )
        for key, label in (
            ("selected_record_count", "Selected records"),
            ("limit", "Selection limit"),
        ):
            value = preparation.get(key)
            context.append(
                (
                    label,
                    f"{value:,}"
                    if type(value) is int and value >= 0
                    else "Not specified",
                )
            )
    baseline = identities["baseline"].get("digest")
    subject = identities["subject"].get("digest")
    changes = (
        "Baseline and candidate have the same authenticated artifact digest."
        if baseline == subject
        else "Baseline and candidate have different authenticated artifact digests. These digests alone do not establish how the candidate was produced.",
    )
    return tuple(context), changes


def _native_policy_summary(
    report: dict[str, Any], checks: tuple[CheckView, ...]
) -> str:
    """Explain the recorded gate without treating a bound failure as degradation."""
    if report["verdict"] == "pass":
        return "The uncertainty interval is within the required range, and the other configured checks passed."
    comparison = report["comparison"]
    value = comparison["value"]
    if not checks[0].passed:
        if comparison["kind"] == "exact_match_delta_pp":
            minimum = comparison["minimum"]
            if minimum <= value < 0:
                return (
                    "The observed loss was within the allowance, but a loss greater than "
                    + number(-minimum)
                    + " percentage points could not be ruled out."
                )
            if minimum <= 0 <= value:
                return "The observed score did not decline, but a loss beyond the policy allowance could not be ruled out."
            if value < minimum <= 0:
                return "The observed loss exceeded the policy allowance."
            return "The comparison did not establish the improvement required by the policy."
        if comparison["kind"] == "normalized_nll_ratio":
            return (
                "The observed candidate-to-baseline NLL ratio was within the limit, but its uncertainty interval extended beyond it."
                if value <= comparison["maximum"]
                else "The observed candidate-to-baseline NLL ratio exceeded the policy limit."
            )
        return (
            "The comparison did not establish the score change required by the policy."
        )
    explanations = {
        "Record count": "There were too few paired records to meet the policy requirement.",
        "Interval width": "The uncertainty interval was wider than the policy permits.",
        "Baseline accuracy": "The baseline accuracy was below the required minimum.",
        "Candidate accuracy": "The candidate accuracy was below the required minimum.",
    }
    return next(
        explanations[check.name] for check in checks[1:] if check.passed is False
    )


def _report_view(
    report: dict[str, Any],
    *,
    evidence_signer: str,
    observations: list[dict[str, Any]],
    subjects: tuple[tuple[str, str], ...] = (),
    context: tuple[tuple[str, str], ...] = (),
    changes: tuple[str, ...] = (),
) -> ReportView:
    """Explain validated canonical facts without creating acceptance authority."""
    comparison = report["comparison"]
    uncertainty = report["uncertainty"]
    kind = comparison["kind"]
    exact = kind == "exact_match_delta_pp"
    ratio = kind == "normalized_nll_ratio"
    checks = tuple(CheckView(**check) for check in core_policy_checks(report))
    summary = _native_policy_summary(report, checks)
    label = (
        "Paired 95% confidence interval"
        if uncertainty["scope"] == "paired_binary_outcomes"
        else "95% finite-schedule resampling interval"
    )
    unit = "ratio" if ratio else "pp"
    names = {
        "exact_match": "Exact-match accuracy",
        "normalized_nll_per_utf8_byte": "Normalized negative log-likelihood",
    }
    notes = [
        "Lower scores are better; the change is the candidate-to-baseline ratio."
        if ratio
        else "Higher scores are better; the change is candidate minus baseline in percentage points.",
        "The policy tests the interval bound, not just the observed change.",
    ]
    if "sample_qualification" not in report:
        notes.append(
            "This policy does not specify a minimum sample count or interval-width requirement."
        )
    if exact and "side_accuracy" not in report:
        notes.append("This policy does not specify an absolute accuracy floor.")
    details: list[tuple[str, Any]] = []
    if "paired_binary" in report:
        details.append(("Paired outcome analysis", report["paired_binary"]))
    if "derived_measurements" in report:
        details.append(
            ("Derived likelihood interpretation", report["derived_measurements"])
        )
        measurement = report["derived_measurements"]["perplexity_ratio"]
        if measurement["status"] == "available":
            notes.extend(
                (
                    "Baseline perplexity: "
                    + number(
                        measurement["baseline_perplexity"],
                        distinct_from=measurement["subject_perplexity"],
                    )
                    + ".",
                    "Candidate perplexity: "
                    + number(
                        measurement["subject_perplexity"],
                        distinct_from=measurement["baseline_perplexity"],
                    )
                    + ".",
                    "Perplexity ratio: "
                    + number(measurement["ratio"], distinct_from=1)
                    + ". These derived values do not affect acceptance.",
                )
            )
        else:
            notes.append(
                "Perplexity interpretation unavailable: "
                + measurement["reason"].replace("_", " ")
                + ". Acceptance uses normalized NLL per expected UTF-8 byte."
            )
    if observations:
        details.append(("Authenticated observations", observations))
        notes.append(
            "Authenticated observations are supplementary; the paired metric and policy remain the complete acceptance calculation."
        )
    scores = ScoreView(
        "accuracy" if exact else "loss" if ratio else "score",
        report["baseline"]["mean_score"],
        report["subject"]["mean_score"],
        "lower" if ratio else "higher",
    )
    accuracy = report.get("side_accuracy")
    baseline, candidate = scores.labels(
        "nats / byte" if ratio else "score",
        percentage=exact,
        limits=(accuracy["minimum"],) if accuracy else (),
    )
    paired = report.get("paired_binary") if exact else None
    baseline_matches = (
        paired["both_pass"] + paired["baseline_pass_subject_fail"] if paired else None
    )
    subject_matches = (
        paired["both_pass"] + paired["baseline_fail_subject_pass"] if paired else None
    )
    basis: tuple[str, ...]
    if exact:
        assert paired is not None
        basis = (
            f"Baseline and candidate are paired on the same {report['record_count']:,} cases. Newcombe hybrid score uses their paired match outcomes to form a nominal 95% confidence interval for the accuracy change.",
            f"Both matched: {paired['both_pass']:,}; baseline only: {paired['baseline_pass_subject_fail']:,}; candidate only: {paired['baseline_fail_subject_pass']:,}; neither matched: {paired['both_fail']:,}.",
            "Change is candidate accuracy minus baseline accuracy in percentage points, not relative percent change. The 95% confidence level describes the interval method, not the share of correct answers.",
            "This exact-match method uses a fixed 95% confidence level; the allowed-loss threshold is a separate policy choice. Under suitable sampling and independent-pair assumptions, the method aims for intervals to cover the underlying accuracy difference in about 95% of repeated studies. This is not the probability that the candidate exceeds the allowed loss, and these cases are not automatically representative of production.",
        )
    else:
        basis = (
            f"The declared percentile method resamples the same {report['record_count']:,} paired records with replacement, keeping each baseline and candidate result together. Its retained resampling count is {uncertainty['replicates']:,}.",
            "The interval covers the central 95% of the paired resampling distribution for the candidate-to-baseline mean NLL ratio. Each side's NLL uses nats per expected UTF-8 byte."
            if ratio
            else "The interval covers the central 95% of the paired resampling distribution for candidate-minus-baseline mean score change, in the displayed change units.",
            "This describes resampling of the fixed recorded schedule; it is not a population confidence interval or a claim that the sample represents production traffic.",
        )
    from invarlock.report_presentation import MatchChanges

    metric = MetricView(
        match_changes=MatchChanges(
            paired["baseline_pass_subject_fail"],
            paired["baseline_fail_subject_pass"],
            both_matched=paired["both_pass"],
            both_missed=paired["both_fail"],
        )
        if paired
        else None,
        quality_floor="configured"
        if report.get("side_accuracy") is not None
        else "absent",
        evidence_source="reports/evaluation.report.json#",
        name=names.get(report["metric"], report["metric"]),
        scores=scores,
        scope="All paired records",
        decision=report["verdict"],
        baseline=baseline,
        candidate=candidate,
        change=number(
            comparison["value"], signed=not ratio, distinct_from=1 if ratio else None
        )
        + " "
        + unit,
        count=f"{report['record_count']:,}",
        baseline_detail=f"{baseline_matches:,} of {report['record_count']:,} matched"
        if baseline_matches is not None
        else "",
        candidate_detail=f"{subject_matches:,} of {report['record_count']:,} matched"
        if subject_matches is not None
        else "",
        explanation=summary,
        checks=checks,
        interval=IntervalView(
            lower=uncertainty["lower"],
            upper=uncertainty["upper"],
            estimate=comparison["value"],
            threshold=comparison["maximum" if ratio else "minimum"],
            label=label,
            unit=unit,
            threshold_direction="maximum" if ratio else "minimum",
            neutral=1.0 if ratio else 0.0,
            method="Newcombe hybrid score" if exact else "Paired percentile resampling",
            basis=basis,
        ),
        notes=tuple(notes),
    )
    summary += (
        f" The candidate matched the expected answer in {subject_matches:,} of {metric.count} cases, "
        f"compared with {baseline_matches:,} for the baseline. "
        f"Accuracy changed from {metric.baseline} to {metric.candidate}, a change of {metric.change}."
        if exact
        else (
            f" Across {metric.count} paired records, the candidate scored {metric.candidate}, "
            f"compared with {metric.baseline} for the baseline, "
            + (
                f"a candidate-to-baseline ratio of {number(comparison['value'], distinct_from=1)}."
                if ratio
                else f"a change of {metric.change}."
            )
        )
    )
    explanations = [
        (
            "Retained population",
            f"{report['record_count']} paired records. Attempted or excluded records outside the authenticated schedule are unknown.",
        )
    ]
    if paired:
        explanations.append(("Paired outcomes", basis[1]))
    for observation in observations:
        payload = observation["payload"]
        scalar = [
            (k, v)
            for k, v in payload.items()
            if isinstance(v, (str, int, float, bool)) or v is None
        ]
        explanations.append(
            (
                f"Observation {observation['observation_id']} ({observation['kind']}, {observation['scope']})",
                "; ".join(f"{k}: {v}" for k, v in scalar)
                + ". Bound supplementary observation, not an acceptance requirement. Structured fields and complete bindings remain in technical details.",
            )
        )
    return ReportView(
        explanations=tuple(explanations),
        title="InvarLock comparison report",
        family="Runtime evaluation evidence",
        decision=report["verdict"],
        summary=summary,
        metrics=(metric,),
        assurance=(
            (
                "Bundle integrity",
                "Inventory, checksums and embedded evidence signature verified.",
            ),
            ("Recorded policy result", "Read from the authenticated canonical report."),
            (
                "Independent recipient acceptance",
                "Not performed by report. An embedded signer is not a recipient-owned trust anchor.",
            ),
        ),
        identity=(
            ("Comparison", report["comparison_id"]),
            ("Metric", report["metric"]),
            ("Policy", report["policy_digest"]),
            ("Evidence signer", evidence_signer),
        ),
        subjects=subjects,
        context=context,
        changes=changes,
        next_steps=(
            "Review the decision checks and their requirements.",
            "Run invarlock verify with your independently supplied trust profile and receipt destination to create the signed acceptance or rejection receipt.",
            "Keep this report alongside the original immutable evidence and the separate verification receipt.",
        ),
        limitations=(
            "This report summarizes the evidence bundle. Rendering checks its integrity and embedded signature; independent acceptance requires verification with your own trust inputs.",
            "Results apply to the recorded cases, metric and policy. A pass does not establish general model quality, safety or representative production performance.",
            "The interval describes paired binary outcomes under its stated method. Population interpretation requires an appropriate sampling design."
            if exact
            else "The resampling interval describes stability on the authenticated schedule, not population uncertainty or representativeness.",
        ),
        details=tuple(details),
        technical=report,
        technical_note=(
            "The exact two-sided McNemar p-value is positive. Very small values can round to 0.0. "
            "The accuracy change check uses the lower bound of the paired interval."
            if paired and paired["mcnemar_exact_two_sided_p_value"] == 0
            else ""
        ),
    )


def _render_markdown(
    report: dict[str, Any],
    *,
    explain: bool,
    evidence_signer: str,
    observations: list[dict[str, Any]],
) -> str:
    return render_report_markdown(
        _report_view(
            report, evidence_signer=evidence_signer, observations=observations
        ),
        include_details=explain,
    )


def _render_html(
    report: dict[str, Any],
    *,
    explain: bool,
    evidence_signer: str,
    observations: list[dict[str, Any]],
) -> str:
    del explain  # Every HTML report includes collapsible technical details.
    return render_report_html(
        _report_view(report, evidence_signer=evidence_signer, observations=observations)
    )


def _native_insights(
    root: Path,
    view: ReportView,
    report: dict[str, Any],
    observations: list[dict[str, Any]],
) -> ReportView:
    """Use only fixed members of the authenticated, materialized snapshot."""
    from invarlock.report_analysis import precision_hint
    from invarlock.report_cases import _literal_cases
    from invarlock.report_insights import evidence_gaps, review_cases, scored_case
    from invarlock.report_outputs import compare_outputs
    from invarlock.report_resources import observed_resources

    def records(path: str) -> dict[str, dict[str, Any]]:
        data, _ = _load_object_with_bytes(
            root / path, label="case records", max_bytes=_MAX_REPORT_BYTES
        )
        items = data["records"]
        if not isinstance(items, list) or len(items) != report["record_count"]:
            raise ValueError("inconsistent record count")
        by_id = {
            r["record_id"]: r
            for r in items
            if isinstance(r, dict) and isinstance(r.get("record_id"), str)
        }
        if len(by_id) != len(items):
            raise ValueError("case identity unavailable")
        return by_id

    metric = view.metrics[0]
    sample = report.get("sample_qualification")
    guidance: tuple[str, ...] = ()
    if sample:
        width = sample["interval_width"]
        guidance = evidence_gaps(
            report["record_count"],
            sample["record_count"]["minimum"],
            0,
            width=width["observed"],
            maximum=width["maximum"],
            unit=width["unit"].replace("_", " "),
        )
    try:
        pairs = records("records/paired-records.json")
        rows = [
            scored_case(
                k,
                finite_float(r["baseline"]["score"]),
                finite_float(r["subject"]["score"]),
                report["metric"] != "normalized_nll_per_utf8_byte",
            )
            for k, r in pairs.items()
        ]
        notes: tuple[str, ...] = ("Recorded scores from records/paired-records.json.",)
        outputs = {}
        highlight = ""
        if metric.match_changes:
            schedule = records("schedule/runtime-behavioral-schedule.json")
            before, after = (
                records(f"providers/{side}/runtime-scoring.observation.json")
                for side in ("baseline", "subject")
            )
            text = {}
            for k, pair in pairs.items():
                target = schedule[k]["expected_output"]
                a, b = before[k]["output_text"], after[k]["output_text"]
                if (
                    not all(isinstance(v, str) for v in (a, b, target))
                    or not pair["input_sha256"]
                    == schedule[k]["input_sha256"]
                    == before[k]["input_sha256"]
                    == after[k]["input_sha256"]
                    or (pair["baseline"]["score"], pair["subject"]["score"])
                    != (int(a == target), int(b == target))
                ):
                    raise ValueError("unreconciled case")
                text[k] = (target, a, b)
            rows, notes, highlight = _literal_cases(text, metric.match_changes)
            outputs = compare_outputs({k: (a, b) for k, (_, a, b) in text.items()})
            if (
                sum(r.outcome == "Lost" for r in rows) != metric.match_changes.lost
                or sum(r.outcome == "Gained" for r in rows)
                != metric.match_changes.gained
                or sum(r.outcome == "Both matched" for r in rows)
                != metric.match_changes.both_matched
            ):
                raise ValueError("unreconciled tally")
        if (
            sample
            and report["metric"] == "exact_match"
            and all(row.delta is not None for row in rows)
        ):
            hint = precision_hint(
                len(rows),
                width["observed"],
                width["maximum"],
                minimum=sample["record_count"]["minimum"],
            )
            if hint:
                guidance += (hint,)
        cases = review_cases(
            rows,
            notes=notes,
            highlight=highlight,
            outputs=outputs,
            unit="match"
            if metric.match_changes
            else "nats/byte"
            if report["metric"] == "normalized_nll_per_utf8_byte"
            else "score",
        )
    except (ValueError, KeyError, TypeError, EvidenceReportError):
        cases = None
        guidance += (
            "Case detail unavailable. Check the original paired records with the independent verifier.",
        )
    return replace(
        view,
        metrics=(replace(metric, cases=cases, guidance=guidance),),
        resources=observed_resources(observations),
    )


def _render_native_evidence(evidence_path: Path) -> tuple[ReportView, str]:
    view, digest, _ = _native_snapshot(evidence_path, compare=False)
    return view, digest


def _native_snapshot(
    evidence_path: Path, *, compare: bool
) -> tuple[ReportView, str, Trace | None]:
    """Derive any comparison from the same authenticated, stable snapshot."""
    trace = None
    evidence = Path(evidence_path)
    snapshot, capture_errors = PackSnapshot.capture(
        evidence, validate_structural_json=False
    )
    if snapshot is None:
        raise EvidenceReportError("; ".join(capture_errors))
    try:
        with snapshot.files.materialized() as snapshot_root:
            report, evidence_signer, observations = _signature_verified_report(
                snapshot_root
            )
            subjects = []
            identities = {}
            for role, label in (
                ("baseline", "Baseline artifact"),
                ("subject", "Candidate artifact"),
            ):
                identity, _ = _load_object_with_bytes(
                    snapshot_root / "inputs" / f"{role}.json",
                    label=f"{role} identity",
                    max_bytes=_MAX_REPORT_BYTES,
                )
                identities[role] = identity
                locator = identity.get("locator")
                display = (
                    locator
                    if isinstance(locator, str) and locator
                    else str(identity["digest"])
                )
                subjects.append((label, display))
            context, changes = _native_report_context(snapshot_root, report, identities)
            view = _report_view(
                report,
                evidence_signer=evidence_signer,
                observations=observations,
                subjects=tuple(subjects),
                context=context,
                changes=changes,
            )
            view = _native_insights(snapshot_root, view, report, observations)
            if compare:
                from invarlock.report_trajectory import native_trace

                trace = native_trace(snapshot_root, view)
            materialized_errors = snapshot.files.materialized_stability_errors(
                snapshot_root
            )
    except RuntimeError as exc:
        raise EvidenceReportError(str(exc)) from exc
    stability_errors = [*materialized_errors, *snapshot.stability_errors()]
    if stability_errors:
        raise EvidenceReportError("; ".join(stability_errors))
    manifest_entry = snapshot.files.entry("manifest.json")
    if manifest_entry is None:  # pragma: no cover - capture contract owns inventory
        raise EvidenceReportError("evidence manifest snapshot is unavailable")
    return view, "sha256:" + manifest_entry.sha256, trace


def _render_junit(view: ReportView) -> bytes:
    suite = Element(
        "testsuite",
        name="InvarLock recorded policy checks",
        tests=str(len(view.metrics)),
        failures=str(sum(m.decision in {"fail", "regression"} for m in view.metrics)),
        errors=str(sum(m.decision == "insufficient_evidence" for m in view.metrics)),
    )
    for metric in view.metrics:
        case = SubElement(
            suite,
            "testcase",
            name=xml_text(metric.name),
            classname=xml_text(metric.scope),
        )
        if metric.decision != "pass":
            SubElement(
                case,
                "error" if metric.decision == "insufficient_evidence" else "failure",
                message=xml_text(metric.explanation),
            )
    return cast(bytes, tostring(suite, encoding="utf-8", xml_declaration=True))


def render_evidence(
    evidence_path: Path,
    *,
    html_path: Path | None = None,
    explain: bool = False,
    markdown_path: Path | None = None,
    junit_path: Path | None = None,
    insights_path: Path | None = None,
    case_ids: tuple[str, ...] = (),
    compare_with: Path | None = None,
) -> EvidenceReportV2:
    """Render either evidence family without replay or implicit receipt discovery."""
    from invarlock.captured_contracts import sha
    from invarlock.captured_reporting import (
        CapturedReportError,
        _load,
        _view,
        is_captured_manifest,
    )

    evidence = Path(evidence_path)
    if not evidence.is_dir() or evidence.is_symlink():
        raise EvidenceReportError("evidence must be a real directory")
    from invarlock.evidence_sets.contracts import is_evidence_set

    previous = Path(compare_with) if compare_with is not None else None
    if previous is not None and (not previous.is_dir() or previous.is_symlink()):
        raise EvidenceReportError("Earlier evidence must be a real directory.")
    if is_evidence_set(evidence):
        if previous is not None:
            raise EvidenceReportError("--compare-with does not accept evidence sets.")
        from invarlock.evidence_sets.reporting import render_evidence_set

        return render_evidence_set(
            evidence,
            html_path=html_path,
            markdown_path=markdown_path,
            junit_path=junit_path,
            insights_path=insights_path,
            explain=explain,
            case_ids=case_ids,
        )

    from invarlock.judge_measurements.reporting import (
        is_judge_evidence,
        render_judge_evidence,
    )

    if is_judge_evidence(evidence):
        if previous is not None:
            raise EvidenceReportError("--compare-with does not accept judge packs.")
        return render_judge_evidence(
            evidence,
            html_path=html_path,
            markdown_path=markdown_path,
            junit_path=junit_path,
            insights_path=insights_path,
            explain=explain,
            case_ids=case_ids,
        )
    try:
        captured = is_captured_manifest(evidence)
    except CapturedReportError as exc:
        raise EvidenceReportError(
            f"evidence manifest schema failed: {exc}", exit_code=exc.exit_code
        ) from exc
    requested = _requested_report_outputs(
        html=html_path, markdown=markdown_path, junit=junit_path, insights=insights_path
    )
    kind = "captured" if captured else "runtime"
    bound_digest = None
    try:
        validate_report_destinations(requested, evidence=evidence)
        comparison = None
        if previous is not None:
            validate_report_destinations(requested, evidence=previous)
            if is_captured_manifest(previous) != captured:
                raise ValueError("Comparison requires the same evidence family.")
        if captured:
            manifest, values, signer, _ = _load(evidence)
            view = _view(manifest, values, signer)
            manifest_digest = sha(canonical_json_bytes(manifest))
            if previous is not None:
                from invarlock.report_comparisons import evidence_comparison
                from invarlock.report_trajectory import compare_captured

                prior, prior_values, prior_signer, _ = _load(previous)
                earlier = _view(prior, prior_values, prior_signer)
                comparison = evidence_comparison(
                    compare_captured(earlier, view, prior_values, values),
                    sha(canonical_json_bytes(prior)),
                )
        elif previous is not None:
            from invarlock.report_comparisons import evidence_comparison
            from invarlock.report_trajectory import compare_traces

            view, manifest_digest, current = _native_snapshot(evidence, compare=True)
            _, previous_digest, previous_trace = _native_snapshot(
                previous, compare=True
            )
            assert previous_trace and current
            comparison = evidence_comparison(
                compare_traces(previous_trace, current), previous_digest
            )
        else:
            view, manifest_digest = _render_native_evidence(evidence)
        view = bind_report(view, manifest_digest, case_ids, comparison)
        bound_digest = manifest_digest
        text = render_report_markdown(view, include_details=explain)
        written = _publish_report_view(
            requested,
            evidence=evidence,
            view=view,
            text=text,
            html=render_report_html,
            junit=lambda: _render_junit(view),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise EvidenceReportError._from_render_failure(
            exc,
            format_version=_REPORT_FORMAT,
            kind=kind,
            requested=requested,
            manifest_digest=bound_digest,
        ) from exc
    return EvidenceReportV2(
        text=text,
        _terminal_view=view,
        kind=kind,
        pack_manifest_digest=manifest_digest,
        requested_outputs=requested,
        written_outputs=written,
    )


__all__ = [
    "EvidenceReportV2",
    "EvidenceReportError",
    "render_evidence",
]
