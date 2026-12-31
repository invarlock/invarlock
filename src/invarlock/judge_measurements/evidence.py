"""Publish and replay retained judge evidence without conferring acceptance."""

from __future__ import annotations

import base64
import hashlib
import tempfile
from dataclasses import dataclass
from functools import cached_property
from io import BytesIO
from pathlib import Path
from typing import Any, Final, cast

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from jsonschema import Draft202012Validator

from invarlock.captured_contracts import secure_directory
from invarlock.evaluation_record_contracts.contracts import (
    MAX_INPUT_BYTES,
    _canonical_chunks,
)
from invarlock.evaluation_records.cases import case_set_digest
from invarlock.evaluation_records.identity import evaluated_subject_digest
from invarlock.evaluation_records.io import run_digest
from invarlock.evidence_pack_integrity import public_key_fingerprint
from invarlock.evidence_pack_json import parse_json_bytes, read_regular_file_bytes
from invarlock.filesystem.atomic_directory import publish_directory_no_replace
from invarlock.filesystem.atomic_file import write_file_no_replace
from invarlock.judge_evidence_types import JudgeEvidenceBindings, JudgeEvidenceEnvelope
from invarlock.judge_measurement_types import (
    JudgeAnalysisPolicyDocument,
    JudgeMeasurementPlan,
    JudgeMeasurements,
)
from invarlock.judge_measurements._plan_contract import _PlanSnapshot
from invarlock.judge_measurements.analysis import (
    ANALYSIS_POLICY_MAX_BYTES,
    JudgeAnalysisResult,
    _analyze_validated,
    _decode_analysis_policy,
)
from invarlock.judge_measurements.contracts import (
    MEASUREMENTS_MAX_BYTES,
    PLAN_MAX_BYTES,
    _validate_measurements,
    canonical_payload,
)
from invarlock.judge_measurements.native_capture import (
    NATIVE_CAPTURE_MAX_BYTES,
    NATIVE_RUN_SOURCE,
    validate_native_capture,
)
from invarlock.public_contracts import load_judge_measurement_evidence_schema

DECISION_SCOPE: Final = "bounded-judge-fixed-benchmark-v1"
EVIDENCE_FORMAT: Final = "invarlock/judge-measurement-evidence-v1"
ARTIFACT_FILENAMES = (
    "plan.json",
    "measurements.json",
    "baseline_run.json",
    "subject_run.json",
    "case_set.json",
    "analysis_policy.json",
    "analysis_result.json",
)
_MAX_ENVELOPE_BYTES = 64 * 1024
ANALYSIS_RESULT_MAX_BYTES = 1024 * 1024
ARTIFACT_BYTE_LIMITS = {
    "plan.json": PLAN_MAX_BYTES,
    "measurements.json": MEASUREMENTS_MAX_BYTES,
    "baseline_run.json": MAX_INPUT_BYTES,
    "subject_run.json": MAX_INPUT_BYTES,
    "case_set.json": MAX_INPUT_BYTES,
    "analysis_policy.json": ANALYSIS_POLICY_MAX_BYTES,
    "analysis_result.json": ANALYSIS_RESULT_MAX_BYTES,
    "envelope.json": _MAX_ENVELOPE_BYTES,
    "native_capture.json": NATIVE_CAPTURE_MAX_BYTES,
}


class JudgeEvidenceError(ValueError):
    """Retained measurement evidence could not be safely replayed or published."""


@dataclass(frozen=True)
class JudgeEvidencePublication:
    path: Path
    envelope: JudgeEvidenceEnvelope
    analysis_result: JudgeAnalysisResult


def object_sha256(value: object) -> str:
    return hashlib.sha256(canonical_payload(value)).hexdigest()


def signed_envelope_bytes(envelope: JudgeEvidenceEnvelope) -> bytes:
    """Domain-separate the exact envelope statement from other signed formats."""
    statement = {key: value for key, value in envelope.items() if key != "signature"}
    return EVIDENCE_FORMAT.encode("ascii") + b"\0" + canonical_payload(statement)


def read_object(path: Path, *, maximum: int | None = None) -> dict[str, Any]:
    if maximum is None:
        maximum = ARTIFACT_BYTE_LIMITS.get(path.name, MAX_INPUT_BYTES)
    value = parse_json_bytes(
        read_regular_file_bytes(path, label=path.name, max_bytes=maximum),
        label=path.name,
    )
    if not isinstance(value, dict):
        raise JudgeEvidenceError(f"{path.name} must contain a JSON object")
    return cast(dict[str, Any], value)


def _validate_envelope(envelope: JudgeEvidenceEnvelope) -> None:
    error = next(
        Draft202012Validator(load_judge_measurement_evidence_schema()).iter_errors(
            envelope
        ),
        None,
    )
    if error is not None:
        raise JudgeEvidenceError(
            f"judge evidence envelope is invalid: {error.message[:240]}"
        )


def load_judge_evidence_envelope(path: Path) -> JudgeEvidenceEnvelope:
    """Read only the small, closed envelope before authorizing expensive replay."""
    root = Path(path).absolute()
    with secure_directory(root):
        envelope = cast(JudgeEvidenceEnvelope, read_object(root / "envelope.json"))
    _validate_envelope(envelope)
    return envelope


def _private_key(value: Path | Ed25519PrivateKey) -> Ed25519PrivateKey:
    if isinstance(value, Ed25519PrivateKey):
        return value
    path = Path(value).absolute()
    with secure_directory(path.parent):
        payload = read_regular_file_bytes(
            path, label="judge evidence signing key", max_bytes=65536
        )
    key = serialization.load_pem_private_key(payload, password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise JudgeEvidenceError("judge evidence signing key must be Ed25519")
    return key


def _validate_native_artifacts(artifacts: dict[str, dict[str, Any]]) -> None:
    capture = artifacts.get("native_capture.json")
    native = any(
        isinstance(source := artifacts[f"{side}_run.json"].get("source"), dict)
        and source.get("name") == NATIVE_RUN_SOURCE
        for side in ("baseline", "subject")
    )
    if capture is None:
        if native:
            raise JudgeEvidenceError(
                "native judge answers require their original capture"
            )
        return
    baseline, subject = validate_native_capture(capture)
    for name, expected in (
        ("baseline_run.json", baseline),
        ("subject_run.json", subject),
    ):
        if canonical_payload(artifacts[name]) != canonical_payload(expected):
            raise JudgeEvidenceError(
                "native capture differs from the frozen judge answers"
            )
    from invarlock.judge_measurements.native_recipe import finalize_native_plan

    plan, policy = finalize_native_plan(capture["recipe"], baseline, subject)
    if canonical_payload(plan) != canonical_payload(artifacts["plan.json"]):
        raise JudgeEvidenceError("native judge plan differs from the captured recipe")
    if canonical_payload(policy) != canonical_payload(
        artifacts["analysis_policy.json"]
    ):
        raise JudgeEvidenceError(
            "native judge analysis policy differs from the captured recipe"
        )


class _ReplaySnapshot:
    """One privately owned set of inputs, never shared with another operation."""

    def __init__(
        self, artifacts: dict[str, dict[str, Any]], *, output: BytesIO | None = None
    ) -> None:
        self.artifacts = artifacts
        self.plan = _PlanSnapshot(cast(JudgeMeasurementPlan, artifacts["plan.json"]))
        self.measurements = cast(JudgeMeasurements, artifacts["measurements.json"])
        self.output = output

    @cached_property
    def measurements_sha256(self) -> str:
        # Verification needs only the digest. Publication also retains the exact
        # file bytes, after replay has released the decoded source shards.
        digest = hashlib.sha256()
        limit = ARTIFACT_BYTE_LIMITS["measurements.json"]
        for chunk in _canonical_chunks(self.measurements, newline=False):
            digest.update(chunk)
            if self.output is not None:
                if self.output.tell() + len(chunk) + 1 > limit:
                    raise JudgeEvidenceError(
                        f"measurements.json exceeds the {limit}-byte size limit"
                    )
                self.output.write(chunk)
        if self.output is not None:
            self.output.write(b"\n")
        return digest.hexdigest()

    def analyze(self) -> JudgeAnalysisResult:
        _validate_native_artifacts(self.artifacts)
        policy = _decode_analysis_policy(
            cast(JudgeAnalysisPolicyDocument, self.artifacts["analysis_policy.json"]),
            self.plan,
        )
        _validate_measurements(
            self.measurements,
            self.plan,
            baseline_run=self.artifacts["baseline_run.json"],
            subject_run=self.artifacts["subject_run.json"],
        )
        return _analyze_validated(
            self.plan.value,
            self.measurements,
            policy,
            measurements_sha256=self.measurements_sha256,
        )


def _bindings(snapshot: _ReplaySnapshot) -> JudgeEvidenceBindings:
    artifacts = snapshot.artifacts
    bindings: JudgeEvidenceBindings = {
        "baseline_run_sha256": run_digest(artifacts["baseline_run.json"]),
        "subject_run_sha256": run_digest(artifacts["subject_run.json"]),
        "case_set_sha256": case_set_digest(artifacts["case_set.json"]),
        "plan_sha256": snapshot.plan.sha256,
        "measurements_sha256": snapshot.measurements_sha256,
        "analysis_policy_sha256": object_sha256(artifacts["analysis_policy.json"]),
        "analysis_result_sha256": object_sha256(artifacts["analysis_result.json"]),
    }
    if "native_capture.json" in artifacts:
        bindings["native_capture_sha256"] = object_sha256(
            artifacts["native_capture.json"]
        )
    return bindings


def publish_judge_evidence(
    output: Path,
    *,
    plan: JudgeMeasurementPlan,
    measurements: JudgeMeasurements,
    baseline_run: dict[str, Any],
    subject_run: dict[str, Any],
    analysis_policy: JudgeAnalysisPolicyDocument,
    signing_key: Path | Ed25519PrivateKey | None = None,
    signer_identity: str | None = None,
    native_capture: dict[str, Any] | None = None,
) -> JudgeEvidencePublication:
    """Replay before atomically publishing a new, immutable evidence directory.

    An unsigned envelope remains useful for inspection but cannot satisfy the
    separate recipient verifier. This operation does not create recipient trust.
    """
    if (signing_key is None) != (signer_identity is None):
        raise JudgeEvidenceError(
            "signing_key and signer_identity must be supplied together"
        )
    artifacts = cast(
        dict[str, dict[str, Any]],
        parse_json_bytes(
            canonical_payload(
                {
                    **(
                        {"native_capture.json": native_capture}
                        if native_capture is not None
                        else {}
                    ),
                    "plan.json": plan,
                    "measurements.json": measurements,
                    "baseline_run.json": baseline_run,
                    "subject_run.json": subject_run,
                    "analysis_policy.json": analysis_policy,
                }
            ),
            label="judge evidence artifacts",
        ),
    )
    return _publish_snapshot(
        output, artifacts, signing_key=signing_key, signer_identity=signer_identity
    )


def _publish_snapshot(
    output: Path,
    artifacts: dict[str, dict[str, Any]],
    *,
    signing_key: Path | Ed25519PrivateKey | None,
    signer_identity: str | None,
) -> JudgeEvidencePublication:
    """Validate and publish a privately owned snapshot of strict JSON inputs."""
    encoded = BytesIO()
    snapshot = _ReplaySnapshot(artifacts, output=encoded)
    result = snapshot.analyze()
    artifacts["case_set.json"] = {
        "format": "invarlock/evaluation-case-set-v1",
        "cases": [
            {key: record[key] for key in ("id", "input", "expected", "metadata")}
            for record in artifacts["baseline_run.json"]["records"]
        ],
    }
    artifacts["analysis_result.json"] = result.to_dict()
    envelope: JudgeEvidenceEnvelope = {
        "format": EVIDENCE_FORMAT,
        "decision_scope": DECISION_SCOPE,
        "intended_subject": evaluated_subject_digest(artifacts["subject_run.json"]),
        "bindings": _bindings(snapshot),
        "signature_algorithm": "ed25519",
        "signer": None,
        "signature": None,
    }
    if signing_key is not None:
        key = _private_key(signing_key)
        public_key = key.public_key()
        envelope["signer"] = {
            "identity": cast(str, signer_identity),
            "public_key_sha256": public_key_fingerprint(public_key),
            "public_key": base64.b64encode(public_key.public_bytes_raw()).decode(
                "ascii"
            ),
        }
        envelope["signature"] = base64.b64encode(
            key.sign(signed_envelope_bytes(envelope))
        ).decode("ascii")
    _validate_envelope(envelope)
    destination = Path(output).absolute()
    with secure_directory(destination.parent, create=True):
        with tempfile.TemporaryDirectory(
            prefix=".judge-evidence-", dir=destination.parent
        ) as stage_name:
            stage = Path(stage_name)
            for name, artifact in artifacts.items():
                payload = (
                    encoded.getvalue()
                    if name == "measurements.json"
                    else canonical_payload(artifact) + b"\n"
                )
                if len(payload) > ARTIFACT_BYTE_LIMITS[name]:
                    raise JudgeEvidenceError(
                        f"{name} exceeds the {ARTIFACT_BYTE_LIMITS[name]}-byte size limit"
                    )
                write_file_no_replace(
                    stage / name,
                    payload,
                    create_parents=False,
                )
            write_file_no_replace(
                stage / "envelope.json",
                canonical_payload(envelope) + b"\n",
                create_parents=False,
            )
            publish_directory_no_replace(stage, destination)
    return JudgeEvidencePublication(destination, envelope, result)


def replay_judge_evidence(
    path: Path, *, expected_envelope_sha256: str | None = None
) -> JudgeEvidencePublication:
    """Replay fixed artifacts and signed bindings; signer authorization is separate."""
    root = Path(path).absolute()
    with secure_directory(root):
        envelope = cast(JudgeEvidenceEnvelope, read_object(root / "envelope.json"))
        _validate_envelope(envelope)
        if (
            expected_envelope_sha256 is not None
            and object_sha256(envelope) != expected_envelope_sha256
        ):
            raise JudgeEvidenceError("judge evidence envelope changed before replay")
        filenames = list(ARTIFACT_FILENAMES)
        if "native_capture_sha256" in envelope["bindings"]:
            filenames.append("native_capture.json")
        elif (root / "native_capture.json").exists() or (
            root / "native_capture.json"
        ).is_symlink():
            raise JudgeEvidenceError(
                "native capture is not bound by the judge envelope"
            )
        artifacts = {name: read_object(root / name) for name in filenames}
    snapshot = _ReplaySnapshot(artifacts)
    actual = _bindings(snapshot)
    if envelope["bindings"] != actual:
        raise JudgeEvidenceError(
            "judge evidence artifact bindings do not match the envelope"
        )
    if actual["case_set_sha256"] != artifacts["plan.json"]["case_set_sha256"]:
        raise JudgeEvidenceError(
            "judge evidence case set does not match the approved plan"
        )
    if envelope["intended_subject"] != evaluated_subject_digest(
        artifacts["subject_run.json"]
    ):
        raise JudgeEvidenceError(
            "judge evidence intended subject does not match the frozen run"
        )
    result = snapshot.analyze()
    if canonical_payload(result.to_dict()) != canonical_payload(
        artifacts["analysis_result.json"]
    ):
        raise JudgeEvidenceError(
            "judge evidence analysis result differs from independent replay"
        )
    return JudgeEvidencePublication(root, envelope, result)
