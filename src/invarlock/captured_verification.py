"""Independent verification and verifier-signed captured rejection statements."""

from __future__ import annotations

import base64
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from invarlock.captured_contracts import (
    CAPTURED_PACK_FORMAT,
    CAPTURED_RECEIPT_FORMAT,
    CONTROL_LIMIT,
    DETECTOR_LIMIT,
    PAYLOAD_LIMIT,
    RECEIPT_LIMIT,
    CapturedContractError,
    CapturedIntegrityError,
    CapturedSnapshot,
    atomic_write,
    captured_snapshot,
    detect_manifest,
    json_object,
    load_payloads,
    read_file,
    require_outside,
    sha,
    validate_contract,
)
from invarlock.captured_normalization import (
    captured_comparison_id,
    comparison_policy_digest,
)
from invarlock.core.scoring import (
    InvalidScoringReference,
    MetricError,
    UnsupportedScoringEnvironment,
    require_scoring_environment,
)
from invarlock.ed25519 import verify_ed25519_signature
from invarlock.evaluation_comparison.capacity import DEFAULT_MAX_BOOTSTRAP_DRAWS
from invarlock.evaluation_comparison.comparison import (
    LocalWorkBudgetExceeded,
    _score_plan,
    check_bootstrap_budget,
    metric_summaries,
    plan_comparison,
)
from invarlock.evaluation_comparison.policy import validate_policy
from invarlock.evaluation_record_contracts.contracts import (
    EvaluationRecordsError,
)
from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.evidence_pack_integrity import public_key_fingerprint
from invarlock.evidence_receipt import ReceiptVerification


class CapturedVerificationIncomplete(ValueError):
    """Local operation did not complete; no integrity finding or receipt."""

    exit_code = 2


class CapturedVerificationError(ValueError):
    """Submitted evidence failed a check, optionally after a signed rejection."""

    def __init__(self, message: str, *, exit_code: int = 6) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def _is_digest(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and re.fullmatch(r"sha256:[a-f0-9]{64}", value) is not None
    )


def _independent_policy(
    path: Path, supplied: bytes | None = None
) -> tuple[dict[str, Any], str]:
    raw = supplied if supplied is not None else read_file(Path(path), PAYLOAD_LIMIT)
    if not isinstance(raw, bytes) or len(raw) > PAYLOAD_LIMIT:
        raise ValueError("independent policy exceeds byte limit")
    policy = json_object(raw, "independent policy", canonical=False)
    return policy, comparison_policy_digest(policy)


def _expected_anchors(
    *, baseline: str, subject: str, policy: str, request: str, signer: str
) -> dict[str, str]:
    """Keep the expected signer and input digests independent of the submitted pack."""
    return {
        "baseline_run_digest": baseline,
        "subject_run_digest": subject,
        "policy_digest": policy,
        "request_digest": request,
        "signer_fingerprint": signer,
    }


def _key(path: Path, *, key_bytes: bytes | None = None) -> ed25519.Ed25519PrivateKey:
    try:
        raw = key_bytes if key_bytes is not None else read_file(path, CONTROL_LIMIT)
        if not isinstance(raw, bytes) or len(raw) > CONTROL_LIMIT:
            raise ValueError("verifier key exceeds byte limit")
        value = serialization.load_pem_private_key(raw, password=None)
    except (OSError, TypeError, ValueError) as exc:
        raise CapturedVerificationIncomplete(
            "verifier key could not be loaded"
        ) from exc
    if not isinstance(value, ed25519.Ed25519PrivateKey):
        raise CapturedVerificationIncomplete("verifier key must be Ed25519")
    return value


def _assurance(policy: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "name": metric["name"],
            "slice": scope,
            "kind": metric["kind"],
            "scoring_assurance": "recorded"
            if metric["kind"] == "recorded"
            else "recomputed",
        }
        for scope in ["overall", *(subset["name"] for subset in policy["slices"])]
        for metric in policy["metrics"]
    ]


def _validate_receipt(receipt: dict[str, Any], policy: dict[str, Any]) -> None:
    validate_contract(receipt, receipt=True)
    statement = receipt["statement"]
    if statement["subject"]["run_digest"] != statement["anchors"]["subject_run_digest"]:
        raise CapturedContractError(
            "captured receipt subject differs from expected anchor"
        )
    if statement["verdict"]["integrity_ok"] and statement[
        "scoring_assurance"
    ] != _assurance(policy):
        raise CapturedContractError(
            "captured receipt assurance is incomplete or contradicts policy"
        )


@dataclass(frozen=True)
class _ReplayOutcome:
    manifest_bytes: bytes | None
    replay_status: str
    failure: CapturedContractError | None = None
    decision: str | None = None
    assurance: list[dict[str, str]] | None = None
    summaries: tuple[dict[str, Any], ...] = ()

    @property
    def ok(self) -> bool:
        return self.failure is None and self.decision == "pass"

    @property
    def policy_verdict(self) -> str | None:
        if self.failure is not None:
            return None
        return "pass" if self.ok else "fail"

    @property
    def verification_status(self) -> int:
        if self.failure is not None:
            return self.failure.exit_code
        return 0 if self.ok else 7


def _write_receipt(
    path: Path,
    *,
    manifest_digest: str,
    anchors: dict[str, str],
    verifier_identity: str,
    key: ed25519.Ed25519PrivateKey,
    profile_digest: str | None,
    outcome: _ReplayOutcome,
) -> None:
    public = key.public_key()
    statement = {
        "format": CAPTURED_RECEIPT_FORMAT,
        "kind": "captured",
        "pack_format": CAPTURED_PACK_FORMAT,
        "pack_manifest_digest": manifest_digest,
        "anchors": anchors,
        "subject": {
            "kind": "captured_run",
            "run_digest": anchors["subject_run_digest"],
        },
        "verifier": {
            "identity": verifier_identity,
            "signing_key_fingerprint": public_key_fingerprint(public),
            "trust_profile_digest": profile_digest,
        },
        "verification_scope": "captured_comparison",
        "replay_status": outcome.replay_status,
        "scoring_assurance": outcome.assurance,
        "verdict": {
            "ok": outcome.ok,
            "integrity_ok": outcome.failure is None,
            "decision": outcome.decision,
            "policy_verdict": outcome.policy_verdict,
            "verification_status": outcome.verification_status,
        },
    }
    signature = {
        "format": "invarlock/evidence-verification-receipt-signature-v1",
        "algorithm": "ed25519",
        "public_key": {
            "encoding": "pem",
            "value": public.public_bytes(
                serialization.Encoding.PEM,
                serialization.PublicFormat.SubjectPublicKeyInfo,
            ).decode("ascii"),
        },
        "value": base64.b64encode(key.sign(canonical_json_bytes(statement))).decode(
            "ascii"
        ),
    }
    receipt = {"statement": statement, "signature": signature}
    validate_contract(receipt, receipt=True)
    raw = canonical_json_bytes(receipt)
    if len(raw) > RECEIPT_LIMIT:
        raise CapturedVerificationIncomplete("receipt exceeds byte limit")
    try:
        atomic_write(path, raw)
    except (OSError, ValueError) as exc:
        raise CapturedVerificationIncomplete("receipt_publication_failed") from exc


def _prepare_replay(
    snapshot: CapturedSnapshot,
    policy: dict[str, Any],
    anchors: dict[str, str],
    max_bootstrap_draws: int | None,
) -> dict[str, Any]:
    """Check the signed inputs and local limits before marking replay started."""
    manifest, payloads, signer = load_payloads(snapshot)
    if manifest["authentication"] != "signed":
        raise CapturedIntegrityError("captured verification requires signed evidence")
    if signer != anchors["signer_fingerprint"]:
        raise CapturedIntegrityError(
            "captured evidence signer does not match expected anchor"
        )
    for role, expected in (
        ("baseline", anchors["baseline_run_digest"]),
        ("subject", anchors["subject_run_digest"]),
        ("request", anchors["request_digest"]),
        ("policy", anchors["policy_digest"]),
    ):
        if manifest["files"][role]["digest"] != expected:
            raise CapturedIntegrityError(
                f"captured {role} differs from expected anchor"
            )
    if canonical_json_bytes(policy) != snapshot.files["inputs/policy.json"]:
        raise CapturedIntegrityError("captured policy differs from independent policy")
    for metric in policy["metrics"]:
        require_scoring_environment(
            metric["kind"],
            metric["configuration"],
            unicode_version=unicodedata.unidata_version,
        )
    # Charge all planned rows/scopes before invoking the scorer. Submitted
    # evidence cannot increase this caller-owned allowance.
    rows = payloads["baseline"]["records"]
    scope_count = len(rows) + sum(
        sum(
            all(row["metadata"].get(k) == v for k, v in subset["where"].items())
            for row in rows
        )
        for subset in policy["slices"]
    )
    check_bootstrap_budget(policy, scope_count, max_bootstrap_draws)
    return payloads


def _replay(
    payloads: dict[str, Any], policy: dict[str, Any], max_bootstrap_draws: int | None
) -> dict[str, Any]:
    try:
        # load_payloads already checked both fresh run documents and their
        # case sets against the byte-matched policy. Plan and score from
        # those records, independently of the submitted report.
        baseline, subject = payloads["baseline"], payloads["subject"]
        validate_policy(policy, portable=False)
        plan = plan_comparison(
            baseline, subject, policy, max_bootstrap_draws=max_bootstrap_draws
        )
        return _score_plan(plan)
    except (LocalWorkBudgetExceeded, UnsupportedScoringEnvironment):
        raise
    except (EvaluationRecordsError, MetricError) as exc:
        cause = exc.__cause__
        if isinstance(cause, (UnsupportedScoringEnvironment, LocalWorkBudgetExceeded)):
            raise CapturedVerificationIncomplete(cause.reason) from exc
        if isinstance(cause, OSError):
            raise CapturedVerificationIncomplete("verification_io_error") from exc
        if (
            not isinstance(exc, InvalidScoringReference)
            and cause is not None
            and not isinstance(cause, (EvaluationRecordsError, MetricError))
        ):
            raise CapturedVerificationIncomplete("verification_internal_error") from exc
        raise CapturedIntegrityError(
            f"captured replay failed: {str(exc)[:240]}"
        ) from exc


def _replay_assurance(
    snapshot: CapturedSnapshot, comparison: dict[str, Any], policy: dict[str, Any]
) -> list[dict[str, str]]:
    if (
        canonical_json_bytes(comparison)
        != snapshot.files["reports/evaluation.report.json"]
    ):
        raise CapturedIntegrityError("captured replay disagrees with stored comparison")
    assurance = [
        {
            field: metric[field]
            for field in ("name", "slice", "kind", "scoring_assurance")
        }
        for metric in comparison["metrics"]
    ]
    if assurance != _assurance(policy):
        raise CapturedVerificationIncomplete("verification_internal_error")
    return assurance


def _examine_snapshot(
    evidence: Path,
    policy: dict[str, Any],
    anchors: dict[str, str],
    max_bootstrap_draws: int | None,
) -> _ReplayOutcome:
    replay_status = "not_started"
    manifest_raw: bytes | None = None
    try:
        with captured_snapshot(evidence) as snapshot:
            manifest_raw = snapshot.manifest_bytes
            payloads = _prepare_replay(snapshot, policy, anchors, max_bootstrap_draws)
            replay_status = "failed"
            comparison = _replay(payloads, policy, max_bootstrap_draws)
            replay_status = "completed"
            assurance = _replay_assurance(snapshot, comparison, policy)
            decision = comparison["decision"]
            summaries = metric_summaries(comparison)
    except CapturedContractError as exc:
        return _ReplayOutcome(exc.manifest_bytes, replay_status, failure=exc)
    except CapturedVerificationIncomplete:
        raise
    except (UnsupportedScoringEnvironment, LocalWorkBudgetExceeded) as exc:
        raise CapturedVerificationIncomplete(exc.reason) from exc
    except OSError as exc:
        raise CapturedVerificationIncomplete("verification_io_error") from exc
    except Exception as exc:
        raise CapturedVerificationIncomplete("verification_internal_error") from exc

    if manifest_raw is None:
        raise CapturedVerificationIncomplete("verification_internal_error")
    return _ReplayOutcome(
        manifest_raw,
        replay_status,
        decision=decision,
        assurance=assurance,
        summaries=summaries,
    )


def verify_captured_evidence(
    evidence_path: Path,
    *,
    policy_path: Path,
    expected_baseline_run: str | None,
    expected_subject_run: str | None,
    expected_request_digest: str | None,
    expected_signer: str | None,
    receipt_path: Path | None,
    verifier_signing_key_path: Path | None,
    verifier_identity: str | None,
    trust_profile_digest: str | None = None,
    max_bootstrap_draws: int | None = DEFAULT_MAX_BOOTSTRAP_DRAWS,
    policy_bytes: bytes | None = None,
    verifier_signing_key_bytes: bytes | None = None,
) -> dict[str, Any]:
    evidence = Path(evidence_path)
    if not (
        _is_digest(expected_baseline_run)
        and _is_digest(expected_subject_run)
        and _is_digest(expected_request_digest)
        and _is_digest(expected_signer)
    ):
        raise CapturedVerificationIncomplete(
            "captured run, request, and signer anchors are required"
        )
    if (
        not isinstance(verifier_identity, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}", verifier_identity)
        is None
    ):
        raise CapturedVerificationIncomplete("valid verifier identity is required")
    if trust_profile_digest is not None and not _is_digest(trust_profile_digest):
        raise CapturedVerificationIncomplete("trust profile digest is invalid")
    if receipt_path is None or (
        verifier_signing_key_path is None and verifier_signing_key_bytes is None
    ):
        raise CapturedVerificationIncomplete(
            "receipt and verifier signing key are required"
        )
    if max_bootstrap_draws is not None and (
        type(max_bootstrap_draws) is not int or max_bootstrap_draws < 0
    ):
        raise CapturedVerificationIncomplete(
            "max_bootstrap_draws must be a non-negative integer"
        )
    try:
        require_outside(Path(receipt_path), evidence)
        policy, policy_digest = _independent_policy(policy_path, policy_bytes)
        key = _key(
            Path(verifier_signing_key_path) if verifier_signing_key_path else Path("."),
            key_bytes=verifier_signing_key_bytes,
        )
    except (OSError, ValueError, TypeError) as exc:
        raise CapturedVerificationIncomplete(
            f"invalid verification inputs: {str(exc)[:240]}"
        ) from exc
    anchors = _expected_anchors(
        baseline=expected_baseline_run,
        subject=expected_subject_run,
        policy=policy_digest,
        request=expected_request_digest,
        signer=expected_signer,
    )
    outcome = _examine_snapshot(evidence, policy, anchors, max_bootstrap_draws)
    # The snapshot's final stability check must finish before any receipt appears.
    try:
        manifest_digest = (
            sha(outcome.manifest_bytes) if outcome.manifest_bytes is not None else None
        )
        if manifest_digest is not None:
            _write_receipt(
                Path(receipt_path),
                manifest_digest=manifest_digest,
                anchors=anchors,
                verifier_identity=verifier_identity,
                key=key,
                profile_digest=trust_profile_digest,
                outcome=outcome,
            )
    except Exception as exc:
        raise CapturedVerificationIncomplete("receipt_publication_failed") from exc
    if outcome.failure is not None:
        raise CapturedVerificationError(
            str(outcome.failure), exit_code=outcome.failure.exit_code
        ) from outcome.failure
    return {
        "format_version": "invarlock/evidence-pack-verify-v2",
        "kind": "captured",
        "ok": outcome.ok,
        "integrity_ok": True,
        "policy_verdict": outcome.policy_verdict,
        "decision": outcome.decision,
        "replay_status": "completed",
        "signed_receipt": Path(receipt_path).name,
        "pack_manifest_digest": manifest_digest,
        "metric_summaries": outcome.summaries,
    }


def _check_completed_manifest(
    manifest: dict[str, Any], manifest_raw: bytes, anchors: dict[str, str]
) -> None:
    validate_contract(manifest)
    if (
        canonical_json_bytes(manifest) != manifest_raw
        or manifest["authentication"] != "signed"
        or manifest["signing_key_fingerprint"] != anchors["signer_fingerprint"]
    ):
        raise ValueError("completed captured receipt contradicts manifest signer")
    for role, anchor in (
        ("baseline", "baseline_run_digest"),
        ("subject", "subject_run_digest"),
        ("policy", "policy_digest"),
        ("request", "request_digest"),
    ):
        if manifest["files"][role]["digest"] != anchors[anchor]:
            raise ValueError(
                "completed captured receipt contradicts manifest references"
            )
    if manifest["request_digest"] != anchors["request_digest"] or manifest[
        "comparison_id"
    ] != captured_comparison_id(
        request_digest=anchors["request_digest"],
        baseline_run_digest=anchors["baseline_run_digest"],
        subject_run_digest=anchors["subject_run_digest"],
        policy_digest=anchors["policy_digest"],
    ):
        raise ValueError("completed captured receipt contradicts manifest identity")


def verify_captured_receipt(
    receipt_path: Path,
    pack_dir: Path,
    *,
    policy_path: Path,
    expected_baseline_run: str,
    expected_subject_run: str,
    expected_request_digest: str,
    expected_signer: str,
    expected_verifier_identity: str,
    expected_verifier_fingerprint: str,
    expected_profile_digest: str | None = None,
) -> ReceiptVerification:
    """Authenticate expectations separately from whether the examined pack met them."""
    errors: list[str] = []
    statement = None
    derived = None
    try:
        receipt = json_object(
            read_file(Path(receipt_path), RECEIPT_LIMIT),
            "verification receipt",
            canonical=False,
        )
        policy, policy_digest = _independent_policy(policy_path)
        _validate_receipt(receipt, policy)
        statement = receipt["statement"]
        signature = receipt["signature"]
        manifest_raw = read_file(Path(pack_dir) / "manifest.json", DETECTOR_LIMIT)
        manifest = detect_manifest(manifest_raw)
        if statement["pack_manifest_digest"] != sha(manifest_raw):
            raise ValueError("receipt does not bind the examined manifest")
        expected_anchors = _expected_anchors(
            baseline=expected_baseline_run,
            subject=expected_subject_run,
            policy=policy_digest,
            request=expected_request_digest,
            signer=expected_signer,
        )
        if statement["anchors"] != expected_anchors:
            raise ValueError(
                "captured receipt anchors do not match caller expectations"
            )
        verifier = statement["verifier"]
        if (
            verifier["identity"] != expected_verifier_identity
            or verifier["trust_profile_digest"] != expected_profile_digest
        ):
            raise ValueError(
                "captured receipt verifier does not match caller expectations"
            )
        public = serialization.load_pem_public_key(
            signature["public_key"]["value"].encode("ascii")
        )
        if not isinstance(public, ed25519.Ed25519PublicKey):
            raise ValueError("captured receipt verifier key must be Ed25519")
        derived = public_key_fingerprint(public)
        if (
            derived != expected_verifier_fingerprint
            or verifier["signing_key_fingerprint"] != derived
        ):
            raise ValueError("captured receipt verifier key is unauthorized")
        verify_ed25519_signature(
            public,
            base64.b64decode(signature["value"], validate=True),
            canonical_json_bytes(statement),
        )
        if statement["verdict"]["integrity_ok"]:
            _check_completed_manifest(manifest, manifest_raw, expected_anchors)
        # Rejected manifests are never used to select paths or derive expectations.
    except (
        OSError,
        TypeError,
        ValueError,
        KeyError,
        InvalidSignature,
        RecursionError,
    ) as exc:
        errors.append(str(exc)[:240] or "captured receipt signature is invalid")
    return ReceiptVerification(
        not errors,
        True,
        statement if not errors else None,
        derived if not errors else None,
        tuple(errors),
    )


__all__ = [
    "CAPTURED_PACK_FORMAT",
    "CAPTURED_RECEIPT_FORMAT",
    "CapturedVerificationError",
    "CapturedVerificationIncomplete",
    "verify_captured_evidence",
    "verify_captured_receipt",
]
