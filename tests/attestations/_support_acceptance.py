"""Acceptance attestation payloads and receipts."""

from __future__ import annotations

import base64
import hashlib
import json
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from invarlock.acceptance_attestation import (
    ACCEPTANCE_PREDICATE_TYPE,
    RECIPIENT_POLICY_FORMAT,
    write_acceptance_attestation,
)
from invarlock.evidence_pack_integrity import public_key_fingerprint

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN = REPO_ROOT / "examples/acceptance-handoff/golden"
EVIDENCE = GOLDEN / "evidence"
RECEIPT = GOLDEN / "verification.receipt.json"
ISSUED_AT = datetime(2026, 7, 25, 12, 0, tzinfo=UTC)
SUBJECT_DIGEST = (
    "sha256:a9fcf5a7cb042b0f4db67dead3d64fad8c3775d7ea25c91ee6759b019b5603cb"
)
RECEIPT_VERIFIER_IDENTITY = "verifier.example/release-qualification"
RECEIPT_VERIFIER_FINGERPRINT = (
    "sha256:74a97c1d8fe8d7d58faac074d3a3a9267d8db501d9e4aed77eaeb9ad4efb32ff"
)


def _key(tmp_path: Path, name: str, seed: int = 7) -> tuple[Path, Path, str]:
    key = ed25519.Ed25519PrivateKey.from_private_bytes(
        bytes((seed + offset) % 256 for offset in range(32))
    )
    private = tmp_path / f"{name}.private.pem"
    public = tmp_path / f"{name}.public.pem"
    private.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    public.write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    return private, public, public_key_fingerprint(key.public_key())


def _envelope(
    tmp_path: Path,
    *,
    signer_identity: str = "envelope-signer.example/release-assurance",
    seed: int = 7,
    receipt_path: Path = RECEIPT,
    issued_at: datetime = ISSUED_AT,
    evaluation_completed_at: datetime | None = datetime(
        2026, 7, 25, 11, 55, tzinfo=UTC
    ),
) -> tuple[Path, Path, str]:
    private, public, fingerprint = _key(tmp_path, "envelope-signer", seed)
    envelope = tmp_path / "acceptance.dsse.json"
    write_acceptance_attestation(
        receipt_path,
        EVIDENCE,
        envelope,
        signing_key_path=private,
        signer_identity=signer_identity,
        policy_identity="evaluation.example/policies/release-regression-v3",
        issued_at=issued_at,
        evaluation_completed_at=evaluation_completed_at,
    )
    return envelope, public, fingerprint


def _policy(
    fingerprint: str,
    *,
    identity: str = "envelope-signer.example/release-assurance",
    status: str = "active",
    max_age_seconds: int = 3600,
    max_evidence_age_seconds: int | None = None,
    versions: list[str] | None = None,
    allow_countersigned: bool = True,
    receipt_identity: str = RECEIPT_VERIFIER_IDENTITY,
    receipt_fingerprint: str = RECEIPT_VERIFIER_FINGERPRINT,
    receipt_status: str = "active",
    expected_receipt_trust_profile_digest: str | None = None,
) -> dict[str, Any]:
    policy = {
        "format": RECIPIENT_POLICY_FORMAT,
        "expected_predicate_type": ACCEPTANCE_PREDICATE_TYPE,
        "trusted_signers": [
            {
                "identity": identity,
                "fingerprint": fingerprint,
                "status": status,
            }
        ],
        "trusted_receipt_verifiers": [
            {
                "identity": receipt_identity,
                "fingerprint": receipt_fingerprint,
                "status": receipt_status,
            }
        ],
        "freshness": {
            "max_envelope_age_seconds": max_age_seconds,
            "max_evidence_age_seconds": max_evidence_age_seconds,
            "clock_skew_seconds": 0,
        },
        "allowed_contract_versions": versions or ["0.15.0"],
        "required_technical_verdict": "pass",
        "allow_countersigned_receipts": allow_countersigned,
    }
    if expected_receipt_trust_profile_digest is not None:
        policy["expected_receipt_trust_profile_digest"] = (
            expected_receipt_trust_profile_digest
        )
    return policy


def _payload(envelope: Path) -> dict[str, Any]:
    outer = json.loads(envelope.read_bytes())
    return json.loads(base64.b64decode(outer["payload"], validate=True))


def _canonical(value: object) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode()


def _replace_embedded_receipt(
    block: dict[str, Any],
    receipt: dict[str, Any],
) -> None:
    raw = _canonical(receipt)
    block["content"] = receipt
    block["digest"] = "sha256:" + hashlib.sha256(raw).hexdigest()
    if "raw_base64" in block:
        block["raw_base64"] = base64.b64encode(raw).decode("ascii")


def _resign(envelope: Path, private: Path, statement: dict[str, Any]) -> None:
    outer = json.loads(envelope.read_bytes())
    payload = _canonical(statement)
    payload_type = outer["payloadType"].encode()
    pae = (
        b"DSSEv1 "
        + str(len(payload_type)).encode()
        + b" "
        + payload_type
        + b" "
        + str(len(payload)).encode()
        + b" "
        + payload
    )
    key = serialization.load_pem_private_key(private.read_bytes(), password=None)
    assert isinstance(key, ed25519.Ed25519PrivateKey)
    outer["payload"] = base64.b64encode(payload).decode("ascii")
    outer["signatures"][0]["sig"] = base64.b64encode(key.sign(pae)).decode("ascii")
    envelope.chmod(stat.S_IMODE(envelope.stat().st_mode) | stat.S_IWUSR)
    envelope.write_text(json.dumps(outer), encoding="utf-8")
