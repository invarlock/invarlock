"""Verification receipt inputs and independent anchors."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from invarlock.evidence_pack_integrity import public_key_fingerprint
from invarlock.evidence_pack_support import EvidencePackResult, EvidencePackStatus
from invarlock.evidence_receipt import (
    verify_signed_verification_receipt,
    write_signed_verification_receipt,
)


def _digest(character: str) -> str:
    return "sha256:" + character * 64


def _artifact_digests() -> dict[str, str]:
    return {"baseline": _digest("d"), "subject": _digest("e")}


def _input_anchor_kwargs() -> dict[str, object]:
    return {
        "expected_artifact_digests": _artifact_digests(),
        "expected_schedule_digest": _digest("f"),
    }


def _key(tmp_path: Path, name: str) -> tuple[Path, str]:
    key = ed25519.Ed25519PrivateKey.generate()
    path = tmp_path / f"{name}.pem"
    path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    return path, public_key_fingerprint(key.public_key())


def _inputs(
    tmp_path: Path, *, report_version: int = 3
) -> tuple[Path, Path, dict[str, str], str]:
    pack = tmp_path / "evidence"
    pack.mkdir()
    report_path = "reports/evaluation.report.json"
    (pack / "reports").mkdir()
    report = json.dumps(
        {"format": f"invarlock/comparison-report-v{report_version}"}
    ).encode()
    (pack / report_path).write_bytes(report)
    request = b'{"comparison":{}}'
    (pack / "request.json").write_bytes(request)
    evidence = {
        "evaluation_report": {
            "path": report_path,
            "digest": "sha256:" + hashlib.sha256(report).hexdigest(),
        },
        "request": {
            "path": "request.json",
            "digest": "sha256:" + hashlib.sha256(request).hexdigest(),
        },
    }
    (pack / "manifest.json").write_text(
        json.dumps({"format": "invarlock/evidence-pack-v1", "evidence": evidence})
    )
    policy = tmp_path / "policy.json"
    policy.write_text('{"policy":"test"}\n', encoding="utf-8")
    return (
        pack,
        policy,
        {"baseline": _digest("a"), "subject": _digest("b")},
        _digest("c"),
    )


def _result(
    pack: Path,
    policy: Path,
    runtimes: dict[str, str],
    pack_signer: str,
    request_digest: str | None = None,
) -> EvidencePackResult:
    anchors: dict[str, object] = {
        "policy_digest": "sha256:" + hashlib.sha256(policy.read_bytes()).hexdigest(),
        "artifact_digests": _artifact_digests(),
        "schedule_digest": _digest("f"),
        "runtime_digests": runtimes,
        "signer_fingerprint": pack_signer,
    }
    if request_digest is not None:
        anchors["request_digest"] = request_digest
    return EvidencePackResult(
        payload={
            "ok": True,
            "integrity_ok": True,
            "policy_verdict": "pass",
            "anchors": anchors,
        },
        status=EvidencePackStatus.OK,
        manifest_digest="sha256:"
        + hashlib.sha256(pack.joinpath("manifest.json").read_bytes()).hexdigest(),
    )


def _write(
    tmp_path: Path, *, report_version: int = 3
) -> tuple[Path, Path, Path, dict[str, str], str, str]:
    pack, policy, runtimes, pack_signer = _inputs(
        tmp_path, report_version=report_version
    )
    key, verifier_fingerprint = _key(tmp_path, "verifier")
    receipt = tmp_path / "verification.receipt.json"
    returned = write_signed_verification_receipt(
        pack,
        _result(pack, policy, runtimes, pack_signer),
        receipt,
        policy_path=policy,
        **_input_anchor_kwargs(),
        expected_runtime_digests=runtimes,
        expected_pack_signer_fingerprint=pack_signer,
        verifier_identity="invarlock-verifier/release",
        verifier_signing_key_path=key,
    )
    assert returned == verifier_fingerprint
    return receipt, pack, policy, runtimes, pack_signer, verifier_fingerprint


def _verify(
    receipt: Path,
    pack: Path,
    policy: Path,
    runtimes: dict[str, str],
    pack_signer: str,
    verifier: str,
    **overrides: object,
):
    kwargs: dict[str, object] = {
        "policy_path": policy,
        **_input_anchor_kwargs(),
        "expected_runtime_digests": runtimes,
        "expected_pack_signer_fingerprint": pack_signer,
        "expected_verifier_identity": "invarlock-verifier/release",
        "expected_verifier_fingerprint": verifier,
    }
    kwargs.update(overrides)
    return verify_signed_verification_receipt(
        receipt,
        pack,
        **kwargs,  # type: ignore[arg-type]
    )
