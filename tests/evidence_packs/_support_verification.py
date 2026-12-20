"""Signed pack and receipt verification inputs."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from invarlock import engine
from invarlock import evidence_pack_integrity as integrity
from invarlock.evidence_pack_contract import canonical_json_bytes, sha256_digest
from tests._support_captured import _inputs, _key, _profile
from tests.evidence_packs._support_publication import _publish


def _signature_bundle(
    manifest: bytes,
    key: ed25519.Ed25519PrivateKey,
    *,
    recorded_fingerprint: str | None = None,
) -> dict[str, object]:
    public_key = key.public_key()
    return {
        "format": integrity.EVIDENCE_PACK_SIGNATURE_FORMAT,
        "algorithm": "ed25519",
        "signing_key_fingerprint": (
            recorded_fingerprint or integrity.public_key_fingerprint(public_key)
        ),
        "public_key": {
            "encoding": "pem",
            "value": public_key.public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            ).decode("ascii"),
        },
        "signature": {
            "encoding": "base64",
            "value": base64.b64encode(key.sign(manifest)).decode("ascii"),
        },
    }


def _signed_pack(
    tmp_path: Path, *, manifest_signer: str | None = None
) -> tuple[Path, str]:
    root = tmp_path / "pack"
    root.mkdir()
    key = ed25519.Ed25519PrivateKey.generate()
    fingerprint = integrity.public_key_fingerprint(key.public_key())
    manifest = canonical_json_bytes(
        {"signing_key_fingerprint": manifest_signer or fingerprint}
    )
    (root / "manifest.json").write_bytes(manifest)
    (root / integrity.MANIFEST_SIGNATURE_FILENAME).write_bytes(
        canonical_json_bytes(_signature_bundle(manifest, key))
    )
    return root, fingerprint


def _verifier_key(tmp_path: Path) -> Path:
    path = tmp_path / "verifier-key.pem"
    key = ed25519.Ed25519PrivateKey.generate()
    path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    path.chmod(0o600)
    return path


def _verify_kwargs(
    tmp_path: Path,
    *,
    delta_min_pp: float = -100.0,
) -> tuple[Path, dict[str, object]]:
    pack, policy, signer, runtimes, _evidence_key, arguments = _publish(
        tmp_path, delta_min_pp=delta_min_pp
    )
    baseline = arguments["baseline"]
    subject = arguments["subject"]
    dataset = arguments["dataset"]
    return pack, {
        "policy_path": policy,
        "expected_baseline_artifact": baseline.digest,
        "expected_subject_artifact": subject.digest,
        "expected_schedule": dataset.digest,
        "expected_baseline_runtime": runtimes["baseline"],
        "expected_subject_runtime": runtimes["subject"],
        "expected_signer": signer,
        "expected_request_digest": sha256_digest((pack / "request.json").read_bytes()),
        "receipt_path": tmp_path / "verification.receipt.json",
        "verifier_signing_key_path": _verifier_key(tmp_path),
        "verifier_identity": "invarlock-verifier/release",
    }


@pytest.fixture
def captured_receipt(tmp_path):
    request, baseline, subject, policy = _inputs(tmp_path)
    signer = _key(tmp_path / "signer.pem")
    pack = engine.evaluate_request_file(
        tmp_path / "request.json", signing_key_path=tmp_path / "signer.pem"
    ).evidence_path
    _, verifier = _profile(tmp_path, request, baseline, subject, policy, signer)
    trust = engine.load_trust_inputs(tmp_path / "trust.json")
    assert isinstance(trust, engine.CapturedTrustInputs)
    receipt = tmp_path / "receipt.json"
    verified = engine.verify_evidence(
        pack,
        policy_path=trust.policy_path,
        expected_baseline_run=trust.expected_run_digests["baseline"],
        expected_subject_run=trust.expected_run_digests["subject"],
        expected_signer=signer,
        expected_request_digest=trust.expected_request_digest,
        receipt_path=receipt,
        verifier_signing_key_path=trust.verifier_signing_key_path,
        verifier_identity=trust.verifier_identity,
    )
    assert verified.payload["ok"] is True
    kwargs: dict[str, Any] = {
        "policy_path": trust.policy_path,
        "expected_run_digests": dict(trust.expected_run_digests),
        "expected_request_digest": trust.expected_request_digest,
        "expected_pack_signer_fingerprint": signer,
        "expected_verifier_identity": trust.verifier_identity,
        "expected_verifier_fingerprint": verifier,
    }
    assert engine.verify_signed_verification_receipt(receipt, pack, **kwargs).ok
    return receipt, pack, kwargs
