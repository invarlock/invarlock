"""Verify receipt signatures, verdicts and bindings to published evidence."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519

from tests.ci._support_public_evidence import (
    DIGEST,
    _load,
    _valid_receipt_anchors,
    _write_local_publication,
)


def test_local_publication_accepts_a_manifest_bound_signed_receipt(
    tmp_path: Path,
) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    _write_local_publication(module, root)

    assert module.check_public_evidence(root) == []


def test_local_receipt_must_bind_the_published_manifest(tmp_path: Path) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    pack, _ = _write_local_publication(module, root)
    manifest = pack / "manifest.json"
    manifest.chmod(0o644)
    manifest.write_text(
        json.dumps({"format": "invarlock/evidence-pack-v1", "changed": True}),
        encoding="utf-8",
    )

    index_path = root / "evidence_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    old_summary = index["entries"][0]["artifacts"]["evidence_pack"]
    new_summary = module._artifact_summary(pack, source_root=root)
    index["entries"][0]["artifacts"]["evidence_pack"] = new_summary
    index["evidence_size_bytes"] += (
        new_summary["size_bytes"] - old_summary["size_bytes"]
    )
    index_path.write_text(json.dumps(index), encoding="utf-8")

    errors = module.check_public_evidence(root)

    assert any("does not bind the pack manifest" in error for error in errors)


def test_local_receipt_signature_must_verify(tmp_path: Path) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    _, receipt = _write_local_publication(module, root)
    receipt.chmod(0o644)
    value = json.loads(receipt.read_text(encoding="utf-8"))
    value["signature"]["value"] = base64.b64encode(b"\0" * 64).decode("ascii")
    receipt.write_text(json.dumps(value), encoding="utf-8")

    index_path = root / "evidence_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["entries"][0]["artifacts"]["verification_receipt"] = module._artifact_summary(
        receipt, source_root=root
    )
    index_path.write_text(json.dumps(index), encoding="utf-8")

    errors = module.check_public_evidence(root)

    assert any("signature verification failed" in error for error in errors)


def test_local_receipt_requires_artifact_and_schedule_anchors(tmp_path: Path) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    _, receipt = _write_local_publication(module, root)
    receipt.chmod(0o644)
    value = json.loads(receipt.read_text(encoding="utf-8"))
    anchors = value["statement"]["anchors"]
    del anchors["artifact_digests"]
    del anchors["schedule_digest"]
    receipt.write_text(json.dumps(value), encoding="utf-8")

    index_path = root / "evidence_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["entries"][0]["artifacts"]["verification_receipt"] = module._artifact_summary(
        receipt, source_root=root
    )
    index_path.write_text(json.dumps(index), encoding="utf-8")

    errors = module.check_public_evidence(root)

    assert any("anchor fields are invalid" in error for error in errors)


def test_local_receipt_must_record_successful_strict_acceptance(
    tmp_path: Path,
) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    _write_local_publication(module, root, successful_receipt=False)

    errors = module.check_public_evidence(root)

    assert any("must record successful strict acceptance" in error for error in errors)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"policy_digest": "bad"}, "policy digest is invalid"),
        ({"pack_signer_fingerprint": "bad"}, "pack signer is invalid"),
        ({"artifact_digests": []}, "artifact anchors are invalid"),
        (
            {"artifact_digests": {"baseline": DIGEST, "subject": "bad"}},
            "artifact anchors are invalid",
        ),
        ({"schedule_digest": "bad"}, "schedule anchor is invalid"),
        ({"runtime_digests": []}, "runtime anchors are invalid"),
        (
            {"runtime_digests": {"baseline": DIGEST, "subject": "bad"}},
            "runtime anchors are invalid",
        ),
    ],
)
def test_receipt_anchor_validation_rejects_invalid_bound_materials(
    tmp_path: Path,
    mutation: dict[str, object],
    message: str,
) -> None:
    module = _load()
    anchors = _valid_receipt_anchors()
    anchors.update(mutation)
    errors: list[str] = []

    module._check_receipt_anchors(errors, tmp_path / "receipt.json", anchors)

    assert any(message in error for error in errors)


def test_receipt_anchor_validation_rejects_open_shape(tmp_path: Path) -> None:
    module = _load()
    errors: list[str] = []

    module._check_receipt_anchors(errors, tmp_path / "receipt.json", {"extra": True})

    assert errors and "anchor fields are invalid" in errors[0]


def test_v2_receipt_anchor_rejects_invalid_request_digest(tmp_path: Path) -> None:
    module = _load()
    anchors = _valid_receipt_anchors()
    anchors["request_digest"] = "not-a-digest"
    errors: list[str] = []

    module._check_receipt_anchors(
        errors,
        tmp_path / "receipt.json",
        anchors,
        require_request=True,
    )

    assert errors == [
        f"{tmp_path / 'receipt.json'}: signed receipt request digest is invalid"
    ]


@pytest.mark.parametrize(
    ("request_value", "required"),
    [
        ([], None),
        (
            {
                "comparison": {
                    "baseline": {"runtime": {"provider": []}},
                    "subject": {"runtime": {"provider": "vllm_offline"}},
                }
            },
            "vllm_offline",
        ),
    ],
)
def test_pack_request_context_rejects_mismatched_digest_and_malformed_request(
    tmp_path: Path, request_value: object, required: str | None
) -> None:
    module = _load()
    pack = tmp_path / "evidence"
    pack.mkdir()
    request_path = pack / "request.json"
    request_path.write_text(json.dumps(request_value), encoding="utf-8")
    manifest_path = pack / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {"evidence": {"request": {"path": "request.json", "digest": DIGEST}}}
        ),
        encoding="utf-8",
    )
    receipt = tmp_path / "receipt.json"
    errors: list[str] = []

    request_digest, anchored_provider = module._public_pack_request_context(
        errors,
        receipt=receipt,
        manifest_path=manifest_path,
    )

    assert request_digest == module._sha256_bytes(request_path.read_bytes())
    assert anchored_provider == required
    assert errors == [f"{receipt}: pack request digest does not match manifest"]


def test_pack_request_context_rejects_noncanonical_reference_path(
    tmp_path: Path,
) -> None:
    module = _load()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {"evidence": {"request": {"path": "../request.json", "digest": DIGEST}}}
        ),
        encoding="utf-8",
    )
    errors: list[str] = []

    request_digest, anchored_provider = module._public_pack_request_context(
        errors,
        receipt=tmp_path / "receipt.json",
        manifest_path=manifest_path,
    )

    assert request_digest is None
    assert anchored_provider is None
    assert errors == [f"{manifest_path}: request reference path is invalid"]


@pytest.mark.parametrize(
    ("baseline", "subject", "required"),
    [
        ("llama_cpp", "llama_cpp", "llama_cpp"),
        ("vllm_offline", "hf_transformers", "vllm_offline"),
        ("hf_transformers", "vllm_offline", "vllm_offline"),
    ],
)
@pytest.mark.parametrize(
    ("receipt_format", "request_anchor", "message"),
    [
        (
            "invarlock/evidence-verification-receipt-v1",
            None,
            "{} evidence requires signed receipt format v2",
        ),
        (
            "invarlock/evidence-verification-receipt-v2",
            DIGEST,
            "signed request anchor does not bind the pack request",
        ),
        ("invarlock/evidence-verification-receipt-v2", "correct", None),
    ],
)
def test_signed_receipt_requires_provider_request_binding(
    tmp_path: Path,
    baseline: str,
    subject: str,
    required: str,
    receipt_format: str,
    request_anchor: str | None,
    message: str | None,
) -> None:
    module = _load()
    pack = tmp_path / "evidence"
    pack.mkdir()
    request_path = pack / "request.json"
    request_path.write_text(
        json.dumps(
            {
                "comparison": {
                    "baseline": {"runtime": {"provider": baseline}},
                    "subject": {"runtime": {"provider": subject}},
                }
            }
        ),
        encoding="utf-8",
    )
    request_digest = module._sha256_bytes(request_path.read_bytes())
    manifest_path = pack / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "evidence": {
                    "request": {"path": "request.json", "digest": request_digest}
                }
            }
        ),
        encoding="utf-8",
    )
    anchors = _valid_receipt_anchors()
    if request_anchor is not None:
        anchors["request_digest"] = (
            request_digest if request_anchor == "correct" else request_anchor
        )
    signer = ed25519.Ed25519PrivateKey.generate()
    public_key = signer.public_key()
    statement = {
        "format": receipt_format,
        "pack_manifest_digest": module._sha256_bytes(manifest_path.read_bytes()),
        "anchors": anchors,
        "verifier": {
            "identity": "tests.verifier",
            "signing_key_fingerprint": module.public_key_fingerprint(public_key),
            "trust_profile_digest": None,
        },
        "verdict": {
            "ok": True,
            "integrity_ok": True,
            "policy_verdict": "pass",
            "verification_status": 0,
        },
    }
    signature = {
        "algorithm": "ed25519",
        "format": module._RECEIPT_SIGNATURE_FORMAT,
        "public_key": {
            "encoding": "pem",
            "value": public_key.public_bytes(
                serialization.Encoding.PEM,
                serialization.PublicFormat.SubjectPublicKeyInfo,
            ).decode("ascii"),
        },
        "value": base64.b64encode(
            signer.sign(module._canonical_json_bytes(statement))
        ).decode("ascii"),
    }
    errors: list[str] = []

    module._check_signed_receipt(
        errors,
        receipt=tmp_path / "receipt.json",
        value={"statement": statement, "signature": signature},
        manifest_path=manifest_path,
    )

    assert errors == (
        [f"{tmp_path / 'receipt.json'}: {message.format(required)}"] if message else []
    )


@pytest.mark.parametrize(
    ("verifier", "message"),
    [
        ({"identity": "test"}, "verifier fields are invalid"),
        (
            {
                "identity": "contains spaces",
                "signing_key_fingerprint": DIGEST,
                "trust_profile_digest": None,
            },
            "verifier identity is invalid",
        ),
        (
            {
                "identity": "tests.verifier",
                "signing_key_fingerprint": "bad",
                "trust_profile_digest": None,
            },
            "verifier fingerprint is invalid",
        ),
        (
            {
                "identity": "tests.verifier",
                "signing_key_fingerprint": DIGEST,
                "trust_profile_digest": "bad",
            },
            "trust profile digest is invalid",
        ),
    ],
)
def test_receipt_verifier_validation_rejects_ambiguous_identity(
    tmp_path: Path,
    verifier: dict[str, object],
    message: str,
) -> None:
    module = _load()
    errors: list[str] = []

    module._check_receipt_verifier(errors, tmp_path / "receipt.json", verifier)

    assert any(message in error for error in errors)


@pytest.mark.parametrize(
    ("verdict", "message"),
    [
        ({"ok": True}, "verdict fields are invalid"),
        (
            {
                "ok": 1,
                "integrity_ok": True,
                "policy_verdict": "pass",
                "verification_status": 0,
            },
            "verdict booleans are invalid",
        ),
        (
            {
                "ok": True,
                "integrity_ok": True,
                "policy_verdict": "unknown",
                "verification_status": 0,
            },
            "policy verdict is invalid",
        ),
        (
            {
                "ok": True,
                "integrity_ok": True,
                "policy_verdict": [],
                "verification_status": 0,
            },
            "policy verdict is invalid",
        ),
        (
            {
                "ok": True,
                "integrity_ok": True,
                "policy_verdict": "pass",
                "verification_status": True,
            },
            "verification status is invalid",
        ),
    ],
)
def test_receipt_verdict_validation_rejects_invalid_acceptance_claims(
    tmp_path: Path,
    verdict: dict[str, object],
    message: str,
) -> None:
    module = _load()
    errors: list[str] = []

    module._check_receipt_verdict(errors, tmp_path / "receipt.json", verdict)

    assert any(message in error for error in errors)


@pytest.mark.parametrize(
    ("signature", "message"),
    [
        ({}, "signature is required"),
        (
            {
                "algorithm": "ed25519",
                "format": "invarlock/evidence-verification-receipt-signature-v1",
                "public_key": [],
                "value": "",
            },
            "public key is invalid",
        ),
        (
            {
                "algorithm": "ed25519",
                "format": "invarlock/evidence-verification-receipt-signature-v1",
                "public_key": {"encoding": "pem", "value": 7},
                "value": "",
            },
            "public key is invalid",
        ),
        (
            {
                "algorithm": "ed25519",
                "format": "invarlock/evidence-verification-receipt-signature-v1",
                "public_key": {"encoding": "pem", "value": "not a pem"},
                "value": "",
            },
            "public key is invalid",
        ),
    ],
)
def test_receipt_public_key_rejects_malformed_signature_blocks(
    tmp_path: Path,
    signature: dict[str, object],
    message: str,
) -> None:
    module = _load()
    errors: list[str] = []

    public_key = module._receipt_public_key(
        errors, tmp_path / "receipt.json", signature
    )

    assert public_key is None
    assert any(message in error for error in errors)


def test_receipt_public_key_rejects_a_valid_non_ed25519_key(tmp_path: Path) -> None:
    module = _load()
    public_key = ec.generate_private_key(ec.SECP256R1()).public_key()
    signature = {
        "algorithm": "ed25519",
        "format": "invarlock/evidence-verification-receipt-signature-v1",
        "public_key": {
            "encoding": "pem",
            "value": public_key.public_bytes(
                serialization.Encoding.PEM,
                serialization.PublicFormat.SubjectPublicKeyInfo,
            ).decode("ascii"),
        },
        "value": "",
    }
    errors: list[str] = []

    assert (
        module._receipt_public_key(errors, tmp_path / "receipt.json", signature) is None
    )
    assert "public key is not Ed25519" in " ".join(errors)


def test_signed_receipt_rejects_missing_statement(tmp_path: Path) -> None:
    module = _load()
    errors: list[str] = []

    module._check_signed_receipt(
        errors,
        receipt=tmp_path / "receipt.json",
        value={"signature": {}},
        manifest_path=tmp_path / "manifest.json",
    )

    assert any("fields are not closed" in error for error in errors)
    assert any("statement is required" in error for error in errors)


def test_signed_receipt_rejects_invalid_manifest_claim_and_unsigned_shape(
    tmp_path: Path,
) -> None:
    module = _load()
    errors: list[str] = []
    statement = {
        "format": "future",
        "pack_manifest_digest": "bad",
        "anchors": _valid_receipt_anchors(),
        "verifier": {
            "identity": "tests.verifier",
            "signing_key_fingerprint": DIGEST,
            "trust_profile_digest": None,
        },
        "verdict": {
            "ok": True,
            "integrity_ok": True,
            "policy_verdict": "pass",
            "verification_status": 0,
        },
        "undeclared": True,
    }

    module._check_signed_receipt(
        errors,
        receipt=tmp_path / "receipt.json",
        value={"statement": statement, "signature": {}},
        manifest_path=tmp_path / "manifest.json",
    )

    assert any("statement fields are invalid" in error for error in errors)
    assert any("receipt format is invalid" in error for error in errors)
    assert any("manifest digest is invalid" in error for error in errors)


def test_signed_receipt_rejects_unreadable_claimed_manifest(tmp_path: Path) -> None:
    module = _load()
    errors: list[str] = []
    statement = {
        "format": "invarlock/evidence-verification-receipt-v1",
        "pack_manifest_digest": DIGEST,
        "anchors": _valid_receipt_anchors(),
        "verifier": {
            "identity": "tests.verifier",
            "signing_key_fingerprint": DIGEST,
            "trust_profile_digest": None,
        },
        "verdict": {
            "ok": True,
            "integrity_ok": True,
            "policy_verdict": "pass",
            "verification_status": 0,
        },
    }

    module._check_signed_receipt(
        errors,
        receipt=tmp_path / "receipt.json",
        value={"statement": statement, "signature": {}},
        manifest_path=tmp_path / "missing-manifest.json",
    )

    assert any("could not read pack manifest" in error for error in errors)
