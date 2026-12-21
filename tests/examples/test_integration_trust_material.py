from __future__ import annotations

from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

import examples.integrations.trust_material as trust_material
from examples.integrations.trust_material import (
    create_trust_material,
    load_external_key,
    read_external_file,
    validate_new_trust_root,
)


def test_trust_material_uses_new_private_root_and_external_key_snapshot(
    tmp_path: Path,
) -> None:
    transaction = tmp_path / "transaction"
    transaction.mkdir()
    evidence_key = tmp_path / "evidence.pem"
    key = ed25519.Ed25519PrivateKey.generate()
    evidence_key.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    verifier_key = tmp_path / "verifier.pem"
    verifier = ed25519.Ed25519PrivateKey.generate()
    verifier_bytes = verifier.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    verifier_key.write_bytes(verifier_bytes)

    loaded_path, loaded_bytes, fingerprint = load_external_key(
        evidence_key,
        transaction_root=transaction,
        label="evidence signing key",
    )
    assert loaded_path == evidence_key
    assert loaded_bytes == evidence_key.read_bytes()
    assert fingerprint
    assert (
        read_external_file(verifier_key, label="verifier signing key") == verifier_bytes
    )

    trust_root = validate_new_trust_root(
        tmp_path / "trust-root", transaction_root=transaction
    )
    material = create_trust_material(
        transaction_root=transaction,
        evidence_key=evidence_key,
        verifier_key_bytes=verifier_bytes,
        evidence_fingerprint=fingerprint,
        verifier_fingerprint="verifier-fingerprint",
        trust_root=trust_root,
        policy_bytes=b'{"resolved_policy":{}}\n',
        verifier_identity="test-verifier",
        anchors={"schedule": "sha256:" + "a" * 64},
    )
    assert material.trust_root == trust_root
    assert material.verifier_key.read_bytes() == verifier_bytes
    assert material.independent_policy.read_bytes() == b'{"resolved_policy":{}}\n'
    assert material.trusted_inputs.read_text(encoding="utf-8").endswith("\n")


def test_trust_material_rejects_symlinked_external_files_and_existing_roots(
    tmp_path: Path,
) -> None:
    transaction = tmp_path / "transaction"
    transaction.mkdir()
    key = tmp_path / "key.pem"
    key.write_bytes(b"not-a-key")
    key_link = tmp_path / "key-link.pem"
    key_link.symlink_to(key)
    with pytest.raises(ValueError, match="without following links"):
        read_external_file(key_link, label="key")
    with pytest.raises(ValueError, match="must contain"):
        load_external_key(key, transaction_root=transaction, label="key")
    public_key = ed25519.Ed25519PrivateKey.generate().public_key()
    public_path = tmp_path / "public.pem"
    public_path.write_bytes(
        public_key.public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    with pytest.raises(ValueError, match="must contain"):
        load_external_key(public_path, transaction_root=transaction, label="public")

    existing = tmp_path / "existing-root"
    existing.mkdir()
    with pytest.raises(ValueError, match="must be new"):
        validate_new_trust_root(existing, transaction_root=transaction)

    root_link = tmp_path / "root-link"
    root_link.symlink_to(existing, target_is_directory=True)
    with pytest.raises(ValueError, match="must be new"):
        validate_new_trust_root(root_link, transaction_root=transaction)


def test_trust_material_secure_directory_and_path_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transaction = tmp_path / "transaction"
    transaction.mkdir()
    with pytest.raises(ValueError, match="outside"):
        trust_material._outside(transaction, transaction / "inside", label="key")
    original_directory = trust_material.os.O_DIRECTORY
    monkeypatch.setattr(trust_material.os, "O_DIRECTORY", None)
    with pytest.raises(ValueError, match="directory access"):
        trust_material._directory_flags()
    monkeypatch.setattr(trust_material.os, "O_DIRECTORY", original_directory)

    parent = trust_material.os.open(transaction, trust_material.os.O_RDONLY)
    try:
        with pytest.raises(ValueError, match="unsafe path"):
            trust_material._read_file_at(parent, "../escape", label="key")
        with pytest.raises(ValueError, match="file path is unsafe"):
            trust_material._write_new_file_at(parent, "", b"x", mode=0o600)
    finally:
        trust_material.os.close(parent)
