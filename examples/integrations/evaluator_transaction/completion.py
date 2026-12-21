"""Caller-owned inputs and execution steps for exact-match transactions."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from cryptography.hazmat.primitives.asymmetric import ed25519


def validate_completion_paths(
    root: Path,
    *,
    error_type: type[ValueError],
    build_attestation: Path,
    trust_root: Path,
    key_paths: tuple[tuple[Path, str], ...],
) -> None:
    if build_attestation.is_symlink():
        raise error_type("build attestation must not be a symlink")
    if build_attestation.is_relative_to(root):
        raise error_type("build attestation must remain outside the transaction")
    if trust_root.exists() or trust_root.is_symlink():
        raise error_type("trust root must be new and outside the transaction")
    if trust_root.is_relative_to(root):
        raise error_type("trust root must remain outside the transaction")
    for key_path, label in key_paths:
        if key_path.is_relative_to(root):
            raise error_type(f"{label} must remain outside the transaction")


class _KeyReader[T](Protocol):
    def __call__(self, path: Path, *, label: str) -> T: ...


def load_signers(
    root: Path,
    *,
    build_attestation: Path,
    trust_root: Path,
    evidence: Path,
    verifier: Path,
    builder: Path,
    validate_paths: Callable[..., None],
    private_key: _KeyReader[ed25519.Ed25519PrivateKey],
    public_key: _KeyReader[ed25519.Ed25519PublicKey],
) -> tuple[
    ed25519.Ed25519PrivateKey, ed25519.Ed25519PrivateKey, ed25519.Ed25519PublicKey
]:
    """Check all external paths before using the bridge's own key readers."""
    validate_paths(
        root,
        build_attestation=build_attestation,
        trust_root=trust_root,
        key_paths=(
            (evidence, "evidence signing key"),
            (verifier, "verifier signing key"),
            (builder, "builder public key"),
        ),
    )
    return (
        private_key(evidence, label="evidence signing key"),
        private_key(verifier, label="verifier signing key"),
        public_key(builder, label="builder public key"),
    )
