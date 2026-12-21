"""Set up fresh example workspaces and authenticate caller-owned signing keys."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

if __package__:
    from .trust_material import (
        load_external_key,
        uses_external_trust,
        validate_new_trust_root,
    )
else:
    from trust_material import (
        load_external_key,
        uses_external_trust,
        validate_new_trust_root,
    )


@dataclass(frozen=True)
class Workspace:
    """A new directory and the original caller paths for authentication."""

    root: Path
    evidence_signing_key: Path | None
    verifier_signing_key: Path | None
    trust_root: Path | None

    def initial_trust_paths(self) -> dict[str, Path]:
        """Expand the initial layout without changing which files we authenticate."""
        if self.trust_root is None:
            return {}
        assert self.evidence_signing_key is not None
        return {
            "evidence_key": Path(
                os.path.abspath(self.evidence_signing_key.expanduser())
            ),
            "trust_root": Path(os.path.abspath(self.trust_root.expanduser())),
        }

    def authenticate_caller(self) -> ExternalTrust | None:
        """Authenticate the supplied paths after creating the input directory."""
        if self.trust_root is None:
            return None
        return load_external_trust_material(
            transaction_root=self.root,
            evidence_signing_key=self.evidence_signing_key,
            verifier_signing_key=self.verifier_signing_key,
            trust_root=self.trust_root,
        )


def create_workspace(
    root: Path,
    *,
    evidence_signing_key: Path | None,
    verifier_signing_key: Path | None,
    trust_root: Path | None,
    ephemeral_trust_root: bool,
) -> Workspace:
    """Validate trust mode before creating anything, even for a missing parent."""
    external = uses_external_trust(
        evidence_signing_key,
        verifier_signing_key,
        trust_root,
        ephemeral_trust_root=ephemeral_trust_root,
    )
    root = Path(os.path.abspath(root.expanduser()))
    if root.exists() or root.is_symlink():
        raise FileExistsError(
            f"workspace already exists: {root}; choose a new disposable path"
        )
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir()
    if not external:
        return Workspace(root, None, None, None)
    return Workspace(root, evidence_signing_key, verifier_signing_key, trust_root)


class ExternalTrust(NamedTuple):
    """Validated caller inputs, in the order used by the deployment launcher."""

    trust_root: Path
    evidence_key: Path
    evidence_key_bytes: bytes
    evidence_signer: str
    verifier_key_bytes: bytes
    verifier_signer: str


def load_external_trust_material(
    *,
    evidence_signing_key: Path | None,
    verifier_signing_key: Path | None,
    trust_root: Path | None,
    transaction_root: Path,
) -> ExternalTrust:
    """Authenticate all caller-owned trust inputs without creating new state."""

    assert evidence_signing_key is not None
    assert verifier_signing_key is not None
    assert trust_root is not None
    validated_trust_root = validate_new_trust_root(
        trust_root,
        transaction_root=transaction_root,
    )
    evidence_key_path, evidence_key_bytes, evidence_signer = load_external_key(
        evidence_signing_key,
        transaction_root=transaction_root,
        label="evidence signing key",
    )
    _verifier_key_path, verifier_key_bytes, verifier = load_external_key(
        verifier_signing_key,
        transaction_root=transaction_root,
        label="verifier signing key",
    )
    if evidence_signer == verifier:
        raise ValueError("evidence and verifier signing keys must be distinct")
    return ExternalTrust(
        validated_trust_root,
        evidence_key_path,
        evidence_key_bytes,
        evidence_signer,
        verifier_key_bytes,
        verifier,
    )
