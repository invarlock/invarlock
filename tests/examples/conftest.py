"""Signed public inputs for the ModelKit recipient tests."""

from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


@pytest.fixture(scope="session")
def copy_modelkit_handoff(tmp_path_factory):
    """Sign once per worker and copy public inputs into each test workspace."""
    from examples.run_acceptance_handoff import run_handoff

    template = tmp_path_factory.mktemp("modelkit-inputs") / "handoff-template"
    # Use pytest's canonical temporary root. The system temp path may be a symlink.
    with TemporaryDirectory(dir=template.parent) as directory:
        source = Path(directory) / "transaction"
        run_handoff(source)
        # Discard signing keys and negative probes with the source workspace.
        for name in (
            "handoff/artifacts",
            "handoff/evidence",
            "handoff/policy",
            "recipient/trust",
        ):
            shutil.copytree(source / name, template / name)
        for name in (
            "handoff/acceptance.dsse.json",
            "handoff/verification.receipt.json",
            "recipient/policy.json",
        ):
            shutil.copy2(source / name, template / name)

    def copy(destination: Path) -> Path:
        return shutil.copytree(template, destination)

    return copy


@pytest.fixture
def modelkit_request(tmp_path, copy_modelkit_handoff):
    """Build the common recipient request against this test's private copy."""
    from examples.integrations import modelkit_real_journey as journey
    from invarlock.core.checkpoint_identity import checkpoint_tree_sha256

    source = copy_modelkit_handoff(tmp_path / "source")
    incoming = source / "handoff"
    recipient = source / "recipient"
    anchors = journey.read_json(recipient / "trust/technical-anchors.json")
    return {
        "format": "invarlock/example-modelkit-recipient-v1",
        "sides": {
            role: {
                "candidate": str(incoming / "artifacts" / role),
                "content_digest": checkpoint_tree_sha256(incoming / "artifacts" / role),
            }
            for role in ("baseline", "subject")
        },
        "evidence": str(incoming / "evidence"),
        "technical_policy": str(incoming / "policy/acceptance.json"),
        "technical_anchors": {
            key: anchors[key]
            for key in (
                "artifact_digests",
                "schedule_digest",
                "runtime_digests",
                "evidence_signer_fingerprint",
            )
        },
        "envelope": str(incoming / "acceptance.dsse.json"),
        "recipient_policy": str(recipient / "policy.json"),
        "trusted_public_keys": {
            anchors["envelope_signer_fingerprint"]: str(
                recipient / "trust/envelope-signer.public.pem"
            )
        },
    }
