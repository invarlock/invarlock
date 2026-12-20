"""Imported examples and trust profile cases."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from invarlock.evidence_pack_contract import InputIdentity
from invarlock.evidence_pack_integrity import public_key_fingerprint
from tests.evidence_packs._support_publication import _publish


@pytest.fixture()
def imported_example(tmp_path: Path) -> tuple[Path, list[str]]:
    examples = Path(__file__).resolve().parents[2] / "examples"
    for name in ("inputs", "import", "policy", "trusted-inputs"):
        shutil.copytree(examples / name, tmp_path / name)
    for name in ("request.yaml", "rejected-request.yaml"):
        shutil.copyfile(examples / name, tmp_path / name)
    fingerprints = {}
    for name in ("evidence", "verifier"):
        key = Ed25519PrivateKey.generate()
        path = tmp_path / f"{name}.pem"
        path.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
        path.chmod(0o600)
        fingerprints[name] = public_key_fingerprint(key.public_key())
    anchors = json.loads((tmp_path / "trusted-inputs/input-digests.json").read_text())
    return tmp_path, [
        "--policy",
        str(tmp_path / "policy/acceptance.json"),
        "--expected-baseline-artifact",
        anchors["baseline_artifact"],
        "--expected-subject-artifact",
        anchors["subject_artifact"],
        "--expected-schedule",
        anchors["canonical_schedule"],
        "--expected-baseline-runtime",
        "sha256:" + "1" * 64,
        "--expected-subject-runtime",
        "sha256:" + "2" * 64,
        "--expected-signer",
        fingerprints["evidence"],
        "--verifier-signing-key",
        str(tmp_path / "verifier.pem"),
        "--verifier-identity",
        "example-recipient",
    ]


def _verifier_key(path: Path) -> tuple[Path, str]:
    key = ed25519.Ed25519PrivateKey.generate()
    path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    path.chmod(0o600)
    return path, public_key_fingerprint(key.public_key())


def _case(tmp_path: Path) -> dict[str, object]:
    pack, policy, signer, runtimes, _evidence_key, arguments = _publish(tmp_path)
    baseline = arguments["baseline"]
    subject = arguments["subject"]
    dataset = arguments["dataset"]
    assert isinstance(baseline, InputIdentity)
    assert isinstance(subject, InputIdentity)
    assert isinstance(dataset, InputIdentity)
    trust_root = tmp_path / "trust"
    trust_root.mkdir()
    profile_policy = trust_root / "policy.json"
    profile_policy.write_bytes(policy.read_bytes())
    verifier_key, verifier_fingerprint = _verifier_key(trust_root / "verifier.pem")
    request_digest = (
        "sha256:" + hashlib.sha256((pack / "request.json").read_bytes()).hexdigest()
    )
    profile = trust_root / "trust-inputs.json"
    profile.write_text(
        json.dumps(
            {
                "format": "invarlock/trust-inputs-v1",
                "policy": {"path": profile_policy.name},
                "anchors": {
                    "baseline_artifact_digest": baseline.digest,
                    "subject_artifact_digest": subject.digest,
                    "schedule_digest": dataset.digest,
                    "baseline_runtime_digest": runtimes["baseline"],
                    "subject_runtime_digest": runtimes["subject"],
                    "evidence_signer_fingerprint": signer,
                    "request_digest": request_digest,
                },
                "verifier": {
                    "identity": "invarlock-verifier/release",
                    "signing_key_path": verifier_key.name,
                },
                "allow_installed_scorers": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "pack": pack,
        "policy": profile_policy,
        "signer": signer,
        "runtimes": runtimes,
        "baseline": baseline,
        "subject": subject,
        "dataset": dataset,
        "profile": profile,
        "verifier_key": verifier_key,
        "verifier_fingerprint": verifier_fingerprint,
        "request_digest": request_digest,
    }
