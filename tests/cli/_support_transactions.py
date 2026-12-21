"""Imported examples and trust profile cases."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from invarlock.evidence_pack_contract import InputIdentity
from tests._support_evidence_pack_signing import write_signing_key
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
        _, fingerprints[name] = write_signing_key(tmp_path / f"{name}.pem")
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


def _verify_arguments(
    evidence: Path,
    *,
    policy: object,
    anchors: dict[str, str],
    runtimes: dict[str, object],
    evidence_fingerprint: str,
    receipt: Path,
    verifier_key: Path,
    verifier_identity: str = "invarlock-verifier/fixture",
) -> list[str]:
    return [
        "verify",
        str(evidence),
        "--policy",
        str(policy),
        "--expected-baseline-artifact",
        anchors["baseline"],
        "--expected-subject-artifact",
        anchors["subject"],
        "--expected-schedule",
        anchors["dataset"],
        "--expected-baseline-runtime",
        str(runtimes["baseline"]),
        "--expected-subject-runtime",
        str(runtimes["subject"]),
        "--expected-signer",
        evidence_fingerprint,
        "--receipt",
        str(receipt),
        "--verifier-signing-key",
        str(verifier_key),
        "--verifier-identity",
        verifier_identity,
    ]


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
    verifier_key, verifier_fingerprint = write_signing_key(trust_root / "verifier.pem")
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
