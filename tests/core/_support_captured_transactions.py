"""Captured evaluation requests, mutations and verifier inputs."""

from __future__ import annotations

import hashlib
import json

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from invarlock import captured_contracts as contract
from invarlock.core.evaluation_request import load_evaluation_request
from invarlock.evaluation_record_contracts.contracts import digest
from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.evidence_pack_integrity import public_key_fingerprint


def _request(tmp_path, baseline, subject, policy, *, pin=False):
    (tmp_path / "baseline.json").write_bytes(canonical_json_bytes(baseline))
    (tmp_path / "subject.json").write_bytes(canonical_json_bytes(subject))
    (tmp_path / "policy.json").write_bytes(canonical_json_bytes(policy))
    baseline_pin = f"\n    expected_run_digest: {digest(baseline)}" if pin else ""
    subject_pin = f"\n    expected_run_digest: {digest(subject)}" if pin else ""
    request = tmp_path / "request.yaml"
    request.write_text(
        "format_version: invarlock/evaluation-request-v2\n"
        "execution:\n  mode: captured\n"
        "comparison:\n"
        "  baseline:\n"
        "    path: baseline.json\n"
        "    adapter: invarlock"
        f"{baseline_pin}\n"
        "  subject:\n"
        "    path: subject.json\n"
        "    adapter: invarlock"
        f"{subject_pin}\n"
        "  policy: policy.json\n"
        "output:\n  evidence: evidence\n",
        encoding="utf-8",
    )
    return load_evaluation_request(request)


def _key(tmp_path):
    path = tmp_path / "signing-key.pem"
    path.write_bytes(
        Ed25519PrivateKey.generate().private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return path


def _replace(path, raw):
    path.chmod(0o600)
    path.write_bytes(raw)


def _rebind(pack, key):
    manifest = json.loads((pack / "manifest.json").read_bytes())
    payloads = {name: (pack / name).read_bytes() for name in contract.PAYLOADS.values()}
    for role, name in contract.PAYLOADS.items():
        manifest["files"][role]["digest"] = contract.sha(payloads[name])
    manifest["request_digest"] = manifest["files"]["request"]["digest"]
    manifest["comparison_id"] = digest(
        {
            "kind": "captured",
            "request_digest": manifest["request_digest"],
            "baseline_run_digest": manifest["files"]["baseline"]["digest"],
            "subject_run_digest": manifest["files"]["subject"]["digest"],
            "policy_digest": manifest["files"]["policy"]["digest"],
        }
    )
    ledger = contract.checksums(payloads)
    manifest["checksums_sha256_digest"] = hashlib.sha256(ledger).hexdigest()
    raw = canonical_json_bytes(manifest)
    _replace(pack / "checksums.sha256", ledger)
    _replace(pack / "manifest.json", raw)
    _replace(
        pack / "manifest.signature.json",
        canonical_json_bytes(contract.manifest_signature(raw, key)),
    )


def _private_key(tmp_path, name="verifier.pem"):
    path = tmp_path / name
    key = Ed25519PrivateKey.generate()
    path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return path, public_key_fingerprint(key.public_key())


def _anchors(request):
    manifest = json.loads((request.evidence / "manifest.json").read_text())
    normalized = json.loads((request.evidence / "request.json").read_text())
    baseline = json.loads((request.evidence / "records/baseline.json").read_text())
    subject = json.loads((request.evidence / "records/subject.json").read_text())
    return {
        "baseline": digest(baseline),
        "subject": digest(subject),
        "request": digest(normalized),
        "signer": manifest["signing_key_fingerprint"],
    }
