"""Captured corpus and publication arguments."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from invarlock import captured_verification as verification
from invarlock.core.evaluation_request import load_evaluation_request

CORPUS_PATH = (
    Path(__file__).parents[1] / "fixtures/evaluation_contracts/captured-v2.json"
)
CORPUS_BYTES = CORPUS_PATH.read_bytes()
CORPUS = json.loads(CORPUS_BYTES)


def _canonical(value):
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode()


def _sha(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _raw(name):
    return CORPUS["artifacts"][name]["bytes"].encode()


def _value(name):
    return json.loads(_raw(name))


def _digest(name):
    return CORPUS["artifacts"][name]["digest"]


def _key(role):
    return Ed25519PrivateKey.from_private_bytes(
        bytes.fromhex(CORPUS["test_keys"][role]["seed_hex"])
    )


def _pem(role):
    return _key(role).private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


def _write(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def _pack(root, name="pass", *, unsigned=False, request_b=False):
    pack = root / "pack"
    payloads = dict(CORPUS["cases"][name]["payloads"])
    control = "b" if request_b else name
    if request_b:
        payloads["request.json"] = "request-b.json"
    payloads["manifest.json"] = (
        f"manifest-{control}{'-unsigned' if unsigned else ''}.json"
    )
    payloads["checksums.sha256"] = f"ledger-{control}.sha256"
    if not unsigned:
        payloads["manifest.signature.json"] = f"signature-{control}.json"
    for path, artifact in payloads.items():
        _write(pack / path, _raw(artifact))
    return pack


def _verify_options(root, name="pass"):
    _write(root / "approved-policy.json", _raw("policy.json"))
    identity = _value(f"identity-{name}.json")
    return {
        "policy_path": root / "approved-policy.json",
        "expected_baseline_run": identity["baseline_run_digest"],
        "expected_subject_run": identity["subject_run_digest"],
        "expected_request_digest": identity["request_digest"],
        "expected_signer": CORPUS["test_keys"]["signer"]["fingerprint"],
        "receipt_path": root / "receipt.json",
        "verifier_signing_key_path": None,
        "verifier_signing_key_bytes": _pem("verifier"),
        "verifier_identity": "reviewed-verifier",
    }


def _authenticate(pack, options):
    return verification.verify_captured_receipt(
        options["receipt_path"],
        pack,
        **{
            name: options[name]
            for name in (
                "policy_path",
                "expected_baseline_run",
                "expected_subject_run",
                "expected_request_digest",
                "expected_signer",
            )
        },
        expected_verifier_identity="reviewed-verifier",
        expected_verifier_fingerprint=CORPUS["test_keys"]["verifier"]["fingerprint"],
    )


def _resign_receipt(path, receipt):
    receipt["signature"]["value"] = base64.b64encode(
        _key("verifier").sign(_canonical(receipt["statement"]))
    ).decode()
    _write(path, _canonical(receipt))


def _rebind(pack):
    manifest = json.loads((pack / "manifest.json").read_bytes())
    for ref in manifest["files"].values():
        ref["digest"] = _sha((pack / ref["path"]).read_bytes())
    manifest["request_digest"] = manifest["files"]["request"]["digest"]
    manifest["comparison_id"] = _sha(
        _canonical(
            {
                "kind": "captured",
                "request_digest": manifest["request_digest"],
                "baseline_run_digest": manifest["files"]["baseline"]["digest"],
                "subject_run_digest": manifest["files"]["subject"]["digest"],
                "policy_digest": manifest["files"]["policy"]["digest"],
            }
        )
    )
    ledger = "".join(
        f"{ref['digest'][7:]}  {ref['path']}\n"
        for ref in sorted(manifest["files"].values(), key=lambda ref: ref["path"])
    ).encode()
    manifest["checksums_sha256_digest"] = _sha(ledger)[7:]
    raw = _canonical(manifest)
    signature = _value("signature-pass.json")
    signature["signature"]["value"] = base64.b64encode(
        _key("signer").sign(raw)
    ).decode()
    _write(pack / "manifest.json", raw)
    _write(pack / "checksums.sha256", ledger)
    _write(pack / "manifest.signature.json", _canonical(signature))


def _request(root, *, request_b=False, output="evidence"):
    for name in ("baseline", "subject", "policy"):
        _write(
            root / f"{name}.json",
            _raw("subject-pass.json" if name == "subject" else f"{name}.json"),
        )
    authored = _value("authored-b.json" if request_b else "authored-pass.json")
    authored["output"]["evidence"] = output
    _write(root / "request.json", _canonical(authored))
    _write(root / "signer.pem", _pem("signer"))
    return load_evaluation_request(root / "request.json")


@pytest.fixture
def publication_args(tmp_path):
    key = tmp_path / "signer.pem"
    key.write_bytes(_pem("signer"))
    return {
        "baseline": _value("baseline.json"),
        "subject": _value("subject-pass.json"),
        "policy": _value("policy.json"),
        "comparison": _value("comparison-pass.json"),
        "normalized_request": _value("request-pass.json"),
        "request_digest": _digest("request-pass.json"),
        "signing_key_path": key,
        "unsigned": False,
    }
