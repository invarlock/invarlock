"""Signed captured example and receipt reader using test-only signing material."""

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from invarlock import captured_verification as verification
from invarlock.captured_evidence_publication import publish_captured_evidence
from invarlock.evaluation_comparison.comparison import compare_runs
from invarlock.evaluation_record_contracts.contracts import digest
from invarlock.evaluation_records.templates import example_project
from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.evidence_pack_integrity import public_key_fingerprint


@pytest.fixture
def handoff(tmp_path):
    baseline, subject, policy = example_project("classification")
    # RFC 8032 section 7.1 test seed, never a production key.
    key = Ed25519PrivateKey.from_private_bytes(
        bytes.fromhex(
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"
        )
    )
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    key_path = tmp_path / "test-only.pem"
    key_path.write_bytes(pem)
    policy_path = tmp_path / "policy.json"
    policy_path.write_bytes(canonical_json_bytes(policy))
    normalized = {
        "format": "invarlock/evaluation-request-v2",
        "execution": {"mode": "captured"},
        "comparison": {
            "baseline": {"adapter": "invarlock", "run_digest": digest(baseline)},
            "subject": {"adapter": "invarlock", "run_digest": digest(subject)},
            "policy_digest": digest(policy),
        },
    }
    pack = tmp_path / "evidence"
    publish_args = {
        "baseline": baseline,
        "subject": subject,
        "policy": policy,
        "comparison": compare_runs(baseline, subject, policy),
        "normalized_request": normalized,
        "request_digest": digest(normalized),
        "signing_key_path": key_path,
        "unsigned": False,
    }
    publish_captured_evidence(pack, **publish_args)
    kwargs = {
        "policy_path": policy_path,
        "expected_baseline_run": digest(baseline),
        "expected_subject_run": digest(subject),
        "expected_request_digest": digest(normalized),
        "expected_signer": public_key_fingerprint(key.public_key()),
        "receipt_path": tmp_path / "receipt.json",
        "verifier_signing_key_path": key_path,
        "verifier_identity": "test-verifier",
    }
    return pack, kwargs, publish_args, key, pem


def _read_receipt(handoff, **overrides):
    pack, kwargs, _, key, _ = handoff
    return verification.verify_captured_receipt(
        kwargs["receipt_path"],
        pack,
        **{
            **{
                name: kwargs[name]
                for name in (
                    "policy_path",
                    "expected_baseline_run",
                    "expected_subject_run",
                    "expected_request_digest",
                    "expected_signer",
                )
            },
            "expected_verifier_identity": "test-verifier",
            "expected_verifier_fingerprint": public_key_fingerprint(key.public_key()),
            **overrides,
        },
    )
