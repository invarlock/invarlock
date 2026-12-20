"""Build isolated evidence sets and independent recipient inputs for tests."""

from __future__ import annotations

import json

from cryptography.hazmat.primitives import serialization

from invarlock.captured_contracts import sha
from invarlock.captured_evidence_publication import publish_captured_evidence
from invarlock.captured_normalization import (
    captured_request_digest,
    normalize_captured_request,
)
from invarlock.evaluation_comparison.comparison import compare_runs
from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.evidence_pack_integrity import public_key_fingerprint
from invarlock.evidence_sets.contracts import (
    SCOPE,
    STATISTICAL_SCOPE,
    write_evidence_set_index,
)
from invarlock.evidence_sets.verification import shared_captured_inputs
from tests.judge_measurements.support import (
    KEY,
    VERIFIER_KEY,
    _publish,
)


def write(path, value):
    path.write_bytes(canonical_json_bytes(value))


def fixture(
    tmp_path,
    *,
    role="required",
    incomplete=False,
    captured_minimum=1,
    captured_change=None,
):
    root = tmp_path / "set"
    root.mkdir()
    staging = tmp_path / "judge-source"
    staging.mkdir()
    publication, judge_policy = _publish(staging, role=role, incomplete=incomplete)
    publication.path.rename(root / "judge")
    trust = tmp_path / "trust"
    trust.mkdir()
    judge_policy.rename(trust / "judge.json")
    baseline = json.loads((root / "judge/baseline_run.json").read_text())
    subject = json.loads((root / "judge/subject_run.json").read_text())
    if captured_change:
        captured_change(baseline, subject)
    policy = {
        "format": "invarlock/comparison-policy-v1",
        "metrics": [
            {
                "name": "exact",
                "kind": "exact_match",
                "configuration": {},
                "direction": "higher",
                "unit": "score",
                "aggregation": "mean",
                "minimum_count": captured_minimum,
                "maximum_regression": 1,
                "maximum_interval_width": 2,
            }
        ],
        "slices": [],
    }
    request = {
        "format_version": "invarlock/evaluation-request-v2",
        "execution": {"mode": "captured"},
        "comparison": {
            "baseline": {"path": "baseline.json", "adapter": "invarlock"},
            "subject": {"path": "subject.json", "adapter": "invarlock"},
            "policy": "policy.json",
        },
        "output": {"evidence": "evidence"},
    }
    normalized = normalize_captured_request(
        request, baseline=baseline, subject=subject, policy=policy
    )
    request_digest = captured_request_digest(normalized)
    evidence_key = trust / "evidence-key.pem"
    evidence_key.write_bytes(
        KEY.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    evidence_key.chmod(0o600)
    key = trust / "key.pem"
    key.write_bytes(
        VERIFIER_KEY.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    key.chmod(0o600)
    publish_captured_evidence(
        root / "deterministic",
        baseline=baseline,
        subject=subject,
        policy=policy,
        comparison=compare_runs(baseline, subject, policy),
        request_digest=request_digest,
        signing_key_path=evidence_key,
        unsigned=False,
        normalized_request=normalized,
    )
    shared = shared_captured_inputs({"baseline": baseline, "subject": subject})
    write(trust / "policy.json", policy)
    write(
        trust / "captured.json",
        {
            "format": "invarlock/trust-inputs-v2",
            "kind": "captured",
            "policy": {"path": "policy.json"},
            "anchors": {
                "baseline_run_digest": shared["baseline_run_sha256"],
                "subject_run_digest": shared["subject_run_sha256"],
                "request_digest": request_digest,
                "evidence_signer_fingerprint": public_key_fingerprint(KEY.public_key()),
            },
            "verifier": {"identity": "recipient", "signing_key_path": "key.pem"},
        },
    )
    index = write_evidence_set_index(root, deterministic="deterministic", judge="judge")
    composition = {
        "format": "invarlock/evidence-set-recipient-policy-v1",
        "scope": SCOPE,
        "index_sha256": sha(index.read_bytes()),
        "shared_inputs": shared,
        "members": {
            name: {
                "kind": kind,
                "trust_profile": filename,
                "trust_profile_sha256": sha((trust / filename).read_bytes()),
                "role": "required",
            }
            for name, kind, filename in [
                ("deterministic", "captured", "captured.json"),
                ("judge", "judge", "judge.json"),
            ]
        },
        "decision_rule": "all-required-components-pass",
        "statistical_scope": STATISTICAL_SCOPE,
    }
    write(trust / "composition.json", composition)
    return root, trust / "composition.json"
