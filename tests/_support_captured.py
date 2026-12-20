"""Build paired captured requests, service identities and independent trust profiles."""

from __future__ import annotations

import hashlib
import json

from invarlock import engine
from tests._support_evidence_pack_signing import write_signing_key


def _bytes(value):
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode()


def _digest(value):
    return "sha256:" + hashlib.sha256(_bytes(value)).hexdigest()


def _key(path):
    """Write a fresh signing key and return only its public fingerprint."""
    return write_signing_key(path)[1]


def _inputs(root):
    baseline = engine.make_run(
        [
            {"id": str(i), "input": "question", "expected": "yes", "output": "yes"}
            for i in range(4)
        ],
        source={"name": "test", "version": "1"},
        run_id="baseline",
        artifact_digest="sha256:" + "a" * 64,
    )
    subject = {**baseline, "run_id": "subject"}
    policy = {
        "format": "invarlock/comparison-policy-v1",
        "metrics": [
            {
                "name": "accuracy",
                "kind": "exact_match",
                "configuration": {},
                "direction": "higher",
                "unit": "score",
                "aggregation": "mean",
                "minimum_count": 2,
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
            "baseline": {
                "path": "baseline.json",
                "adapter": "invarlock",
                "expected_run_digest": _digest(baseline),
            },
            "subject": {
                "path": "subject.json",
                "adapter": "invarlock",
                "expected_run_digest": _digest(subject),
            },
            "policy": "policy.json",
        },
        "output": {"evidence": "artifacts/evidence"},
    }
    for name, value in (
        ("baseline", baseline),
        ("subject", subject),
        ("policy", policy),
        ("request", request),
    ):
        (root / f"{name}.json").write_bytes(_bytes(value))
    return request, baseline, subject, policy


def _profile(root, request, baseline, subject, policy, signer):
    verifier = _key(root / "verifier.pem")
    normalized = engine.normalize_captured_request(
        request, baseline=baseline, subject=subject, policy=policy
    )
    profile = {
        "format": "invarlock/trust-inputs-v2",
        "kind": "captured",
        "policy": {"path": "policy.json"},
        "anchors": {
            "baseline_run_digest": _digest(baseline),
            "subject_run_digest": _digest(subject),
            "request_digest": _digest(normalized),
            "evidence_signer_fingerprint": signer,
        },
        "verifier": {"identity": "test-verifier", "signing_key_path": "verifier.pem"},
    }
    (root / "trust.json").write_bytes(_bytes(profile))
    return profile, verifier


def hosted_identity():
    """Return a new mutable service description for one captured run."""
    return {
        "kind": "hosted_service",
        "provider": "example-provider",
        "service": "responses",
        "deployment": "production",
        "requested_model": "model-alias",
        "observed_model": None,
        "exposed_revision": None,
        "configuration": {"temperature": 0},
        "configuration_digest": _digest({"temperature": 0}),
        "harness": {
            "name": "evaluator",
            "version": "1.0",
            "source_digest": _digest("source"),
        },
        "observation_window": {
            "started_at": "2026-01-01T00:00:00Z",
            "ended_at": "2026-01-01T00:01:00Z",
        },
    }
