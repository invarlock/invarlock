"""Replay Harness references with pins from independent recipient inputs."""

from __future__ import annotations

from invarlock.cli.app import app


def receipt_options(reference, prepared, *, roles=("baseline", "subject")):
    return {
        "policy_path": prepared / "policy.json",
        "expected_run_digests": {
            side: reference["anchors"][f"{side}_run_digest"] for side in roles
        },
        "expected_request_digest": reference["anchors"]["request_digest"],
        "expected_pack_signer_fingerprint": reference["signer_fingerprint"],
        "expected_verifier_identity": reference["retained_verifier"]["identity"],
        "expected_verifier_fingerprint": reference["retained_verifier"][
            "signing_key_fingerprint"
        ],
        "expected_trust_profile_digest": reference["retained_verifier"][
            "trust_profile_digest"
        ],
    }


def run_reference_verifier(
    runner, evidence, reference, prepared, *, receipt, key, identity
):
    return runner.invoke(
        app,
        [
            "verify",
            str(evidence),
            "--policy",
            str(prepared / "policy.json"),
            "--expected-baseline-run",
            reference["anchors"]["baseline_run_digest"],
            "--expected-subject-run",
            reference["anchors"]["subject_run_digest"],
            "--expected-request-digest",
            reference["anchors"]["request_digest"],
            "--expected-signer",
            reference["signer_fingerprint"],
            "--receipt",
            str(receipt),
            "--verifier-signing-key",
            str(key),
            "--verifier-identity",
            identity,
            "--json",
        ],
    )


def run_reference_report(runner, evidence, report_path):
    return runner.invoke(app, ["report", str(evidence), "--html", str(report_path)])
