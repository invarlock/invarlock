"""Both evaluator bridges enforce the same trust and command boundaries."""

import json
from pathlib import Path

import pytest

from examples.integrations.evaluator_transaction import completion, transaction
from tests._support_scripts import load_script

_HARNESS = (
    Path(__file__).resolve().parents[2]
    / "examples/integrations/lm-evaluation-harness/example.py"
)


@pytest.fixture
def bridge(request):
    if request.param == "evaluator":
        return transaction
    return load_script("lm_eval_example", _HARNESS)


@pytest.mark.parametrize("bridge", ["evaluator", "harness"], indirect=True)
@pytest.mark.parametrize(
    "target, message",
    [
        ("linked_attestation", "build attestation must not be a symlink"),
        ("build_attestation", "build attestation must remain outside"),
        ("trust_root", "trust root must remain outside"),
        ("evidence_signing_key", "evidence signing key must remain outside"),
        ("verifier_signing_key", "verifier signing key must remain outside"),
        ("builder_public_key", "builder public key must remain outside"),
    ],
)
def test_trust_paths_rejected_before_reading_keys(tmp_path, bridge, target, message):
    root = tmp_path / "transaction"
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    paths = {
        "evidence_signing_key": tmp_path / "evidence.pem",
        "verifier_signing_key": tmp_path / "verifier.pem",
        "builder_public_key": tmp_path / "builder.pub",
        "trust_root": tmp_path / "trust",
        "build_attestation": tmp_path / "attestation.json",
    }
    if target == "linked_attestation":
        paths["build_attestation"].symlink_to(root / "attestation.json")
    else:
        paths[target] = root / paths[target].name

    with pytest.raises(bridge.BridgeError, match=message):
        bridge.complete(
            root,
            prepared,
            "sha256:" + "1" * 64,
            source_commit="2" * 40,
            base_image_id="sha256:" + "3" * 64,
            **paths,
            **({"selected": "inspect-ai"} if bridge is transaction else {}),
        )

    assert not root.exists()
    assert not paths["trust_root"].exists()


@pytest.mark.parametrize("allow_policy_fail", [False, True])
def test_only_verification_may_return_a_policy_rejection(tmp_path, allow_policy_fail):
    commands = []

    def run_cli(command, *, allow_policy_failure):
        commands.append((command[3:], allow_policy_failure))

    root = tmp_path / "transaction"
    request = root / "request.yaml"
    evidence_key = tmp_path / "signer.pem"
    trust = tmp_path / "trust" / "inputs.json"
    evidence, receipt, report = completion.run_commands(
        root,
        request_path=request,
        evidence_signing_key=evidence_key,
        trust_path=trust,
        allow_policy_fail=allow_policy_fail,
        run_cli=run_cli,
    )

    assert commands == [
        (
            ["evaluate", str(request), "--signing-key", str(evidence_key), "--json"],
            False,
        ),
        (
            [
                "verify",
                str(evidence),
                "--trust-profile",
                str(trust),
                "--receipt",
                str(receipt),
                "--json",
            ],
            allow_policy_fail,
        ),
        (["report", str(evidence), "--html", str(report)], False),
    ]


@pytest.mark.parametrize("failure", ["evaluate", "verify"])
def test_failed_handoff_stops_before_report(tmp_path, failure):
    commands = []

    def run_cli(command, *, allow_policy_failure):
        step = command[3]
        commands.append(step)
        if step == failure:
            raise transaction.BridgeError("invalid evidence")

    with pytest.raises(transaction.BridgeError, match="invalid evidence"):
        completion.run_commands(
            tmp_path,
            request_path=tmp_path / "request.yaml",
            evidence_signing_key=tmp_path / "signing.pem",
            trust_path=tmp_path / "trust.json",
            allow_policy_fail=True,
            run_cli=run_cli,
        )

    assert commands == (
        ["evaluate"] if failure == "evaluate" else ["evaluate", "verify"]
    )


@pytest.mark.parametrize("bridge", ["evaluator", "harness"], indirect=True)
@pytest.mark.parametrize(
    "field, value",
    [
        ("verification_status", False),
        ("integrity_ok", 1),
        ("ok", 1),
        ("policy_verdict", "fail"),
    ],
)
def test_bridge_requires_consistent_typed_verification_even_when_rejection_allowed(
    tmp_path, bridge, field, value
):
    reports = tmp_path / "reports"
    reports.mkdir()
    evaluation = {
        "metric": "exact_match",
        "verdict": "pass",
        "baseline": {"mean_score": 0.8},
        "subject": {"mean_score": 0.9},
        "comparison": {"value": 10.0},
    }
    (reports / "evaluation.report.json").write_text(json.dumps(evaluation))
    verdict = {
        "policy_verdict": "pass",
        "ok": True,
        "integrity_ok": True,
        "verification_status": 0,
    }
    verdict[field] = value
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"statement": {"verdict": verdict}}))
    report = tmp_path / "report.html"
    report.touch()
    with pytest.raises(bridge.BridgeError, match="coherent result"):
        bridge.validate_completed_outputs(
            tmp_path, receipt, report, require_policy_pass=False
        )
