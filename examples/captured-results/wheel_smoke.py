"""Exercise installed evaluation, independent verification, reports and rejection."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, cast
from zipfile import ZipFile

from invarlock.engine import (
    CLIENT_REVIEW_CONTEXT_FORMAT_V2,
    CapturedTrustInputs,
    ReceiptVerification,
    captured_request_digest,
    load_run,
    load_trust_inputs,
    normalize_captured_request,
    run_digest,
    verify_signed_verification_receipt,
)
from invarlock.evidence_pack_contract import canonical_json_bytes


def _evidence_bytes(evidence: Path) -> dict[Path, bytes]:
    return {
        p.relative_to(evidence): p.read_bytes()
        for p in evidence.rglob("*")
        if p.is_file()
    }


def _verify_receipt(
    receipt_path: Path,
    evidence: Path,
    anchors: CapturedTrustInputs,
    verifier_fingerprint: str,
) -> ReceiptVerification:
    return verify_signed_verification_receipt(
        receipt_path,
        evidence,
        policy_path=anchors.policy_path,
        expected_run_digests=dict(anchors.expected_run_digests),
        expected_request_digest=anchors.expected_request_digest,
        expected_pack_signer_fingerprint=anchors.expected_signer_fingerprint,
        expected_verifier_identity=anchors.verifier_identity,
        expected_verifier_fingerprint=verifier_fingerprint,
        expected_trust_profile_digest=anchors.profile_digest,
    )


def check_client_handoff(
    command, environment, root, evidence, profile, receipt_path, *, expected
):
    """Run the delivered guide after extraction, using preapproved external inputs."""
    name = "accepted-handoff" if expected == 0 else "rejected-handoff"
    context = root / f"{name}-context.json"
    context.write_text(
        json.dumps(
            {
                "format": CLIENT_REVIEW_CONTEXT_FORMAT_V2,
                "title": "Installed recipient handoff fixture",
                "review_date": "2026-10-27",
                "byline": "Fixture review owner",
                "context": [["Purpose", "Qualify an offline evidence handoff"]],
                "intended_use": "Offline package validation",
                "excluded_uses": "Release approval and production traffic",
                "decision_conditions": "Independent recipient verification and owner review",
                "decision_state": "pending",
                "next_action": "Review the independently verified result before deciding on release.",
            }
        )
    )
    package = root / name
    build = subprocess.run(
        [
            *command,
            "report",
            str(evidence),
            "--review-context",
            str(context),
            "--package",
            str(package),
            "--retained-receipt",
            str(receipt_path),
            "--json",
        ],
        cwd=root,
        env=environment,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(build.stdout)["recipient_verification"] == "not_performed"
    extracted = root / (name + "-extracted")
    with ZipFile(package / "handoff.zip") as archive:
        archive.extractall(extracted)
    originals = _evidence_bytes(extracted / "evidence")
    guide = (extracted / "verification.md").read_text()
    commands = re.findall(r"```sh\n(.*?)```", guide, flags=re.DOTALL)
    verify_command = next(
        text for text in commands if "invarlock verify ./evidence" in text
    )
    result_dir = root / (name + "-recipient")
    env = dict(environment, TRUST_PROFILE=str(profile), RESULT_DIR=str(result_dir))
    env["PATH"] = str(Path(command[0]).parent) + os.pathsep + env.get("PATH", "")
    verified = subprocess.run(
        ["/bin/sh", "-c", verify_command],
        cwd=extracted,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert verified.returncode == expected, verified.stdout + verified.stderr
    value = json.loads((result_dir / "verification.result.json").read_text())
    assert value["integrity_ok"] is True and value["replay_status"] == "completed"
    assert value["ok"] is (expected == 0)
    anchors = load_trust_inputs(profile)
    assert isinstance(anchors, CapturedTrustInputs)
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    from invarlock.evidence_pack_integrity import public_key_fingerprint

    key = serialization.load_pem_private_key(
        anchors.verifier_signing_key_bytes, password=None
    )
    checked = _verify_receipt(
        result_dir / "verification.receipt.json",
        extracted / "evidence",
        anchors,
        public_key_fingerprint(cast(Ed25519PublicKey, key.public_key())),
    )
    assert checked.ok, checked.errors
    assert originals == _evidence_bytes(extracted / "evidence")
    print(
        f"{name}: extracted package guide, independent receipt and unchanged evidence pass"
    )


def _write_trust(root: Path, example: str, signer_fingerprint: str) -> Path:
    project = root / example
    request = json.loads((project / "request.yaml").read_bytes())
    baseline = load_run(project / "inputs/baseline.json")
    subject = load_run(project / "inputs/subject.json")
    policy = json.loads((project / "policy.json").read_bytes())
    request_digest = captured_request_digest(
        normalize_captured_request(
            request,
            baseline=baseline,
            subject=subject,
            policy=policy,
        )
    )
    profile = {
        "format": "invarlock/trust-inputs-v2",
        "kind": "captured",
        "policy": {"path": f"{example}/policy.json"},
        "anchors": {
            "baseline_run_digest": run_digest(baseline),
            "subject_run_digest": run_digest(subject),
            "request_digest": request_digest,
            "evidence_signer_fingerprint": signer_fingerprint,
        },
        "verifier": {
            "identity": "core-wheel-smoke",
            "signing_key_path": "verifier/private.pem",
        },
    }
    path = root / f"{example}-trust.json"
    path.write_bytes(canonical_json_bytes(profile))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", default="invarlock")
    args = parser.parse_args()
    executable = shutil.which(args.cli)
    if executable is None:
        raise SystemExit(
            "Install the candidate wheel and supply its invarlock executable"
        )
    command = [str(Path(executable).absolute())]
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment.pop("INVARLOCK_SIGNING_KEY", None)
    environment["PYTHONSAFEPATH"] = "1"
    with tempfile.TemporaryDirectory(prefix="invarlock-captured-smoke-") as directory:
        root = Path(directory).resolve()

        def run(*arguments: str, expected: int = 0) -> str:
            result = subprocess.run(
                [*command, *arguments],
                cwd=root,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != expected:
                raise RuntimeError(
                    f"{arguments[0]} returned {result.returncode}, expected {expected}: "
                    f"{result.stdout}{result.stderr}"
                )
            return result.stdout.strip()

        signer = json.loads(run("evaluate", "--keygen", "signer", "--json"))["details"]
        verifier = json.loads(run("evaluate", "--keygen", "verifier", "--json"))[
            "details"
        ]

        def signed_evaluation(request: str, *options: str, expected: int = 0) -> str:
            return run(
                "evaluate",
                request,
                "--signing-key",
                signer["private_key"],
                *options,
                expected=expected,
            )

        def verify(
            evidence: str, profile: Path, receipt: str, *, expected: int
        ) -> dict[str, Any]:
            result: dict[str, Any] = json.loads(
                run(
                    "verify",
                    evidence,
                    "--trust-profile",
                    str(profile),
                    "--receipt",
                    receipt,
                    "--json",
                    expected=expected,
                )
            )
            return result

        for example in ("classification", "extraction", "judge"):
            run("evaluate", "--init", example, "--example", example, "--json")
            profile = _write_trust(root, example, signer["public_key_fingerprint"])
            request = f"{example}/request.yaml"
            created = json.loads(signed_evaluation(request, "--json"))
            assert created["format_version"] == "invarlock/evaluation-result-v2"
            assert created["kind"] == "captured" and created["ok"] is True
            assert created["decision"] == created["policy_verdict"] == "pass"
            assert created["authentication"] == "signed"
            evidence = Path(created["evidence"])
            assert evidence.is_dir()
            original = _evidence_bytes(evidence)
            signed_evaluation(request, "--json", expected=2)
            receipt_path = root / f"{example}.receipt.json"
            verified = verify(str(evidence), profile, str(receipt_path), expected=0)
            assert verified["format_version"] == "invarlock/evidence-pack-verify-v2"
            assert verified["kind"] == "captured" and verified["ok"] is True
            assert (
                verified["integrity_ok"] is True
                and verified["replay_status"] == "completed"
            )
            anchors = load_trust_inputs(profile)
            assert isinstance(anchors, CapturedTrustInputs)
            receipt = _verify_receipt(
                receipt_path, evidence, anchors, verifier["public_key_fingerprint"]
            )
            assert receipt.ok, receipt.errors
            assert receipt.statement is not None
            assert (
                receipt.statement["format"]
                == "invarlock/evidence-verification-receipt-v3"
            )
            assert receipt.statement["verification_scope"] == "captured_comparison"
            assert receipt.statement["verdict"]["ok"] is True
            destinations = {
                "html": str(root / f"{example}.html"),
                "markdown": str(root / f"{example}.md"),
                "junit": str(root / f"{example}.xml"),
            }
            options = [
                arg
                for name, path in destinations.items()
                for arg in (f"--{name}", path)
            ]
            report_args = ("report", str(evidence), *options, "--json")
            report = json.loads(run(*report_args))
            assert report == {
                "format_version": "invarlock/evidence-report-v2",
                "kind": "captured",
                "ok": True,
                "pack_manifest_digest": created["pack_manifest_digest"],
                "requested_outputs": destinations,
                "written_outputs": destinations,
                "failed_output": None,
                "errors": [],
            }
            assert all(Path(path).read_bytes() for path in destinations.values())
            assert "InvarLock" in Path(destinations["html"]).read_text()
            assert original == _evidence_bytes(evidence)
            if example == "classification":
                check_client_handoff(
                    command,
                    environment,
                    root,
                    evidence,
                    profile,
                    receipt_path,
                    expected=0,
                )
            run(*report_args, expected=2)
            terminal = signed_evaluation(
                request, "--output", f"{example}/artifacts/text-evidence"
            )
            assert "Independent verification: not performed" in terminal
            assert "Recorded policy result: pass" in terminal
            print(
                f"{example}: installed comparison, signed receipt, text summaries and rendering pass"
            )

        run(
            "evaluate",
            "classification/request.yaml",
            "--unsigned",
            "--output",
            "classification/unsigned",
            "--json",
        )
        unsigned = root / "classification/unsigned"
        rejected_unsigned = verify(
            str(unsigned),
            root / "classification-trust.json",
            "unsigned.receipt.json",
            expected=6,
        )
        assert (
            rejected_unsigned["ok"] is False
            and rejected_unsigned["integrity_ok"] is False
        )
        unsigned_receipt = json.loads((root / "unsigned.receipt.json").read_bytes())[
            "statement"
        ]
        assert unsigned_receipt["verdict"]["ok"] is False
        assert unsigned_receipt["verdict"]["verification_status"] == 6
        assert unsigned_receipt["scoring_assurance"] is None
        assert "unsigned" in run("report", str(unsigned)).lower()

        for name, decision in (
            ("regressed", "regression"),
            ("insufficient", "insufficient_evidence"),
        ):
            run("evaluate", "--init", name, "--example", "classification", "--json")
            policy_path = root / name / "policy.json"
            policy = json.loads(policy_path.read_bytes())
            if name == "regressed":
                subject_path = root / name / "inputs/subject.json"
                subject = json.loads(subject_path.read_bytes())
                for record in subject["records"]:
                    record["output"] = "incorrect"
                subject_path.write_bytes(canonical_json_bytes(subject))
            else:
                policy["metrics"][0]["minimum_count"] = 100
                policy_path.write_bytes(canonical_json_bytes(policy))
            profile = _write_trust(root, name, signer["public_key_fingerprint"])
            result = json.loads(
                signed_evaluation(
                    f"{name}/request.yaml", "--fail-on-policy", "--json", expected=7
                )
            )
            assert result["ok"] is True and result["decision"] == decision
            rejected = verify(
                result["evidence"], profile, f"{name}.receipt.json", expected=7
            )
            assert rejected["ok"] is False and rejected["decision"] == decision
            assert rejected["integrity_ok"] is True
            if name == "regressed":
                check_client_handoff(
                    command,
                    environment,
                    root,
                    Path(result["evidence"]),
                    profile,
                    root / f"{name}.receipt.json",
                    expected=7,
                )

            run("report", result["evidence"], "--junit", f"{name}.xml", "--json")
            assert ("<failure" if name == "regressed" else "<error") in (
                root / f"{name}.xml"
            ).read_text()
        print("regression, integration error and insufficient-evidence exit codes pass")


if __name__ == "__main__":
    main()
