"""Standalone Python substitute for runtime qualification subprocess tests."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

PACK_DIGEST = "sha256:" + "a" * 64
CANARY_PACK_DIGEST = "sha256:" + "b" * 64
TRUST_DIGEST = "sha256:" + "c" * 64
RUNTIME_DIGEST = "sha256:" + "d" * 64


def _arguments() -> list[str]:
    raw_arguments = sys.argv[1:]
    if raw_arguments[:3] == ["-I", "-S", "-c"]:
        mode, target, *remaining = raw_arguments[4:]
        if mode == "module":
            arguments = ["-m", target, *remaining]
        elif mode == "path":
            arguments = [target, *remaining]
        elif mode == "code":
            arguments = ["-c", target, *remaining]
        else:
            raise SystemExit("unsupported fake bootstrap mode")
    else:
        arguments = raw_arguments
    return arguments


def _record_invocation(root: Path, arguments: list[str], stage: str | None) -> None:
    if (
        stage == "container_engine_mutation"
        and arguments[:3] == ["-m", "invarlock", "evaluate"]
        and "--preflight" in arguments
    ):
        engine = Path(shutil.which("docker")).resolve()
        engine.write_text("mutated container engine\n", encoding="utf-8")
    request_mode = None
    if arguments[:3] == ["-m", "invarlock", "evaluate"]:
        request_mode = Path(arguments[3]).stat().st_mode & 0o777
    source = Path.cwd().parent / "source/scripts/runtime_qualification.py"
    with root.joinpath("qualification-log.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "argv0": sys.argv[0],
                    "arguments": arguments,
                    "cwd": os.getcwd(),
                    "engine_path": shutil.which("docker"),
                    "engine_resolved_path": (
                        str(Path(shutil.which("docker")).resolve())
                        if shutil.which("docker")
                        else None
                    ),
                    "pythonpath": os.environ.get("PYTHONPATH"),
                    "request_mode": request_mode,
                    "source_mode": source.stat().st_mode & 0o777,
                }
            )
            + "\n"
        )


def _emit(payload: dict) -> None:
    print(json.dumps(payload))


def _fail_if_requested(stage: str | None, name: str) -> None:
    if stage == name:
        if name == "trust_precheck":
            print("ModuleNotFoundError: No module named 'invarlock'", file=sys.stderr)
        else:
            _emit({"errors": [name + " sentinel"], "ok": False})
        raise SystemExit(3)


def _probe() -> None:
    _emit(
        {
            "distributions": json.loads(
                os.environ["INVARLOCK_CANDIDATE_DISTRIBUTIONS"]
            ),
            "format_version": "invarlock/qualification-candidate-probe-v1",
            "ok": True,
            "providers": [],
        }
    )


def _precheck(arguments: list[str], control: dict, stage: str | None) -> None:
    _fail_if_requested(stage, "trust_precheck")
    _emit(
        {
            "artifact_digests": {
                "baseline": "sha256:" + "3" * 64,
                "subject": "sha256:" + "4" * 64,
            },
            "evidence_signer_fingerprint": "sha256:" + "5" * 64,
            "request_digest": "sha256:" + "7" * 64,
            "format_version": "invarlock/qualification-precheck-v1",
            "ok": True,
            "policy_digest": "sha256:" + "1" * 64,
            "receipt": arguments[arguments.index("--receipt") + 1],
            "runtime_digests": {
                "baseline": RUNTIME_DIGEST,
                "subject": RUNTIME_DIGEST,
            },
            "schedule_digest": "sha256:" + "2" * 64,
            "trust_profile_digest": control.get("precheck_trust", TRUST_DIGEST),
            "verifier_fingerprint": "sha256:" + "6" * 64,
            "verifier_identity": "qualification-verifier",
        }
    )


def _check_receipt(arguments: list[str], control: dict, stage: str | None) -> None:
    canary = "--expected-runtime-image-digest" in arguments
    _fail_if_requested(
        stage, "canary_prerequisite" if canary else "receipt_verification"
    )
    receipt = Path(arguments[arguments.index("--receipt") + 1])
    result = {
        "format_version": "invarlock/qualification-receipt-check-v1",
        "ok": True,
        "pack_manifest_digest": CANARY_PACK_DIGEST if canary else PACK_DIGEST,
        "receipt_sha256": "sha256:" + hashlib.sha256(receipt.read_bytes()).hexdigest(),
        "verifier_fingerprint": "sha256:" + "6" * 64,
    }
    if canary:
        result["runtime_image_digest"] = (
            control.get("canary_runtime_digest")
            or arguments[arguments.index("--expected-runtime-image-digest") + 1]
        )
        result["compatibility"] = control.get("canary_compatibility") or {
            "acceptance": {"kind": "builtin_metric", "metric": "exact_match"},
            "device_classes": {"baseline": "cuda", "subject": "cuda"},
            "providers": {"baseline": "hf_transformers", "subject": "hf_transformers"},
            "task": "text_causal",
        }
    _emit(result)


def _evaluate(arguments: list[str], control: dict, stage: str | None) -> None:
    if "--preflight" in arguments:
        _fail_if_requested(stage, "preflight")
        _emit(
            {
                "format_version": "invarlock/evaluation-preflight-v2",
                "ok": True,
                "output": control.get("preflight_output") or control["evidence"],
                "artifact_digests": {
                    "baseline": "sha256:" + "3" * 64,
                    "subject": "sha256:" + "4" * 64,
                },
                "evidence_signer_fingerprint": "sha256:" + "5" * 64,
                "request_digest": "sha256:" + "7" * 64,
                "policy_digest": "sha256:" + "1" * 64,
                "runtime_image_digests": {
                    "baseline": RUNTIME_DIGEST,
                    "subject": RUNTIME_DIGEST,
                },
                "schedule_digest": "sha256:" + "2" * 64,
            }
        )
    else:
        _fail_if_requested(stage, "evaluation")
        Path(control["evidence"]).mkdir()
        if control.get("binding_mutation") == "request_changed":
            captured_request = Path(arguments[3])
            captured_request.unlink()
            captured_request.write_text("changed request\n", encoding="utf-8")
        published_evidence = control["evidence"]
        if control.get("binding_mutation") == "evaluation_relative":
            published_evidence = Path(published_evidence).name
        elif control.get("binding_mutation") == "evaluation_destination":
            published_evidence = str(
                Path(published_evidence).with_name("other-evidence")
            )
        _emit(
            {
                "evidence": published_evidence,
                "format_version": "invarlock/evaluation-result-v1",
                "ok": True,
                "pack_manifest_digest": PACK_DIGEST,
            }
        )


def _verify(arguments: list[str], control: dict, stage: str | None) -> None:
    _fail_if_requested(stage, "verification")
    receipt = Path(arguments[arguments.index("--receipt") + 1])
    receipt.write_text("signed receipt\n", encoding="utf-8")
    verification = {
        "anchors": {
            "artifact_digests": {
                "baseline": "sha256:" + "3" * 64,
                "subject": "sha256:" + "4" * 64,
            },
            "policy_digest": "sha256:" + "1" * 64,
            "runtime_digests": {
                "baseline": RUNTIME_DIGEST,
                "subject": RUNTIME_DIGEST,
            },
            "schedule_digest": "sha256:" + "2" * 64,
            "signer_fingerprint": "sha256:" + "5" * 64,
        },
        "assurance_status": "verified",
        "authenticity": "pinned",
        "errors": [],
        "format_version": "invarlock/evidence-pack-verify-v1",
        "integrity_ok": True,
        "ok": True,
        "pack_manifest_digest": (
            "sha256:" + "9" * 64
            if control.get("binding_mutation") == "verification_pack"
            else PACK_DIGEST
        ),
        "policy_verdict": "pass",
        "request_digest": "sha256:" + "7" * 64,
        "reports_verified": True,
        "signer_fingerprint": "sha256:" + "5" * 64,
        "signed_receipt": receipt.name,
        "trust_profile_digest": control.get("verified_trust") or TRUST_DIGEST,
        "verifier_fingerprint": "sha256:" + "6" * 64,
        "verifier_identity": "qualification-verifier",
        "verification_scope": "paired_comparison",
        "warnings": [],
    }
    mutation = control.get("binding_mutation")
    if mutation in {"artifact_digests", "runtime_digests"}:
        verification["anchors"][mutation]["subject"] = "sha256:" + "9" * 64
    elif mutation in {"policy_digest", "schedule_digest", "signer_fingerprint"}:
        verification["anchors"][mutation] = "sha256:" + "9" * 64
    elif mutation in {
        "trust_profile_digest",
        "verifier_fingerprint",
        "verifier_identity",
        "signed_receipt",
    }:
        verification[mutation] = "changed"
    elif mutation == "request_digest":
        verification[mutation] = "sha256:" + "9" * 64
    elif mutation == "observed_signer_fingerprint":
        verification["signer_fingerprint"] = "sha256:" + "9" * 64
    elif mutation == "strict_errors":
        verification["errors"] = ["sentinel"]
    elif mutation == "strict_authenticity":
        verification["authenticity"] = "mismatch"
    _emit(verification)


def _report(arguments: list[str], control: dict, stage: str | None) -> None:
    _fail_if_requested(stage, "report")
    report = Path(arguments[arguments.index("--html") + 1])
    if control.get("binding_mutation") == "receipt_changed":
        Path(control["receipt"]).write_text("changed receipt\n", encoding="utf-8")
    if control.get("binding_mutation") == "summary_occupied":
        Path(control["summary"]).write_bytes(b"concurrent writer\n")
    report.write_text("<html>qualified</html>\n", encoding="utf-8")
    report_pack = (
        "sha256:" + "9" * 64
        if control.get("binding_mutation") == "report_pack"
        else PACK_DIGEST
    )
    _emit(
        {
            "format_version": "invarlock/evidence-report-v2",
            "kind": "runtime",
            "requested_outputs": {"html": str(report)},
            "written_outputs": {
                "html": (
                    str(report.with_name("other-report.html"))
                    if control.get("binding_mutation") == "report_destination"
                    else str(report)
                ),
            },
            "failed_output": None,
            "errors": [],
            "ok": True,
            "pack_manifest_digest": report_pack,
        }
    )


def main() -> None:
    arguments = _arguments()
    root = Path(__file__).parent
    control = json.loads(
        root.joinpath("qualification-control.json").read_text(encoding="utf-8")
    )
    stage = control.get("failure_stage")
    _record_invocation(root, arguments, stage)
    if arguments[:1] == ["-c"]:
        _probe()
    elif arguments and arguments[0].endswith("qualification_precheck.py"):
        _precheck(arguments, control, stage)
    elif arguments and arguments[0].endswith("qualification_receipt_check.py"):
        _check_receipt(arguments, control, stage)
    elif arguments[:3] == ["-m", "invarlock", "evaluate"]:
        _evaluate(arguments, control, stage)
    elif arguments[:3] == ["-m", "invarlock", "verify"]:
        _verify(arguments, control, stage)
    elif arguments[:3] == ["-m", "invarlock", "report"]:
        _report(arguments, control, stage)
    else:
        print("unexpected qualification invocation", file=sys.stderr)
        raise SystemExit(4)


if __name__ == "__main__":
    main()
