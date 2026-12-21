"""Construct signed qualification receipts with separate evidence and trust inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from invarlock.evidence_pack_support import EvidencePackResult, EvidencePackStatus
from invarlock.evidence_receipt import write_signed_verification_receipt

ROOT = Path(__file__).resolve().parents[2]


def _digest(marker: str) -> str:
    return "sha256:" + marker * 64


def _provider_receipt_bytes(*, provider: str, device_kind: str) -> bytes:
    payload = json.loads(
        ROOT.joinpath(
            "examples/import/baseline/runtime-provider.receipt.json"
        ).read_text(encoding="utf-8")
    )
    payload["plugin"]["name"] = provider
    payload["capabilities"]["provider_name"] = provider
    payload["device"]["device_kind"] = device_kind
    payload["device"]["device_name"] = f"fixture-{device_kind}"
    return (json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n").encode()


def _scorer_binding(
    *,
    scorer_id: str = "example.structured_f1",
    scorer_version: str = "1.0.0",
    descriptor_marker: str = "1",
    configuration: dict[str, object] | None = None,
) -> dict[str, object]:
    selected_configuration = configuration or {"normalization": "strict"}
    configuration_bytes = json.dumps(
        selected_configuration,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return {
        "configuration": selected_configuration,
        "configuration_sha256": hashlib.sha256(configuration_bytes).hexdigest(),
        "descriptor_sha256": descriptor_marker * 64,
        "format_version": "invarlock/scorer-extension-binding-v1",
        "scorer_abi": "1",
        "scorer_id": scorer_id,
        "scorer_version": scorer_version,
    }


def _target_request(
    tmp_path: Path,
    *,
    metric: str | None = "exact_match",
    scorer_extension: dict[str, object] | None = None,
) -> Path:
    payload = yaml.safe_load(ROOT.joinpath("examples/request.yaml").read_text())
    comparison = payload["comparison"]
    comparison.pop("metric", None)
    comparison.pop("scorer_extension", None)
    if metric is not None:
        comparison["metric"] = metric
    if scorer_extension is not None:
        comparison["scorer_extension"] = scorer_extension
    path = tmp_path / "target-request.json"
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _write_manifest(
    evidence: Path, payloads: dict[str, bytes], report_path: str
) -> str:
    checksums = "".join(
        f"{hashlib.sha256(payloads[relative]).hexdigest()}  {relative}\n"
        for relative in sorted(payloads)
    ).encode()
    evidence.joinpath("checksums.sha256").write_bytes(checksums)
    manifest = (
        json.dumps(
            {
                "checksums_sha256_digest": hashlib.sha256(checksums).hexdigest(),
                "format": "invarlock/evidence-pack-v1",
                "evidence": {
                    role: {
                        "path": path,
                        "digest": f"sha256:{hashlib.sha256(payloads[path]).hexdigest()}",
                    }
                    for role, path in (
                        ("request", "request.json"),
                        ("evaluation_report", report_path),
                    )
                },
            },
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode()
    evidence.joinpath("manifest.json").write_bytes(manifest)
    return "sha256:" + hashlib.sha256(manifest).hexdigest()


def _write_trust_profile(
    tmp_path: Path,
    request: bytes,
    *,
    baseline_runtime: str | None,
    subject_runtime: str | None,
) -> tuple[Path, Path, Path]:
    trust = tmp_path / "trust"
    trust.mkdir()
    policy = trust / "policy.json"
    policy.write_text('{"policy":"qualification"}\n', encoding="utf-8")
    verifier_key = ed25519.Ed25519PrivateKey.generate()
    verifier = trust / "verifier.pem"
    verifier.write_bytes(
        verifier_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    profile = trust / "profile.json"
    profile.write_text(
        json.dumps(
            {
                "format": "invarlock/trust-inputs-v1",
                "policy": {"path": "policy.json"},
                "anchors": {
                    "baseline_artifact_digest": _digest("a"),
                    "subject_artifact_digest": _digest("b"),
                    "schedule_digest": _digest("c"),
                    "baseline_runtime_digest": baseline_runtime or _digest("d"),
                    "subject_runtime_digest": subject_runtime or _digest("e"),
                    "evidence_signer_fingerprint": _digest("f"),
                    "request_digest": "sha256:" + hashlib.sha256(request).hexdigest(),
                },
                "verifier": {
                    "identity": "invarlock-verifier/qualification",
                    "signing_key_path": "verifier.pem",
                },
                "allow_installed_scorers": False,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return profile, policy, verifier


def _sign_receipt(
    tmp_path: Path,
    evidence: Path,
    manifest_digest: str,
    *,
    profile: Path,
    policy: Path,
    verifier: Path,
) -> Path:
    from invarlock.trust_inputs import load_trust_inputs

    loaded = load_trust_inputs(profile)
    result = EvidencePackResult(
        payload={
            "ok": True,
            "integrity_ok": True,
            "policy_verdict": "pass",
            "anchors": {
                "policy_digest": "sha256:"
                + hashlib.sha256(policy.read_bytes()).hexdigest(),
                "artifact_digests": dict(loaded.expected_artifact_digests),
                "schedule_digest": loaded.expected_schedule_digest,
                "runtime_digests": dict(loaded.expected_runtime_digests),
                "signer_fingerprint": loaded.expected_signer_fingerprint,
                "request_digest": loaded.expected_request_digest,
            },
        },
        status=EvidencePackStatus.OK,
        manifest_digest=manifest_digest,
    )
    receipt = tmp_path / "receipt.json"
    write_signed_verification_receipt(
        evidence,
        result,
        receipt,
        policy_path=policy,
        expected_artifact_digests=dict(loaded.expected_artifact_digests),
        expected_schedule_digest=loaded.expected_schedule_digest,
        expected_runtime_digests=dict(loaded.expected_runtime_digests),
        expected_pack_signer_fingerprint=loaded.expected_signer_fingerprint,
        expected_request_digest=loaded.expected_request_digest,
        verifier_identity=loaded.verifier_identity,
        verifier_signing_key_path=verifier,
        trust_profile_digest=loaded.profile_digest,
    )
    return receipt


def _case(
    tmp_path: Path,
    *,
    baseline_runtime: str | None = None,
    subject_runtime: str | None = None,
    baseline_provider: str = "hf_transformers",
    subject_provider: str = "hf_transformers",
    baseline_receipt_provider: str | None = None,
    subject_receipt_provider: str | None = None,
    baseline_device: str = "cpu",
    subject_device: str = "cpu",
    task: str = "text_causal",
    metric: str | None = "exact_match",
    scorer_extension: dict[str, object] | None = None,
) -> tuple[Path, Path, Path, str]:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    comparison: dict[str, object] = {
        "baseline": {"runtime": {"provider": baseline_provider}},
        "subject": {"runtime": {"provider": subject_provider}},
        "task": task,
    }
    if metric is not None:
        comparison["metric"] = metric
    if scorer_extension is not None:
        comparison["scorer_extension"] = scorer_extension
    request = (
        json.dumps(
            {"comparison": comparison},
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode()
    evidence.joinpath("request.json").write_bytes(request)
    report_path = "reports/evaluation.report.json"
    report = b'{"format":"invarlock/comparison-report-v3","verdict":"pass"}'
    (evidence / "reports").mkdir()
    (evidence / report_path).write_bytes(report)
    payloads = {"request.json": request, report_path: report}
    for role, provider, device_kind in (
        (
            "baseline",
            baseline_receipt_provider or baseline_provider,
            baseline_device,
        ),
        (
            "subject",
            subject_receipt_provider or subject_provider,
            subject_device,
        ),
    ):
        relative = f"providers/{role}/runtime-provider.receipt.json"
        payload = _provider_receipt_bytes(
            provider=provider,
            device_kind=device_kind,
        )
        path = evidence / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        payloads[relative] = payload
    manifest_digest = _write_manifest(evidence, payloads, report_path)
    profile, policy, verifier = _write_trust_profile(
        tmp_path,
        request,
        baseline_runtime=baseline_runtime,
        subject_runtime=subject_runtime,
    )
    receipt = _sign_receipt(
        tmp_path,
        evidence,
        manifest_digest,
        profile=profile,
        policy=policy,
        verifier=verifier,
    )
    return receipt, evidence, profile, manifest_digest
