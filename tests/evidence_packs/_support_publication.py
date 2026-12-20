"""Signed evidence packs and runtime side evidence."""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from invarlock.core.runtime_provider import (
    GGUFArtifactIdentity,
    RuntimeBackendIdentity,
    RuntimeBehavioralSchedule,
    RuntimeDeviceFacts,
    RuntimeExecutionSettings,
    RuntimeProviderCapabilities,
    RuntimeProviderPluginIdentity,
    RuntimeProviderReceipt,
    RuntimeScoringRecord,
    ScoringObservation,
    artifact_identity_sha256,
    build_runtime_behavioral_schedule_from_material,
)
from invarlock.core.runtime_provider.behavioral_observation import (
    runtime_scoring_records_sha256,
)
from invarlock.evidence_pack import (
    EvidenceObservation,
    InputIdentity,
    RuntimeSideEvidence,
    publish_comparison_evidence,
)
from invarlock.evidence_pack_contract import canonical_json_bytes, sha256_digest
from invarlock.evidence_pack_integrity import (
    EVIDENCE_PACK_SIGNATURE_FORMAT,
    public_key_fingerprint,
)
from invarlock.runtime_manifest import write_runtime_manifest
from invarlock.runtime_provider_evidence import write_runtime_provider_evidence
from invarlock.runtime_security_helpers import (
    RuntimeManifestExecution,
    RuntimeProviderManifestFiles,
)


def _digest(character: str) -> str:
    return "sha256:" + character * 64


def _signing_key(tmp_path: Path) -> tuple[Path, str]:
    key = ed25519.Ed25519PrivateKey.generate()
    path = tmp_path / "release-key.pem"
    path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    path.chmod(0o600)
    return path, public_key_fingerprint(key.public_key())


def _schedule() -> RuntimeBehavioralSchedule:
    return build_runtime_behavioral_schedule_from_material(
        dataset_identity={
            "provider": "local",
            "dataset_name": "evidence-pack-fixture",
            "config_name": "evaluation-records-jsonl-v1",
            "revision": "e" * 64,
            "split": "validation",
        },
        records=[
            {
                "record_id": "example-001",
                "input_parts": [
                    {
                        "kind": "text",
                        "role": "prompt",
                        "text": "Return A",
                        "sha256": hashlib.sha256(b"Return A").hexdigest(),
                    }
                ],
                "expected_output": "A",
            },
            {
                "record_id": "example-002",
                "input_parts": [
                    {
                        "kind": "text",
                        "role": "prompt",
                        "text": "Return B",
                        "sha256": hashlib.sha256(b"Return B").hexdigest(),
                    }
                ],
                "expected_output": "B",
            },
        ],
    )


def _side_evidence(
    root: Path,
    *,
    schedule: RuntimeBehavioralSchedule,
    image_digest: str,
    artifact_marker: str,
    outputs: tuple[str, str] | None = None,
    logprob_sums: tuple[float, float] | None = None,
    token_counts: tuple[int, int] = (1, 1),
    utf8_byte_counts: tuple[int, int] = (1, 1),
    tokenizer_marker: str = "3",
    capability_metrics: tuple[str, ...] = (
        "exact_match",
        "normalized_nll_per_utf8_byte",
    ),
    role: str = "baseline",
    policy_digest: str | None = None,
) -> RuntimeSideEvidence:
    root.mkdir(parents=True)
    artifact = GGUFArtifactIdentity(
        artifact_name=f"model-{artifact_marker}.gguf",
        sha256=artifact_marker * 64,
        byte_length=123,
        gguf_metadata_sha256="1" * 64,
        tensor_inventory_sha256="2" * 64,
        tokenizer_metadata_sha256=tokenizer_marker * 64,
    )
    if (outputs is None) == (logprob_sums is None):
        raise ValueError("exactly one scoring fact source is required")
    if outputs is not None:
        records = tuple(
            RuntimeScoringRecord(
                record_id=scheduled.record_id,
                input_sha256=scheduled.input_sha256,
                status="ok",
                output_text=output,
                output_sha256=hashlib.sha256(output.encode("utf-8")).hexdigest(),
            )
            for scheduled, output in zip(schedule.records, outputs, strict=True)
        )
    else:
        assert logprob_sums is not None
        records = tuple(
            RuntimeScoringRecord(
                record_id=scheduled.record_id,
                input_sha256=scheduled.input_sha256,
                status="ok",
                logprob_sum=logprob_sum,
                token_count=token_count,
                utf8_byte_count=utf8_byte_count,
            )
            for scheduled, logprob_sum, token_count, utf8_byte_count in zip(
                schedule.records,
                logprob_sums,
                token_counts,
                utf8_byte_counts,
                strict=True,
            )
        )
    observation = ScoringObservation(
        provider_name="llama_cpp",
        artifact_identity_sha256=artifact_identity_sha256(artifact),
        schedule_sha256=schedule.schedule_sha256,
        records=records,
        aggregate_source_sha256=runtime_scoring_records_sha256(
            [asdict(record) for record in records]
        ),
    )
    capabilities = RuntimeProviderCapabilities(
        provider_name="llama_cpp",
        artifact_formats=("gguf",),
        tasks=("text_causal",),
        metrics=capability_metrics,  # type: ignore[arg-type]
        execution_modes=("container",),
        required_extra=None,
        required_image=None,
    )
    observation_bytes = canonical_json_bytes(asdict(observation), newline=False)
    receipt = RuntimeProviderReceipt(
        plugin=RuntimeProviderPluginIdentity(
            name="llama_cpp",
            distribution="invarlock-runtime-llama-cpp",
            distribution_version="1.0.0",
        ),
        backend=RuntimeBackendIdentity(
            name="llama.cpp",
            version="test",
            source_sha256="4" * 64,
            binary_sha256="5" * 64,
            build_sha256=None,
        ),
        capabilities=capabilities,
        artifact_identity=artifact,
        execution_settings=RuntimeExecutionSettings(
            seed=42,
            context_length=512,
            batch_size=1,
            max_output_tokens=16,
            timeout_seconds=120,
            allow_network=False,
        ),
        device=RuntimeDeviceFacts(device_kind="cpu", device_name="test-cpu"),
        outer_image_digest=image_digest,
        scoring_observation_sha256=hashlib.sha256(observation_bytes).hexdigest(),
    )
    persisted = write_runtime_provider_evidence(
        root,
        artifact_identity=artifact,
        scoring_observation=observation,
        receipt=receipt,
        expected_outer_image_digest=image_digest,
    )
    run_report = {
        "format": "invarlock/runtime-side-report-v1",
        "provider": observation.provider_name,
        "artifact_identity_sha256": observation.artifact_identity_sha256,
        "scoring_observation_sha256": persisted.scoring_observation_sha256,
        "schedule_sha256": observation.schedule_sha256,
        "record_count": len(records),
    }
    report_path = root / "report.json"
    report_path.write_text(
        json.dumps(run_report, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    config_path = root / "run.yaml"
    config_path.write_bytes(
        canonical_json_bytes(
            {
                "format": "invarlock/runtime-side-config-v1",
                "role": role,
                "provider": "llama_cpp",
                "artifact_identity_sha256": observation.artifact_identity_sha256,
                "schedule_sha256": schedule.schedule_sha256,
                "policy_digest": policy_digest or _digest("f"),
            }
        )
    )
    manifest_path = write_runtime_manifest(
        report_path,
        config_path=config_path,
        provider_files=RuntimeProviderManifestFiles(
            receipt=persisted.paths.receipt,
            scoring_observation=persisted.paths.scoring_observation,
            artifact_identity=persisted.paths.artifact_identity,
        ),
        execution=RuntimeManifestExecution(
            execution_mode="container",
            container_execution=True,
            image_ref="ghcr.io/invarlock/runtime:test",
            image_digest=image_digest,
            allow_network=False,
            allow_remote_code=False,
            allow_third_party_plugins=False,
        ),
    )
    return RuntimeSideEvidence(
        run_report=report_path.read_bytes(),
        runtime_manifest=manifest_path.read_bytes(),
        runtime_config=config_path.read_bytes(),
        artifact_identity=persisted.artifact_identity_bytes,
        provider_receipt=persisted.receipt_bytes,
        scoring_observation=persisted.scoring_observation_bytes,
    )


def _request(metric: str = "exact_match") -> dict[str, object]:
    def side(model_id: str, artifact_marker: str) -> dict[str, object]:
        return {
            "artifact": {
                "model_id": model_id,
                "locator": f"artifact://{model_id}",
            },
            "runtime": {
                "provider": "llama_cpp",
                "settings": {
                    "artifact_byte_length": 123,
                    "artifact_sha256": artifact_marker * 64,
                    "backend_binary_sha256": "5" * 64,
                    "backend_source_sha256": "4" * 64,
                    "backend_version": "test",
                    "batch_size": 1,
                    "context_length": 512,
                    "cpu_threads": 4,
                    "gguf_metadata_sha256": "1" * 64,
                    "max_output_tokens": 16,
                    "prompt_batch_size": 32,
                    "prompt_microbatch_size": 16,
                    "seed": 42,
                    "tensor_inventory_sha256": "2" * 64,
                    "timeout_seconds": 120,
                    "tokenizer_metadata_sha256": "3" * 64,
                },
            },
        }

    return {
        "format_version": "invarlock/evaluation-request-v1",
        "comparison": {
            "baseline": side("model-c.gguf", "c"),
            "subject": side("model-d.gguf", "d"),
            "dataset": {
                "format_version": "invarlock/local-jsonl-preparation-v1",
                "source_sha256": "e" * 64,
                "source_format": "jsonl",
                "name": "evidence-pack-fixture",
                "split": "validation",
                "input_field": "prompt",
                "expected_output_field": "expected",
                "id_field": "case_id",
                "content_role": None,
                "content_id_field": None,
                "content_sha256_field": None,
                "content_byte_length_field": None,
                "content_media_type_field": None,
                "limit": 2,
                "selected_record_count": 2,
            },
            "task": "text_causal",
            "metric": metric,
            "policy": "inputs/policy.json",
        },
        "execution": {"mode": "run"},
        "output": {"evidence": "evidence"},
    }


def _policy_bytes(delta_min_pp: float) -> bytes:
    return (
        json.dumps(
            {
                "resolved_policy": {
                    "metrics": {"exact_match": {"delta_min_pp": delta_min_pp}}
                }
            },
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _publish(
    tmp_path: Path,
    *,
    destination_name: str = "evidence",
    delta_min_pp: float = -100.0,
    observations: tuple[EvidenceObservation, ...] = (),
) -> tuple[Path, Path, str, dict[str, str], Path, dict[str, object]]:
    schedule = _schedule()
    baseline_runtime = _digest("a")
    subject_runtime = _digest("b")
    policy_path = tmp_path / "acceptance-policy.json"
    policy_path.write_bytes(_policy_bytes(delta_min_pp))
    policy_digest = sha256_digest(policy_path.read_bytes())
    baseline_side = _side_evidence(
        tmp_path / "evaluation-baseline",
        schedule=schedule,
        image_digest=baseline_runtime,
        artifact_marker="c",
        outputs=("A", "B"),
        role="baseline",
        policy_digest=policy_digest,
    )
    subject_side = _side_evidence(
        tmp_path / "evaluation-subject",
        schedule=schedule,
        image_digest=subject_runtime,
        artifact_marker="d",
        outputs=("A", "wrong"),
        role="subject",
        policy_digest=policy_digest,
    )
    key_path, fingerprint = _signing_key(tmp_path)
    normalized_request = _request()
    if observations:
        normalized_request["observations"] = [
            {
                "id": observation.observation_id,
                "kind": observation.kind,
                "scope": observation.scope,
                "payload_digest": sha256_digest(observation.payload),
            }
            for observation in sorted(
                observations, key=lambda item: item.observation_id
            )
        ]
    arguments: dict[str, object] = {
        "comparison_id": "single-comparison",
        "baseline": InputIdentity(
            sha256_digest(baseline_side.artifact_identity),
            locator="artifact://model-c.gguf",
        ),
        "subject": InputIdentity(
            sha256_digest(subject_side.artifact_identity),
            locator="artifact://model-d.gguf",
        ),
        "dataset": InputIdentity(
            "sha256:" + schedule.schedule_sha256,
            locator="schedule/runtime-behavioral-schedule.json",
        ),
        "baseline_runtime": InputIdentity(
            baseline_runtime, locator=f"runtime:{baseline_runtime}"
        ),
        "subject_runtime": InputIdentity(
            subject_runtime, locator=f"runtime:{subject_runtime}"
        ),
        "policy": InputIdentity(
            sha256_digest(policy_path.read_bytes()), locator="inputs/policy.json"
        ),
        "normalized_request": normalized_request,
        "schedule": schedule,
        "policy_bytes": policy_path.read_bytes(),
        "baseline_evidence": baseline_side,
        "subject_evidence": subject_side,
        "signing_key_path": key_path,
        "observations": observations,
    }
    destination = tmp_path / destination_name
    publish_comparison_evidence(destination, **arguments)
    return (
        destination,
        policy_path,
        fingerprint,
        {"baseline": baseline_runtime, "subject": subject_runtime},
        key_path,
        arguments,
    )


def _verification_anchors(arguments: dict[str, object]) -> dict[str, Any]:
    baseline = arguments["baseline"]
    subject = arguments["subject"]
    dataset = arguments["dataset"]
    assert isinstance(baseline, InputIdentity)
    assert isinstance(subject, InputIdentity)
    assert isinstance(dataset, InputIdentity)
    return {
        "expected_artifact_digests": {
            "baseline": baseline.digest,
            "subject": subject.digest,
        },
        "expected_schedule_digest": dataset.digest,
        "expected_request_digest": sha256_digest(
            canonical_json_bytes(arguments["normalized_request"])
        ),
    }


def _rebind_and_resign_pack(pack: Path, key_path: Path) -> None:
    checksums_path = pack / "checksums.sha256"
    manifest_path = pack / "manifest.json"
    signature_path = pack / "manifest.signature.json"
    for path in (checksums_path, manifest_path, signature_path):
        path.chmod(0o644)
    checksum_lines: list[str] = []
    for line in checksums_path.read_text(encoding="utf-8").splitlines():
        _digest_value, relative = line.split("  ", maxsplit=1)
        payload_digest = hashlib.sha256((pack / relative).read_bytes()).hexdigest()
        checksum_lines.append(f"{payload_digest}  {relative}\n")
    checksums = "".join(checksum_lines).encode("utf-8")
    checksums_path.write_bytes(checksums)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for reference in manifest["inputs"].values():
        identity_bytes = (pack / reference["path"]).read_bytes()
        reference["digest"] = sha256_digest(identity_bytes)
        reference["material_digest"] = json.loads(identity_bytes)["digest"]
    for reference in manifest["evidence"].values():
        reference["digest"] = sha256_digest((pack / reference["path"]).read_bytes())
    for reference in manifest.get("observations", {}).values():
        reference["digest"] = sha256_digest((pack / reference["path"]).read_bytes())
    paired_bytes = (pack / "records/paired-records.json").read_bytes()
    manifest["paired_records"]["digest"] = sha256_digest(paired_bytes)
    manifest["checksums_sha256_digest"] = hashlib.sha256(checksums).hexdigest()
    manifest_bytes = (
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    _resign_manifest(pack, key_path)


def _resign_manifest(pack: Path, key_path: Path) -> None:
    manifest_path = pack / "manifest.json"
    signature_path = pack / "manifest.signature.json"
    manifest_bytes = manifest_path.read_bytes()
    signature_path.chmod(0o644)
    key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
    assert isinstance(key, ed25519.Ed25519PrivateKey)
    public_key = key.public_key()
    signature_path.write_text(
        json.dumps(
            {
                "format": EVIDENCE_PACK_SIGNATURE_FORMAT,
                "algorithm": "ed25519",
                "signing_key_fingerprint": public_key_fingerprint(public_key),
                "public_key": {
                    "encoding": "pem",
                    "value": public_key.public_bytes(
                        encoding=serialization.Encoding.PEM,
                        format=serialization.PublicFormat.SubjectPublicKeyInfo,
                    ).decode("ascii"),
                },
                "signature": {
                    "encoding": "base64",
                    "value": base64.b64encode(key.sign(manifest_bytes)).decode("ascii"),
                },
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
