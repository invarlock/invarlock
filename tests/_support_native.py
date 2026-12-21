"""Create fresh native import bundles, runtime requests and test scorer bindings."""

from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import pytest
import yaml

from invarlock.core.checkpoint_identity import checkpoint_tree_sha256
from invarlock.core.runtime_provider import (
    HFSnapshotArtifactIdentity,
    RuntimeBackendIdentity,
    RuntimeBehavioralSchedule,
    RuntimeDeviceFacts,
    RuntimeExecutionSettings,
    RuntimeMetric,
    RuntimeProviderPluginIdentity,
    RuntimeScoringRecord,
    build_runtime_behavioral_schedule_from_material,
    canonical_runtime_behavioral_schedule_json,
)
from invarlock.core.scorer_extension import (
    SCORER_EXTENSION_ABI_VERSION,
    ScorerExtensionBinding,
    ScorerExtensionDescriptor,
    ScorerExtensionRegistry,
    ScorerExtensionResult,
    ScorerReplayRequest,
    build_scorer_binding,
    build_scorer_result,
    scorer_binding_payload,
    scorer_configuration_schema_sha256,
)
from invarlock.evidence_pack_contract import (
    canonical_json_bytes,
    sha256_digest,
)
from invarlock.runtime_import_authoring import (
    RuntimeImportSideEvidence,
    write_runtime_import_paired_records,
    write_runtime_import_side,
)
from invarlock.runtime_providers.hf_transformers import HFTransformersProvider
from tests._support_evidence_pack_signing import write_signing_key

INVARLOCK_SCORER_EXTENSION_ABI = SCORER_EXTENSION_ABI_VERSION


def _input_anchors(evidence: Path) -> dict[str, str]:
    return {
        role: json.loads(
            (evidence / "inputs" / f"{role}.json").read_text(encoding="utf-8")
        )["digest"]
        for role in ("baseline", "subject", "dataset")
    }


def _settings() -> dict[str, object]:
    return {
        "batch_size": 1,
        "checkpoint_tree_sha256": "a" * 64,
        "context_length": 128,
        "immutable_revision": "b" * 40,
        "max_output_tokens": 16,
        "offline": True,
        "seed": 0,
        "timeout_seconds": 30,
        "tokenizer_metadata_sha256": "c" * 64,
    }


def _side_evidence(
    root: Path,
    *,
    role: Literal["baseline", "subject"],
    model_id: str,
    schedule: RuntimeBehavioralSchedule,
    records: tuple[RuntimeScoringRecord, ...],
    runtime_digest: str,
    policy_digest: str,
    capability_metrics: tuple[RuntimeMetric, ...] | None = None,
    checkpoint_digest: str = "a" * 64,
) -> RuntimeImportSideEvidence:
    identity = HFSnapshotArtifactIdentity(
        model_id=model_id,
        immutable_revision="b" * 40,
        checkpoint_tree_sha256=checkpoint_digest,
        tokenizer_metadata_sha256="c" * 64,
    )
    capabilities = HFTransformersProvider().capabilities()
    if capability_metrics is not None:
        capabilities = replace(capabilities, metrics=capability_metrics)
    return write_runtime_import_side(
        root,
        role=role,
        schedule=schedule,
        policy_digest=policy_digest,
        artifact_identity=identity,
        records=records,
        plugin=RuntimeProviderPluginIdentity(
            name="hf_transformers",
            distribution="invarlock",
            distribution_version="test",
        ),
        backend=RuntimeBackendIdentity(
            name="transformers",
            version="test",
            source_sha256="d" * 64,
            binary_sha256=None,
            build_sha256=None,
        ),
        capabilities=capabilities,
        execution_settings=RuntimeExecutionSettings(
            seed=0,
            context_length=128,
            batch_size=1,
            max_output_tokens=16,
            timeout_seconds=30,
            allow_network=False,
        ),
        device=RuntimeDeviceFacts(device_kind="cpu", device_name="fixture-cpu"),
        runtime_image_ref=f"ghcr.io/invarlock/runtime@{runtime_digest}",
        runtime_image_digest=runtime_digest,
        generated_at_utc="2026-07-16T12:00:00+00:00",
    )


def _materialize_request(
    tmp_path: Path,
    *,
    capability_metrics: tuple[RuntimeMetric, ...] | None = None,
    scorer_binding: ScorerExtensionBinding | None = None,
    scorer_registry: ScorerExtensionRegistry | None = None,
    policy_document: dict[str, Any] | None = None,
) -> dict[str, object]:
    """Write the two-sided import fixture with one changed answer."""
    (tmp_path / "imports").mkdir()
    schedule = build_runtime_behavioral_schedule_from_material(
        dataset_identity={
            "provider": "local",
            "dataset_name": "acceptance",
            "config_name": None,
            "revision": "e" * 40,
            "split": "validation",
        },
        records=[
            {
                "record_id": record_id,
                "input_parts": [
                    {
                        "kind": "text",
                        "role": "prompt",
                        "text": prompt,
                        "sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    }
                ],
                "expected_output": expected,
            }
            for record_id, prompt, expected in (
                ("one", "Return A", "A"),
                ("two", "Return B", "B"),
            )
        ],
    )
    schedule_path = tmp_path / "inputs/schedule.json"
    schedule_path.parent.mkdir(parents=True)
    schedule_path.write_bytes(canonical_runtime_behavioral_schedule_json(schedule))
    policy = (
        policy_document
        if policy_document is not None
        else {
            "resolved_policy": {
                "metrics": (
                    {
                        "scorer_extension": {
                            "scorer_id": scorer_binding.scorer_id,
                            "scorer_version": scorer_binding.scorer_version,
                            "descriptor_sha256": scorer_binding.descriptor_sha256,
                            "configuration_sha256": scorer_binding.configuration_sha256,
                            "delta_min_pp": -100.0,
                        }
                    }
                    if scorer_binding is not None
                    else {"exact_match": {"delta_min_pp": -100.0}}
                )
            }
        }
    )
    policy_path = tmp_path / "inputs/policy.json"
    policy_path.write_bytes(canonical_json_bytes(policy))
    observation_path = tmp_path / "inputs/subject-variance.json"
    observation_path.write_bytes(
        canonical_json_bytes(
            {
                "format": "invarlock/diagnostic-observation-v1",
                "input_sha256": "f" * 64,
                "kind": "variance",
                "status": "observation",
            }
        )
    )
    policy_digest = sha256_digest(policy_path.read_bytes())
    runtime_digests = {
        "baseline": "sha256:" + "1" * 64,
        "subject": "sha256:" + "2" * 64,
    }

    def import_side(
        role: Literal["baseline", "subject"], outputs: tuple[str, str]
    ) -> RuntimeImportSideEvidence:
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
        return _side_evidence(
            tmp_path / "imports" / role,
            role=role,
            model_id=f"org/{role}",
            schedule=schedule,
            records=records,
            runtime_digest=runtime_digests[role],
            policy_digest=policy_digest,
            capability_metrics=capability_metrics,
        )

    baseline = import_side("baseline", ("A", "B"))
    subject = import_side("subject", ("A", "wrong"))
    paired = write_runtime_import_paired_records(
        tmp_path / "imports/paired-records.json",
        schedule=schedule,
        metric=(
            scorer_binding.scorer_id if scorer_binding is not None else "exact_match"
        ),
        baseline=baseline,
        subject=subject,
        scorer_binding=scorer_binding,
        scorer_registry=scorer_registry,
    )
    records_path = paired.path

    def side(model_id: str) -> dict[str, object]:
        return {
            "artifact": {
                "model_id": model_id,
                "locator": f"hf://{model_id}@{'b' * 40}",
            },
            "runtime": {
                "provider": "hf_transformers",
                "settings": _settings(),
            },
        }

    def imported(side_name: str) -> dict[str, str]:
        prefix = f"imports/{side_name}"
        return {
            "identity": f"{prefix}/model-artifact.identity.json",
            "receipt": f"{prefix}/runtime-provider.receipt.json",
            "observation": f"{prefix}/runtime-scoring.observation.json",
            "run_report": f"{prefix}/report.json",
            "runtime_manifest": f"{prefix}/runtime.manifest.json",
            "runtime_config": f"{prefix}/run.yaml",
        }

    request = {
        "format_version": "invarlock/evaluation-request-v1",
        "comparison": {
            "baseline": side("org/baseline"),
            "subject": side("org/subject"),
            "dataset": "inputs/schedule.json",
            "policy": "inputs/policy.json",
            "task": "text_causal",
        },
        "execution": {
            "mode": "import",
            "records": "imports/paired-records.json",
            "schedule": "inputs/schedule.json",
            "baseline": imported("baseline"),
            "subject": imported("subject"),
        },
        "observations": [
            {
                "id": "subject-variance",
                "kind": "variance",
                "scope": "subject",
                "path": "inputs/subject-variance.json",
            }
        ],
        "output": {"evidence": "artifacts/evidence"},
    }
    comparison = request["comparison"]
    assert isinstance(comparison, dict)
    if scorer_binding is None:
        comparison["metric"] = "exact_match"
    else:
        comparison["scorer_extension"] = scorer_binding_payload(scorer_binding)
    request_path = tmp_path / "request.yaml"
    request_path.write_text(yaml.safe_dump(request, sort_keys=False), encoding="utf-8")
    return {
        "request": request_path,
        "policy": policy_path,
        "runtime_digests": runtime_digests,
        "records": records_path,
    }


_TEXT_SCORER_CONFIGURATION_SCHEMA: dict[str, object] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
}


class _CasefoldTextScorer:
    abi_version = SCORER_EXTENSION_ABI_VERSION

    def descriptor(self) -> ScorerExtensionDescriptor:
        return ScorerExtensionDescriptor(
            scorer_id="example.casefold_exact",
            scorer_version="1.0.0",
            supported_tasks=("text_causal",),
            supported_input_kinds=("text",),
            supported_output_kinds=("text",),
            required_facts=("expected_output", "output_text", "output_sha256"),
            configuration_schema_sha256=scorer_configuration_schema_sha256(
                _TEXT_SCORER_CONFIGURATION_SCHEMA
            ),
        )

    def configuration_schema(self) -> dict[str, object]:
        return dict(_TEXT_SCORER_CONFIGURATION_SCHEMA)

    def replay(self, request: ScorerReplayRequest) -> ScorerExtensionResult:
        return build_scorer_result(
            request,
            [
                float(
                    str(record.facts["output_text"]).casefold()
                    == str(record.facts["expected_output"]).casefold()
                )
                for record in request.records
            ],
        )


class _PhaseDriftTextScorer(_CasefoldTextScorer):
    def __init__(self) -> None:
        self._calls = 0

    def replay(self, request: ScorerReplayRequest) -> ScorerExtensionResult:
        self._calls += 1
        if self._calls <= 4:
            return super().replay(request)
        return build_scorer_result(
            request,
            [0.0 for _record in request.records],
        )


def _text_scorer_registry_and_binding() -> tuple[
    ScorerExtensionRegistry, ScorerExtensionBinding
]:
    scorer = _CasefoldTextScorer()
    return (
        ScorerExtensionRegistry(allow_installed=False, authorized=(scorer,)),
        build_scorer_binding(scorer.descriptor(), {}),
    )


def _install_casefold_scorer_entry_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = tmp_path / "installed-scorer"
    distribution = site / "invarlock_casefold_scorer-1.0.0.dist-info"
    distribution.mkdir(parents=True)
    (distribution / "METADATA").write_text(
        "Metadata-Version: 2.4\nName: invarlock-casefold-scorer\nVersion: 1.0.0\n",
        encoding="utf-8",
    )
    (distribution / "entry_points.txt").write_text(
        "[invarlock.scorers]\n"
        f"example.casefold_exact = {__name__}:_CasefoldTextScorer\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(site))
    importlib.invalidate_caches()


def _materialize_run_request(
    tmp_path: Path, *, baseline_digest: str | None = None
) -> tuple[Path, Path]:
    """Prepare local checkpoint folders, a runtime request and a fresh key."""
    checkpoint_digests: dict[str, str] = {}
    for side_name in ("baseline", "subject"):
        checkpoint = tmp_path / "models" / side_name
        checkpoint.mkdir(parents=True)
        checkpoint.joinpath("config.json").write_text(
            json.dumps({"model_type": "test", "side": side_name}),
            encoding="utf-8",
        )
        checkpoint_digests[side_name] = checkpoint_tree_sha256(checkpoint).removeprefix(
            "sha256:"
        )
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    dataset = b'{"id":"one","prompt":"Return A","expected":"A"}\n'
    (inputs / "records.jsonl").write_bytes(dataset)
    (inputs / "policy.json").write_bytes(
        canonical_json_bytes(
            {"resolved_policy": {"metrics": {"exact_match": {"delta_min_pp": 0.0}}}}
        )
    )

    def side(name: str) -> dict[str, object]:
        digest = (
            baseline_digest
            if name == "baseline" and baseline_digest is not None
            else checkpoint_digests[name]
        )
        return {
            "artifact": {
                "path": f"models/{name}",
                "model_id": f"local/{name}",
                "locator": f"hf://local/{name}@{'b' * 40}",
            },
            "runtime": {
                "provider": "hf_transformers",
                "settings": {
                    "batch_size": 1,
                    "checkpoint_tree_sha256": digest,
                    "context_length": 8,
                    "max_output_tokens": 1,
                    "offline": True,
                    "seed": 0,
                    "timeout_seconds": 30,
                    "tokenizer_metadata_sha256": "d" * 64,
                },
            },
        }

    request = tmp_path / "request.yaml"
    request.write_text(
        yaml.safe_dump(
            {
                "format_version": "invarlock/evaluation-request-v1",
                "comparison": {
                    "baseline": side("baseline"),
                    "subject": side("subject"),
                    "dataset": {
                        "path": "inputs/records.jsonl",
                        "sha256": hashlib.sha256(dataset).hexdigest(),
                        "format": "jsonl",
                        "name": "run-preflight",
                        "split": "validation",
                        "input_field": "prompt",
                        "expected_output_field": "expected",
                        "id_field": "id",
                    },
                    "policy": "inputs/policy.json",
                    "task": "text_causal",
                    "metric": "exact_match",
                },
                "execution": {"mode": "run"},
                "output": {"evidence": "artifacts/evidence"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    signing_key, _ = write_signing_key(tmp_path / "evidence.pem")
    return request, signing_key
