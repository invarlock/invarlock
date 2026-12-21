"""Runtime side evidence and import requests."""

from __future__ import annotations

import hashlib
from pathlib import Path

from invarlock.core.runtime_provider import (
    GGUFArtifactIdentity,
    RuntimeBackendIdentity,
    RuntimeDeviceFacts,
    RuntimeExecutionSettings,
    RuntimeProviderCapabilities,
    RuntimeProviderPluginIdentity,
    RuntimeScoringRecord,
    build_runtime_behavioral_schedule_from_material,
)
from invarlock.runtime_import_authoring import write_runtime_import_side

_POLICY_DIGEST = "sha256:" + "f" * 64
_GENERATED_AT = "2026-07-16T12:00:00+00:00"


def _schedule(expected_outputs: tuple[str, str] = ("A", "B")):
    return build_runtime_behavioral_schedule_from_material(
        dataset_identity={
            "provider": "local",
            "dataset_name": "external-record-fixture",
            "config_name": None,
            "revision": "a" * 40,
            "split": "validation",
        },
        records=[
            {
                "record_id": "one",
                "input_parts": [
                    {
                        "kind": "text",
                        "role": "prompt",
                        "text": "Return A",
                        "sha256": hashlib.sha256(b"Return A").hexdigest(),
                    }
                ],
                "expected_output": expected_outputs[0],
            },
            {
                "record_id": "two",
                "input_parts": [
                    {
                        "kind": "text",
                        "role": "prompt",
                        "text": "Return B",
                        "sha256": hashlib.sha256(b"Return B").hexdigest(),
                    }
                ],
                "expected_output": expected_outputs[1],
            },
        ],
    )


def _records(outputs: tuple[str, str]):
    schedule = _schedule()
    return tuple(
        RuntimeScoringRecord(
            record_id=scheduled.record_id,
            input_sha256=scheduled.input_sha256,
            status="ok",
            output_text=output,
            output_sha256=hashlib.sha256(output.encode()).hexdigest(),
        )
        for scheduled, output in zip(schedule.records, outputs, strict=True)
    )


def _artifact(name: str, marker: str) -> GGUFArtifactIdentity:
    return GGUFArtifactIdentity(
        artifact_name=name,
        sha256=marker * 64,
        byte_length=100,
        gguf_metadata_sha256="2" * 64,
        tensor_inventory_sha256="3" * 64,
        tokenizer_metadata_sha256="4" * 64,
    )


def _plugin(name: str = "neutral_records") -> RuntimeProviderPluginIdentity:
    return RuntimeProviderPluginIdentity(
        name=name,
        distribution="pinned-evaluator-adapter",
        distribution_version="1.0.0",
    )


def _backend() -> RuntimeBackendIdentity:
    return RuntimeBackendIdentity(
        name="pinned-evaluator",
        version="1.0.0",
        source_sha256="5" * 64,
        binary_sha256=None,
        build_sha256=None,
    )


def _capabilities(
    *,
    provider_name: str = "neutral_records",
    artifact_formats: tuple[str, ...] = ("gguf",),
) -> RuntimeProviderCapabilities:
    return RuntimeProviderCapabilities(
        provider_name=provider_name,
        artifact_formats=artifact_formats,  # type: ignore[arg-type]
        tasks=("text_causal",),
        metrics=("exact_match",),
        execution_modes=("container",),
        required_extra=None,
        required_image=None,
    )


def _execution_settings(*, allow_network: bool = False) -> RuntimeExecutionSettings:
    return RuntimeExecutionSettings(
        seed=0,
        context_length=128,
        batch_size=1,
        max_output_tokens=16,
        timeout_seconds=30,
        allow_network=allow_network,
    )


def _write_side(
    path: Path,
    *,
    role: str,
    artifact: GGUFArtifactIdentity,
    outputs: tuple[str, str],
    image_marker: str,
    generated_at_utc: str | None = _GENERATED_AT,
):
    return write_runtime_import_side(
        path,
        role=role,  # type: ignore[arg-type]
        schedule=_schedule(),
        policy_digest=_POLICY_DIGEST,
        artifact_identity=artifact,
        records=_records(outputs),
        plugin=_plugin(),
        backend=_backend(),
        capabilities=_capabilities(),
        execution_settings=_execution_settings(),
        device=RuntimeDeviceFacts(device_kind="cpu", device_name="fixture-cpu"),
        runtime_image_ref="registry.example/pinned-evaluator",
        runtime_image_digest="sha256:" + image_marker * 64,
        generated_at_utc=generated_at_utc,
    )
