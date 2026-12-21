"""Build fresh GGUF artifacts, observations and receipts for evidence tests."""

from __future__ import annotations

import hashlib
from dataclasses import asdict

from invarlock.core.runtime_provider import (
    GGUFArtifactIdentity,
    RuntimeBackendIdentity,
    RuntimeDeviceFacts,
    RuntimeExecutionSettings,
    RuntimeProviderCapabilities,
    RuntimeProviderPluginIdentity,
    RuntimeProviderReceipt,
    RuntimeScoringRecord,
    ScoringObservation,
    artifact_identity_sha256,
    runtime_scoring_records_sha256,
)
from invarlock.runtime_provider_evidence import (
    encode_scoring_observation,
)

_IMAGE_DIGEST = "sha256:" + "a" * 64


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _artifact() -> GGUFArtifactIdentity:
    return GGUFArtifactIdentity(
        artifact_name="tiny-model.gguf",
        sha256="1" * 64,
        byte_length=123,
        gguf_metadata_sha256="2" * 64,
        tensor_inventory_sha256="3" * 64,
        tokenizer_metadata_sha256="4" * 64,
    )


def _capabilities(*, provider_name: str = "llama_cpp") -> RuntimeProviderCapabilities:
    return RuntimeProviderCapabilities(
        provider_name=provider_name,
        artifact_formats=("gguf",),
        tasks=("text_causal",),
        metrics=("exact_match",),
        execution_modes=("container",),
        required_extra=None,
        required_image="ghcr.io/invarlock/runtime-llama-cpp@sha256:" + "b" * 64,
    )


def _observation(
    artifact: GGUFArtifactIdentity,
    *,
    provider_name: str = "llama_cpp",
) -> ScoringObservation:
    output = "A"
    record = RuntimeScoringRecord(
        record_id="sample-1",
        input_sha256="5" * 64,
        status="ok",
        output_text=output,
        output_sha256=_sha256(output.encode("utf-8")),
    )
    return ScoringObservation(
        provider_name=provider_name,
        artifact_identity_sha256=artifact_identity_sha256(artifact),
        schedule_sha256="6" * 64,
        records=(record,),
        aggregate_source_sha256=runtime_scoring_records_sha256([asdict(record)]),
    )


def _receipt(
    artifact: GGUFArtifactIdentity,
    observation: ScoringObservation,
    *,
    capabilities: RuntimeProviderCapabilities | None = None,
    observation_bytes: bytes | None = None,
    outer_image_digest: str | None = _IMAGE_DIGEST,
) -> RuntimeProviderReceipt:
    encoded_observation = observation_bytes or encode_scoring_observation(observation)
    return RuntimeProviderReceipt(
        plugin=RuntimeProviderPluginIdentity(
            name="llama_cpp",
            distribution="invarlock",
            distribution_version="0.13.0",
        ),
        backend=RuntimeBackendIdentity(
            name="llama.cpp",
            version="b1234",
            source_sha256="7" * 64,
            binary_sha256="8" * 64,
            build_sha256="9" * 64,
        ),
        capabilities=capabilities or _capabilities(),
        artifact_identity=artifact,
        execution_settings=RuntimeExecutionSettings(
            seed=42,
            context_length=512,
            batch_size=1,
            max_output_tokens=32,
            timeout_seconds=120,
            allow_network=False,
        ),
        device=RuntimeDeviceFacts(
            device_kind="cpu",
            device_name="x86_64",
        ),
        outer_image_digest=outer_image_digest,
        scoring_observation_sha256=_sha256(encoded_observation),
    )


def _bundle_values() -> tuple[
    GGUFArtifactIdentity, ScoringObservation, RuntimeProviderReceipt
]:
    artifact = _artifact()
    observation = _observation(artifact)
    return artifact, observation, _receipt(artifact, observation)
