"""Check normalized requests against independent provider receipts and identities."""

from __future__ import annotations

from dataclasses import replace

import pytest

from invarlock.core.runtime_provider import (
    GGUFArtifactIdentity,
    HFSnapshotArtifactIdentity,
    RuntimeBackendIdentity,
    RuntimeDeviceFacts,
    RuntimeExecutionSettings,
    RuntimeProviderCapabilities,
    RuntimeProviderPluginIdentity,
    RuntimeProviderReceipt,
    TensorRTLLMArtifactIdentity,
)
from invarlock.runtime_provider_evidence import (
    runtime_request_binding_errors,
)
from tests.runtime._support_provider_evidence import (
    _IMAGE_DIGEST,
    _bundle_values,
)


def _llama_cpp_settings(
    artifact: GGUFArtifactIdentity,
    receipt: RuntimeProviderReceipt,
) -> dict[str, object]:
    execution = receipt.execution_settings
    return {
        "artifact_byte_length": artifact.byte_length,
        "artifact_sha256": artifact.sha256,
        "backend_binary_sha256": receipt.backend.binary_sha256,
        "backend_source_sha256": receipt.backend.source_sha256,
        "backend_version": receipt.backend.version,
        "batch_size": execution.batch_size,
        "context_length": execution.context_length,
        "cpu_threads": 4,
        "gguf_metadata_sha256": artifact.gguf_metadata_sha256,
        "max_output_tokens": execution.max_output_tokens,
        "prompt_batch_size": 32,
        "prompt_microbatch_size": 16,
        "seed": execution.seed,
        "tensor_inventory_sha256": artifact.tensor_inventory_sha256,
        "timeout_seconds": execution.timeout_seconds,
        "tokenizer_metadata_sha256": artifact.tokenizer_metadata_sha256,
    }


def _gguf_request_values() -> tuple[
    GGUFArtifactIdentity, dict[str, object], RuntimeProviderReceipt
]:
    artifact, _, receipt = _bundle_values()
    receipt = replace(receipt, backend=replace(receipt.backend, build_sha256=None))
    return artifact, _llama_cpp_settings(artifact, receipt), receipt


def _hf_request_values() -> tuple[
    HFSnapshotArtifactIdentity, dict[str, object], RuntimeProviderReceipt
]:
    artifact = HFSnapshotArtifactIdentity(
        model_id="org/model",
        immutable_revision="a" * 40,
        checkpoint_tree_sha256="b" * 64,
        tokenizer_metadata_sha256="c" * 64,
    )
    receipt = RuntimeProviderReceipt(
        plugin=RuntimeProviderPluginIdentity(
            name="hf_transformers",
            distribution="invarlock",
            distribution_version="0.13.0",
        ),
        backend=RuntimeBackendIdentity(
            name="transformers+torch",
            version="transformers=5.14.1;torch=2.11.0+cu128",
            source_sha256="d" * 64,
            binary_sha256="e" * 64,
            build_sha256="f" * 64,
        ),
        capabilities=RuntimeProviderCapabilities(
            provider_name="hf_transformers",
            artifact_formats=("hf_snapshot",),
            tasks=("text_causal",),
            metrics=("exact_match",),
            execution_modes=("container",),
            required_extra="hf",
            required_image=None,
        ),
        artifact_identity=artifact,
        execution_settings=RuntimeExecutionSettings(
            seed=7,
            context_length=1024,
            batch_size=1,
            max_output_tokens=32,
            timeout_seconds=900,
            allow_network=False,
        ),
        device=RuntimeDeviceFacts(
            device_kind="cuda",
            device_name="test-gpu",
            compute_capability="9.0",
        ),
        outer_image_digest=_IMAGE_DIGEST,
        scoring_observation_sha256="9" * 64,
    )
    settings: dict[str, object] = {
        "batch_size": 1,
        "checkpoint_tree_sha256": "sha256:" + "b" * 64,
        "context_length": 1024,
        "immutable_revision": "a" * 40,
        "max_output_tokens": 32,
        "offline": True,
        "seed": 7,
        "timeout_seconds": 900,
        "tokenizer_metadata_sha256": "c" * 64,
    }
    return artifact, settings, receipt


def _tensorrt_request_values() -> tuple[
    TensorRTLLMArtifactIdentity, dict[str, object], RuntimeProviderReceipt
]:
    artifact = TensorRTLLMArtifactIdentity(
        bundle_name="tensorrt-llm-sha256-" + "1" * 64,
        engine_bundle_tree_sha256="1" * 64,
        file_inventory_sha256="2" * 64,
        builder_config_sha256="3" * 64,
        tokenizer_metadata_sha256="4" * 64,
        engine_metadata_sha256="5" * 64,
        target_compute_capability="9.0",
    )
    receipt = RuntimeProviderReceipt(
        plugin=RuntimeProviderPluginIdentity(
            name="tensorrt_llm",
            distribution="invarlock",
            distribution_version="0.15.0",
        ),
        backend=RuntimeBackendIdentity(
            name="TensorRT-LLM",
            version="1.2.1",
            source_sha256=None,
            binary_sha256="6" * 64,
            build_sha256="7" * 64,
        ),
        capabilities=RuntimeProviderCapabilities(
            provider_name="tensorrt_llm",
            artifact_formats=("tensorrt_llm_engine",),
            tasks=("text_causal",),
            metrics=("exact_match",),
            execution_modes=("container",),
            required_extra=None,
            required_image=None,
        ),
        artifact_identity=artifact,
        execution_settings=RuntimeExecutionSettings(
            seed=11,
            context_length=2048,
            batch_size=2,
            max_output_tokens=64,
            timeout_seconds=600,
            allow_network=False,
        ),
        device=RuntimeDeviceFacts(
            device_kind="cuda",
            device_name="test-gpu",
            compute_capability="9.0",
        ),
        outer_image_digest=_IMAGE_DIGEST,
        scoring_observation_sha256="8" * 64,
    )
    settings: dict[str, object] = {
        "backend_build_sha256": "7" * 64,
        "backend_version": "1.2.1",
        "batch_size": 2,
        "builder_config_sha256": "3" * 64,
        "context_length": 2048,
        "engine_bundle_tree_sha256": "1" * 64,
        "engine_metadata_sha256": "5" * 64,
        "file_inventory_sha256": "2" * 64,
        "max_output_tokens": 64,
        "runner_binary_sha256": "6" * 64,
        "seed": 11,
        "target_compute_capability": "9.0",
        "timeout_seconds": 600,
        "tokenizer_metadata_sha256": "4" * 64,
    }
    return artifact, settings, receipt


def _vision_text_request_values() -> tuple[
    HFSnapshotArtifactIdentity, dict[str, object], RuntimeProviderReceipt
]:
    artifact, settings, receipt = _hf_request_values()
    settings["processor_metadata_sha256"] = "9" * 64
    return (
        artifact,
        settings,
        replace(
            receipt,
            plugin=replace(receipt.plugin, name="hf_vision_text"),
            capabilities=replace(
                receipt.capabilities,
                provider_name="hf_vision_text",
                tasks=("vision_text_generation",),
            ),
        ),
    )


def test_gguf_request_binding_authenticates_backend_artifact_and_execution() -> None:
    artifact, settings, receipt = _gguf_request_values()

    assert (
        runtime_request_binding_errors(
            provider_name="llama_cpp",
            settings=settings,
            artifact_identity=artifact,
            receipt=receipt,
        )
        == ()
    )

    errors = runtime_request_binding_errors(
        provider_name="llama_cpp",
        settings={**settings, "backend_binary_sha256": "0" * 64},
        artifact_identity=artifact,
        receipt=receipt,
    )
    assert errors == (
        "llama_cpp provider receipt does not match request setting "
        "'backend_binary_sha256'",
    )


@pytest.mark.parametrize(
    "missing",
    [
        ("cpu_threads", "prompt_batch_size", "prompt_microbatch_size"),
        ("cpu_threads",),
        ("prompt_batch_size",),
        ("prompt_microbatch_size",),
    ],
)
def test_gguf_request_binding_requires_every_execution_control(
    missing: tuple[str, ...],
) -> None:
    artifact, settings, receipt = _gguf_request_values()
    for field in missing:
        del settings[field]

    assert runtime_request_binding_errors(
        provider_name="llama_cpp",
        settings=settings,
        artifact_identity=artifact,
        receipt=receipt,
    ) == ("llama_cpp request settings are not the closed supported set",)


@pytest.mark.parametrize("provider_name", [None, ""], ids=("non-string", "empty"))
def test_request_binding_rejects_invalid_normalized_provider(
    provider_name: object,
) -> None:
    artifact, _observation_value, receipt = _bundle_values()

    assert runtime_request_binding_errors(
        provider_name=provider_name,
        settings={},
        artifact_identity=artifact,
        receipt=receipt,
    ) == ("normalized request provider is invalid",)


def test_request_binding_rejects_non_mapping_settings() -> None:
    artifact, _observation_value, receipt = _bundle_values()

    assert runtime_request_binding_errors(
        provider_name="llama_cpp",
        settings=(("seed", 42),),
        artifact_identity=artifact,
        receipt=receipt,
    ) == ("normalized request runtime settings are invalid",)


def test_generic_request_binding_reports_provider_and_execution_drift() -> None:
    artifact = HFSnapshotArtifactIdentity(
        model_id="org/model",
        immutable_revision="a" * 40,
        checkpoint_tree_sha256=None,
        tokenizer_metadata_sha256="b" * 64,
    )
    _gguf_artifact, _observation_value, receipt = _bundle_values()

    assert runtime_request_binding_errors(
        provider_name="hf_transformers",
        settings={"seed": receipt.execution_settings.seed + 1},
        artifact_identity=artifact,
        receipt=receipt,
    ) == (
        "request provider does not match provider receipt",
        "provider receipt does not match request runtime setting 'seed'",
    )


_HF_SETTING_SUBSTITUTIONS = (
    ("batch_size", 3),
    ("checkpoint_tree_sha256", "0" * 64),
    ("context_length", 2048),
    ("immutable_revision", "0" * 40),
    ("max_output_tokens", 64),
    ("offline", False),
    ("seed", 8),
    ("timeout_seconds", 901),
    ("tokenizer_metadata_sha256", "0" * 64),
)


@pytest.mark.parametrize(
    ("field", "replacement"),
    _HF_SETTING_SUBSTITUTIONS,
)
def test_hf_request_binding_rejects_every_closed_setting_substitution(
    field: str,
    replacement: object,
) -> None:
    artifact, settings, receipt = _hf_request_values()

    errors = runtime_request_binding_errors(
        provider_name="hf_transformers",
        settings={**settings, field: replacement},
        artifact_identity=artifact,
        receipt=receipt,
    )

    assert any(field in error or field == "offline" for error in errors)


def test_hf_request_binding_accepts_digest_spellings_and_optional_absence() -> None:
    artifact, settings, receipt = _hf_request_values()

    assert (
        runtime_request_binding_errors(
            provider_name="hf_transformers",
            settings=settings,
            artifact_identity=artifact,
            receipt=receipt,
        )
        == ()
    )

    local_artifact = replace(artifact, immutable_revision=None)
    local_receipt = replace(receipt, artifact_identity=local_artifact)
    local_settings = {**settings, "tokenizer_metadata_sha256": "sha256:" + "c" * 64}
    del local_settings["immutable_revision"]
    assert (
        runtime_request_binding_errors(
            provider_name="hf_transformers",
            settings=local_settings,
            artifact_identity=local_artifact,
            receipt=local_receipt,
        )
        == ()
    )


@pytest.mark.parametrize("mutation", ["missing", "unknown"])
def test_hf_request_binding_rejects_nonclosed_settings(mutation: str) -> None:
    artifact, settings, receipt = _hf_request_values()
    if mutation == "missing":
        del settings["tokenizer_metadata_sha256"]
    else:
        settings["unreviewed"] = "value"

    assert runtime_request_binding_errors(
        provider_name="hf_transformers",
        settings=settings,
        artifact_identity=artifact,
        receipt=receipt,
    ) == ("hf_transformers request settings are not the closed supported set",)


@pytest.mark.parametrize(
    ("field", "replacement"),
    _HF_SETTING_SUBSTITUTIONS,
)
def test_vision_text_request_binding_rejects_bound_setting_substitution(
    field: str,
    replacement: object,
) -> None:
    artifact, settings, receipt = _vision_text_request_values()

    errors = runtime_request_binding_errors(
        provider_name="hf_vision_text",
        settings={**settings, field: replacement},
        artifact_identity=artifact,
        receipt=receipt,
    )

    assert any(field in error or field == "offline" for error in errors)


def test_vision_text_processor_digest_has_bounded_v1_validation() -> None:
    artifact, settings, receipt = _vision_text_request_values()

    assert (
        runtime_request_binding_errors(
            provider_name="hf_vision_text",
            settings={**settings, "processor_metadata_sha256": "sha256:" + "9" * 64},
            artifact_identity=artifact,
            receipt=receipt,
        )
        == ()
    )
    assert runtime_request_binding_errors(
        provider_name="hf_vision_text",
        settings={**settings, "processor_metadata_sha256": "not-a-digest"},
        artifact_identity=artifact,
        receipt=receipt,
    ) == ("hf_vision_text request processor metadata digest is invalid",)


@pytest.mark.parametrize("mutation", ["missing", "unknown"])
def test_vision_text_request_binding_rejects_nonclosed_settings(
    mutation: str,
) -> None:
    artifact, settings, receipt = _vision_text_request_values()
    if mutation == "missing":
        del settings["processor_metadata_sha256"]
    else:
        settings["unreviewed"] = "value"

    assert runtime_request_binding_errors(
        provider_name="hf_vision_text",
        settings=settings,
        artifact_identity=artifact,
        receipt=receipt,
    ) == ("hf_vision_text request settings are not the closed supported set",)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("backend_build_sha256", "0" * 64),
        ("backend_version", "2.0.0"),
        ("batch_size", 3),
        ("builder_config_sha256", "0" * 64),
        ("context_length", 4096),
        ("engine_bundle_tree_sha256", "0" * 64),
        ("engine_metadata_sha256", "0" * 64),
        ("file_inventory_sha256", "0" * 64),
        ("max_output_tokens", 65),
        ("runner_binary_sha256", "0" * 64),
        ("seed", 12),
        ("target_compute_capability", "8.0"),
        ("timeout_seconds", 601),
        ("tokenizer_metadata_sha256", "0" * 64),
    ],
)
def test_tensorrt_request_binding_rejects_every_closed_setting_substitution(
    field: str,
    replacement: object,
) -> None:
    artifact, settings, receipt = _tensorrt_request_values()

    errors = runtime_request_binding_errors(
        provider_name="tensorrt_llm",
        settings={**settings, field: replacement},
        artifact_identity=artifact,
        receipt=receipt,
    )

    assert any(field in error for error in errors)


def test_tensorrt_request_binding_accepts_complete_bound_request() -> None:
    artifact, settings, receipt = _tensorrt_request_values()

    assert (
        runtime_request_binding_errors(
            provider_name="tensorrt_llm",
            settings=settings,
            artifact_identity=artifact,
            receipt=receipt,
        )
        == ()
    )


@pytest.mark.parametrize("mutation", ["missing", "unknown"])
def test_tensorrt_request_binding_rejects_nonclosed_settings(mutation: str) -> None:
    artifact, settings, receipt = _tensorrt_request_values()
    if mutation == "missing":
        del settings["runner_binary_sha256"]
    else:
        settings["unreviewed"] = "value"

    assert runtime_request_binding_errors(
        provider_name="tensorrt_llm",
        settings=settings,
        artifact_identity=artifact,
        receipt=receipt,
    ) == ("tensorrt_llm request settings are not the closed supported set",)


def test_provider_request_binding_rejects_runtime_boundary_substitutions() -> None:
    hf_artifact, hf_settings, hf_receipt = _hf_request_values()
    hf_errors = runtime_request_binding_errors(
        provider_name="hf_transformers",
        settings=hf_settings,
        artifact_identity=hf_artifact,
        receipt=replace(
            hf_receipt,
            execution_settings=replace(
                hf_receipt.execution_settings,
                allow_network=True,
            ),
        ),
    )
    assert hf_errors == (
        "hf_transformers provider receipt must disable network access",
    )

    trt_artifact, trt_settings, trt_receipt = _tensorrt_request_values()
    trt_errors = runtime_request_binding_errors(
        provider_name="tensorrt_llm",
        settings=trt_settings,
        artifact_identity=trt_artifact,
        receipt=replace(
            trt_receipt,
            backend=replace(
                trt_receipt.backend,
                name="TensorRT",
                source_sha256="9" * 64,
            ),
            execution_settings=replace(
                trt_receipt.execution_settings,
                allow_network=True,
            ),
            device=replace(trt_receipt.device, compute_capability="8.0"),
        ),
    )
    assert trt_errors == (
        "tensorrt_llm provider receipt backend name is invalid",
        "tensorrt_llm provider receipt backend source digest must be null",
        "tensorrt_llm provider receipt must disable network access",
        "tensorrt_llm provider receipt device compute capability does not match "
        "the artifact target",
    )


def test_request_binding_rejects_provider_artifact_type_substitution() -> None:
    artifact, _observation_value, receipt = _bundle_values()
    hf_artifact = HFSnapshotArtifactIdentity(
        model_id="org/model",
        immutable_revision="a" * 40,
        checkpoint_tree_sha256=None,
        tokenizer_metadata_sha256="b" * 64,
    )
    closed_settings = _llama_cpp_settings(artifact, receipt)

    assert runtime_request_binding_errors(
        provider_name="llama_cpp",
        settings=closed_settings,
        artifact_identity=hf_artifact,
        receipt=receipt,
    ) == ("llama_cpp request and GGUF artifact identity do not agree",)
    assert runtime_request_binding_errors(
        provider_name="hf_transformers",
        settings={},
        artifact_identity=artifact,
        receipt=replace(
            receipt,
            plugin=replace(receipt.plugin, name="hf_transformers"),
            capabilities=replace(
                receipt.capabilities,
                provider_name="hf_transformers",
            ),
        ),
    ) == ("hf_transformers request and HF artifact identity do not agree",)


def test_gguf_request_binding_rejects_open_settings_and_runtime_substitution() -> None:
    artifact, settings, valid_receipt = _gguf_request_values()

    assert runtime_request_binding_errors(
        provider_name="llama_cpp",
        settings={**settings, "unreviewed": "value"},
        artifact_identity=artifact,
        receipt=valid_receipt,
    ) == ("llama_cpp request settings are not the closed supported set",)

    substituted_receipt = replace(
        valid_receipt,
        backend=replace(
            valid_receipt.backend,
            name="substituted-backend",
            build_sha256="9" * 64,
        ),
        execution_settings=replace(
            valid_receipt.execution_settings,
            allow_network=True,
        ),
    )
    substituted_settings = _llama_cpp_settings(artifact, substituted_receipt)
    assert runtime_request_binding_errors(
        provider_name="llama_cpp",
        settings=substituted_settings,
        artifact_identity=artifact,
        receipt=substituted_receipt,
    ) == (
        "llama_cpp provider receipt backend name is invalid",
        "llama_cpp provider receipt backend build digest must be null",
        "llama_cpp provider receipt must disable network access",
    )


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"cpu_threads": True}, "'cpu_threads' must be a positive integer"),
        ({"cpu_threads": 257}, "cpu_threads exceeds the supported limit"),
        ({"prompt_batch_size": 32.0}, "'prompt_batch_size' must be a positive integer"),
        (
            {"prompt_microbatch_size": 0},
            "'prompt_microbatch_size' must be a positive integer",
        ),
        (
            {"prompt_batch_size": 4097},
            "prompt_batch_size must not exceed context_length",
        ),
        (
            {"prompt_microbatch_size": 33},
            "prompt_microbatch_size must not exceed prompt_batch_size",
        ),
    ],
)
def test_gguf_request_binding_rejects_invalid_backend_execution_profile(
    updates: dict[str, object], message: str
) -> None:
    artifact, settings, receipt = _gguf_request_values()
    settings.update(updates)

    assert any(
        message in error
        for error in runtime_request_binding_errors(
            provider_name="llama_cpp",
            settings=settings,
            artifact_identity=artifact,
            receipt=receipt,
        )
    )


def test_unknown_provider_cannot_claim_a_gguf_artifact_contract() -> None:
    artifact, _observation_value, receipt = _bundle_values()
    receipt = replace(
        receipt,
        plugin=replace(receipt.plugin, name="future_provider"),
        capabilities=replace(
            receipt.capabilities,
            provider_name="future_provider",
        ),
    )

    assert runtime_request_binding_errors(
        provider_name="future_provider",
        settings={},
        artifact_identity=artifact,
        receipt=receipt,
    ) == ("llama_cpp request and GGUF artifact identity do not agree",)
