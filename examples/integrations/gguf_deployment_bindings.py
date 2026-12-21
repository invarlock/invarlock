"""Validate GGUF deployment metadata before preparing a comparison request."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from examples.integrations.gguf_deployment_profiles import DeploymentProfile
from invarlock.core.runtime_provider.request_bindings import LLAMA_CPP_REQUEST_SETTINGS

_SEED = 20_260_716
_BASELINE_TIMEOUT_SECONDS = 300
_SUBJECT_TIMEOUT_SECONDS = 600
_SUBJECT_CPU_THREADS = 16
_SUBJECT_PROMPT_BATCH_SIZE = 512
_SUBJECT_PROMPT_MICROBATCH_SIZE = 512


def _is_sha256_hex(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_transformation_binding(
    transformation: Mapping[str, object],
    *,
    profile: DeploymentProfile,
    subject: Path,
    subject_sha256: str,
    baseline_image_id: str,
    subject_image_id: str,
    expected_format: str,
    source_commit: str,
    source_sha256: str,
) -> None:
    if (
        set(transformation)
        != {
            "conversion",
            "format",
            "quantization",
            "source",
            "subject",
        }
        or transformation.get("format") != expected_format
    ):
        raise RuntimeError("deployment transformation document is invalid")
    if transformation.get("source") != {
        "repository": profile.source.repository,
        "revision": profile.source.revision,
        "checkpoint_tree_sha256": profile.source.checkpoint_tree_sha256,
        "tokenizer_contract_sha256": profile.source.tokenizer_contract_sha256,
    }:
        raise RuntimeError("deployment transformation source identity is invalid")

    conversion = transformation.get("conversion")
    if not isinstance(conversion, dict) or set(conversion) != {
        "output",
        "runtime_image_digest",
        "tool",
    }:
        raise RuntimeError("deployment transformation conversion is invalid")
    if conversion.get("runtime_image_digest") != baseline_image_id or conversion.get(
        "tool"
    ) != {
        "name": "llama.cpp/convert_hf_to_gguf.py",
        "source_commit": source_commit,
        "source_sha256": source_sha256,
        "source_tag": "b10015",
    }:
        raise RuntimeError("deployment transformation conversion identity is invalid")
    intermediate = conversion.get("output")
    if (
        not isinstance(intermediate, dict)
        or set(intermediate) != {"byte_length", "filename", "sha256", "type"}
        or intermediate.get("filename") != profile.intermediate_name
        or intermediate.get("type") != "BF16"
        or not _is_sha256_hex(intermediate.get("sha256"))
        or isinstance(intermediate.get("byte_length"), bool)
        or not isinstance(intermediate.get("byte_length"), int)
        or intermediate["byte_length"] <= 0
    ):
        raise RuntimeError("deployment transformation intermediate identity is invalid")

    if transformation.get("quantization") != {
        "runtime_image_digest": subject_image_id,
        "tool": "llama-quantize",
        "type": profile.quantization,
    }:
        raise RuntimeError("deployment transformation quantization identity is invalid")
    if transformation.get("subject") != {
        "filename": subject.name,
        "sha256": subject_sha256,
        "byte_length": subject.stat().st_size,
    }:
        raise RuntimeError("deployment transformation subject identity is invalid")


def validate_runtime_spec_bindings(
    *,
    profile: DeploymentProfile,
    baseline_spec: Mapping[str, object],
    subject_spec: Mapping[str, object],
    subject_sha256: str,
    subject_byte_length: int,
) -> None:
    baseline_settings = baseline_spec.get("settings")
    expected_baseline_settings = {
        "batch_size": 1,
        "checkpoint_tree_sha256": profile.source.checkpoint_tree_sha256,
        "context_length": profile.corpus.context_length,
        "immutable_revision": profile.source.revision,
        "max_output_tokens": 1,
        "offline": True,
        "seed": _SEED,
        "timeout_seconds": _BASELINE_TIMEOUT_SECONDS,
        "tokenizer_metadata_sha256": profile.source.tokenizer_contract_sha256,
    }
    if baseline_spec.get("model_id") != profile.source.repository or (
        baseline_settings != expected_baseline_settings
    ):
        raise RuntimeError("deployment baseline runtime specification is not pinned")

    subject_settings = subject_spec.get("settings")
    if (
        subject_spec.get("model_id") != f"gguf-sha256-{subject_sha256}.gguf"
        or not isinstance(subject_settings, dict)
        or set(subject_settings) != LLAMA_CPP_REQUEST_SETTINGS
        or subject_settings.get("artifact_sha256") != subject_sha256
        or subject_settings.get("artifact_byte_length") != subject_byte_length
        or subject_settings.get("batch_size") != 1
        or subject_settings.get("context_length") != profile.corpus.context_length
        or subject_settings.get("cpu_threads") != _SUBJECT_CPU_THREADS
        or subject_settings.get("max_output_tokens") != 1
        or subject_settings.get("prompt_batch_size") != _SUBJECT_PROMPT_BATCH_SIZE
        or subject_settings.get("prompt_microbatch_size")
        != _SUBJECT_PROMPT_MICROBATCH_SIZE
        or subject_settings.get("seed") != _SEED
        or subject_settings.get("timeout_seconds") != _SUBJECT_TIMEOUT_SECONDS
    ):
        raise RuntimeError(
            "deployment subject runtime specification is not bound to the GGUF bytes"
        )
