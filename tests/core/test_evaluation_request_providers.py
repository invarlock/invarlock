"""Provider capabilities, supported metrics and task-specific input mappings."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import invarlock.core.evaluation_request as evaluation_request
from invarlock.core.evaluation_request import (
    EvaluationRequestError,
    ProviderResolver,
    load_evaluation_request,
)
from invarlock.core.runtime_provider import (
    ModelRuntimeSpec,
    RuntimeProviderCapabilities,
)
from invarlock.core.schedule_preparation import LocalDatasetRequest
from tests.core._support_requests import (
    _run_comparison,
    _runtime,
    _write_request,
)


class _TaskContractProvider:
    abi_version = "1"

    def __init__(self, name: str, *, tasks: tuple[str, ...]) -> None:
        self.name = name
        self._capabilities = RuntimeProviderCapabilities(
            provider_name=name,
            artifact_formats=("hf_snapshot",),
            tasks=tasks,
            metrics=("exact_match",),
            execution_modes=("in_process",),
            required_extra=None,
            required_image=None,
        )

    def validate_config(self, _spec: ModelRuntimeSpec) -> None:
        return None

    def capabilities(self) -> RuntimeProviderCapabilities:
        return self._capabilities


def _task_provider_resolver(
    task_support: dict[str, tuple[str, ...]],
) -> ProviderResolver:
    providers = {
        name: _TaskContractProvider(name, tasks=tasks)
        for name, tasks in task_support.items()
    }
    return lambda name: providers[name]  # type: ignore[return-value]


@pytest.mark.parametrize(
    "setting",
    ["allow_network", "trust_remote_code", "plugin_install", "host_path"],
)
def test_provider_owned_settings_reject_capability_grants(
    tmp_path: Path, setting: str
) -> None:
    payload, comparison = _run_comparison(tmp_path)
    runtime = _runtime(comparison, "baseline")
    settings = runtime["settings"]
    assert isinstance(settings, dict)
    settings[setting] = True

    with pytest.raises(EvaluationRequestError, match="unsupported hf_transformers"):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


def test_provider_owned_settings_reject_unknown_setting(tmp_path: Path) -> None:
    payload, comparison = _run_comparison(tmp_path)
    runtime = _runtime(comparison, "subject")
    settings = runtime["settings"]
    assert isinstance(settings, dict)
    settings["socket_access"] = True

    with pytest.raises(EvaluationRequestError, match="unsupported hf_transformers"):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


def test_runtime_settings_are_model_runtime_spec_scalars(tmp_path: Path) -> None:
    payload, comparison = _run_comparison(tmp_path)
    runtime = _runtime(comparison, "baseline")
    settings = runtime["settings"]
    assert isinstance(settings, dict)
    settings["batch_size"] = [1]

    with pytest.raises(EvaluationRequestError, match="batch_size"):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


def test_unknown_runtime_provider_fails_closed(tmp_path: Path) -> None:
    payload, comparison = _run_comparison(tmp_path)
    runtime = _runtime(comparison, "subject")
    runtime["provider"] = "missing_provider"

    with pytest.raises(EvaluationRequestError, match="not installed or authorized"):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


def test_provider_resolution_rejects_identity_abi_and_unexpected_loader_failures() -> (
    None
):
    wrong_identity = _TaskContractProvider("other", tasks=("text_causal",))
    with pytest.raises(EvaluationRequestError, match="identity mismatch"):
        evaluation_request._resolve_provider(
            "requested",
            resolver=lambda _name: wrong_identity,  # type: ignore[arg-type]
        )

    wrong_abi = _TaskContractProvider("requested", tasks=("text_causal",))
    wrong_abi.abi_version = "unsupported"
    with pytest.raises(EvaluationRequestError, match="unsupported ABI"):
        evaluation_request._resolve_provider(
            "requested",
            resolver=lambda _name: wrong_abi,  # type: ignore[arg-type]
        )

    def broken_resolver(_name: str) -> object:
        raise RuntimeError("entry-point loader failed")

    with pytest.raises(EvaluationRequestError, match="could not be resolved"):
        evaluation_request._resolve_provider(
            "requested",
            resolver=broken_resolver,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "metric", ["loss", "accuracy", "python:custom_metric", "exact_match_v2"]
)
def test_metric_is_closed(tmp_path: Path, metric: str) -> None:
    payload, comparison = _run_comparison(tmp_path)
    comparison["metric"] = metric

    with pytest.raises(EvaluationRequestError, match="metric"):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


def test_normalized_nll_is_supported_by_both_hf_runtime_sides(tmp_path: Path) -> None:
    payload, comparison = _run_comparison(tmp_path)
    comparison["metric"] = "normalized_nll_per_utf8_byte"

    request = load_evaluation_request(
        _write_request(tmp_path / "request.yaml", payload)
    )

    assert request.comparison.metric == "normalized_nll_per_utf8_byte"


def test_request_selects_exactly_one_text_scorer_extension(tmp_path: Path) -> None:
    payload, comparison = _run_comparison(tmp_path)
    comparison.pop("metric")
    comparison["scorer_extension"] = {
        "format_version": "invarlock/scorer-extension-binding-v1",
        "scorer_abi": "1",
        "scorer_id": "example.casefold_exact",
        "scorer_version": "1.0.0",
        "descriptor_sha256": "d" * 64,
        "configuration": {},
        "configuration_sha256": hashlib.sha256(b"{}").hexdigest(),
    }

    request = load_evaluation_request(
        _write_request(tmp_path / "extension.yaml", payload)
    )
    assert request.comparison.metric is None
    assert request.comparison.collection_metric == "exact_match"
    assert request.comparison.scorer_extension is not None
    assert request.comparison.scorer_extension.scorer_id == "example.casefold_exact"

    comparison["metric"] = "exact_match"
    with pytest.raises(EvaluationRequestError, match="not valid under any") as caught:
        load_evaluation_request(_write_request(tmp_path / "both.yaml", payload))
    assert "models/baseline" not in str(caught.value)

    comparison.pop("metric")
    comparison.pop("scorer_extension")
    with pytest.raises(EvaluationRequestError, match="not valid under any"):
        load_evaluation_request(_write_request(tmp_path / "neither.yaml", payload))


def test_request_task_must_be_canonical_and_declared_by_both_providers(
    tmp_path: Path,
) -> None:
    payload, comparison = _run_comparison(tmp_path)
    comparison["task"] = "vision_text_generation"
    with pytest.raises(EvaluationRequestError, match="does not support task"):
        load_evaluation_request(_write_request(tmp_path / "vision.yaml", payload))

    comparison["task"] = "vision/text"
    with pytest.raises(EvaluationRequestError, match="task"):
        load_evaluation_request(_write_request(tmp_path / "invalid.yaml", payload))


def test_future_task_contract_accepts_matching_providers_and_names_mismatched_side(
    tmp_path: Path,
) -> None:
    payload, comparison = _run_comparison(tmp_path)
    comparison["task"] = "audio_transcription_review"
    _runtime(comparison, "baseline")["provider"] = "baseline_future"
    _runtime(comparison, "subject")["provider"] = "subject_future"
    request_path = _write_request(tmp_path / "future.yaml", payload)

    matching = _task_provider_resolver(
        {
            "baseline_future": ("audio_transcription_review",),
            "subject_future": ("audio_transcription_review",),
        }
    )
    request = load_evaluation_request(request_path, provider_resolver=matching)
    assert request.comparison.task == "audio_transcription_review"

    mismatched = _task_provider_resolver(
        {
            "baseline_future": ("audio_transcription_review",),
            "subject_future": ("text_causal",),
        }
    )
    with pytest.raises(
        EvaluationRequestError,
        match=(
            r"comparison\.subject\.runtime provider 'subject_future' "
            r"does not support task 'audio_transcription_review'"
        ),
    ):
        load_evaluation_request(request_path, provider_resolver=mismatched)


def test_request_rejects_metric_not_declared_by_resolved_provider(
    tmp_path: Path,
) -> None:
    payload, comparison = _run_comparison(tmp_path)
    comparison["metric"] = "normalized_nll_per_utf8_byte"
    for side_name in ("baseline", "subject"):
        _runtime(comparison, side_name)["provider"] = f"{side_name}_exact_only"
    resolver = _task_provider_resolver(
        {
            "baseline_exact_only": ("text_causal",),
            "subject_exact_only": ("text_causal",),
        }
    )

    with pytest.raises(EvaluationRequestError, match="does not support metric"):
        load_evaluation_request(
            _write_request(tmp_path / "unsupported-metric.yaml", payload),
            provider_resolver=resolver,
        )


def _content_request(
    tmp_path: Path,
    *,
    task: str,
    role: str,
    baseline_provider: str,
    subject_provider: str,
) -> tuple[dict[str, object], dict[str, object], ProviderResolver]:
    payload, comparison = _run_comparison(tmp_path)
    comparison["task"] = task
    dataset = comparison["dataset"]
    assert isinstance(dataset, dict)
    dataset.update(
        {
            "content_role": role,
            "content_id_field": "content_id",
            "content_sha256_field": "content_sha256",
            "content_byte_length_field": "content_bytes",
            "content_media_type_field": "content_media_type",
        }
    )
    _runtime(comparison, "baseline")["provider"] = baseline_provider
    _runtime(comparison, "subject")["provider"] = subject_provider
    resolver = _task_provider_resolver(
        {
            baseline_provider: (task,),
            subject_provider: (task,),
        }
    )
    return payload, dataset, resolver


def test_run_request_authenticates_content_role_with_all_content_mappings(
    tmp_path: Path,
) -> None:
    payload, dataset, resolver = _content_request(
        tmp_path,
        task="vision_text_generation",
        role="image",
        baseline_provider="baseline_vision",
        subject_provider="subject_vision",
    )

    request = load_evaluation_request(
        _write_request(tmp_path / "vision.yaml", payload),
        provider_resolver=resolver,
    )

    assert isinstance(request.comparison.dataset, LocalDatasetRequest)
    assert request.comparison.dataset.content_role == "image"

    del dataset["content_role"]
    with pytest.raises(EvaluationRequestError, match="content_role"):
        load_evaluation_request(
            _write_request(tmp_path / "missing-role.yaml", payload),
            provider_resolver=resolver,
        )


def test_run_request_accepts_future_content_role_and_rejects_mapping_collision(
    tmp_path: Path,
) -> None:
    payload, dataset, resolver = _content_request(
        tmp_path,
        task="audio_text_generation",
        role="audio",
        baseline_provider="baseline_audio",
        subject_provider="subject_audio",
    )

    request = load_evaluation_request(
        _write_request(tmp_path / "audio.yaml", payload),
        provider_resolver=resolver,
    )

    assert isinstance(request.comparison.dataset, LocalDatasetRequest)
    assert request.comparison.dataset.content_role == "audio"
    assert request.comparison.dataset.content_media_type_field == ("content_media_type")

    dataset["content_id_field"] = "prompt"
    with pytest.raises(EvaluationRequestError, match="field mappings.*distinct"):
        load_evaluation_request(
            _write_request(tmp_path / "colliding-fields.yaml", payload),
            provider_resolver=resolver,
        )
