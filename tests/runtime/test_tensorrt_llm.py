from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from invarlock.core.runtime_provider import (
    EvaluationRecord,
    ModelRuntimeSpec,
    RuntimeArtifactResources,
    RuntimeBehavioralSchedule,
    RuntimeProvider,
    RuntimeProviderInputPreflight,
    TensorRTLLMArtifactIdentity,
    build_runtime_behavioral_schedule_from_material,
    evaluation_input_parts_sha256,
)
from invarlock.runtime_providers import tensorrt_llm as tensorrt_llm_provider
from invarlock.runtime_providers import tensorrt_llm_session as tensorrt_llm_session
from invarlock.runtime_providers.tensorrt_llm import TensorRTLLMProvider
from invarlock.runtime_providers.tensorrt_llm_session import (
    TensorRTLLMExecutionError,
)
from tests._support_prompt import text_parts
from tests.runtime._support import (
    _BACKEND_BUILD_SHA256,
    _BACKEND_VERSION,
    _IMAGE_DIGEST,
    _REQUIRES_POSIX_PINNING,
    _batch,
    _bundle,
    _configure_tensorrt_boundary,
    _record,
    _runtime_inputs,
    _write_fake_runner,
)
from tests.runtime._support_scoring import (
    assert_receipt_binds_records,
    score_ordered_pair,
)


@pytest.fixture(autouse=True)
def _authenticated_container_boundary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _configure_tensorrt_boundary(monkeypatch, tmp_path)


def test_tensorrt_llm_config_identity_capabilities_and_private_bindings(
    tmp_path: Path,
) -> None:
    spec, bindings, _context = _runtime_inputs(tmp_path)
    provider = TensorRTLLMProvider()

    provider.validate_config(spec)
    identity = provider.identify_artifact(spec)

    assert isinstance(provider, RuntimeProvider)
    assert identity.bundle_name == spec.model_id
    assert (
        identity.engine_bundle_tree_sha256
        == (spec.settings["engine_bundle_tree_sha256"])
    )
    assert provider.capabilities().artifact_formats == ("tensorrt_llm_engine",)
    assert provider.capabilities().metrics == ("exact_match",)
    assert provider.capabilities().execution_modes == ("container",)
    assert provider.capabilities().tasks == ("text_causal",)
    assert str(bindings.engine_bundle_path) not in repr(bindings)
    assert str(bindings.tokenizer_contract_path) not in repr(bindings)
    assert str(bindings.runner_executable_path) not in repr(bindings)
    assert all("path" not in name for name in spec.settings)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("provider", "provider_name"),
        ("unknown", "unsupported tensorrt_llm setting"),
        ("missing", "missing tensorrt_llm setting"),
        ("digest", "lowercase sha256 digest"),
        ("boolean_integer", "positive integer"),
        ("negative_seed", "non-negative integer"),
        ("spacing", "canonical single spacing"),
        ("compute", "major.minor notation"),
        ("model_id", "privacy-safe full engine digest name"),
    ],
)
def test_tensorrt_llm_config_rejects_noncanonical_settings(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    spec, _bindings, _context = _runtime_inputs(tmp_path)
    settings = dict(spec.settings)
    provider_name = spec.provider_name
    model_id = spec.model_id
    if mutation == "provider":
        provider_name = "other"
    elif mutation == "unknown":
        settings["unknown"] = "value"
    elif mutation == "missing":
        settings.pop("backend_version")
    elif mutation == "digest":
        settings["backend_build_sha256"] = "BAD"
    elif mutation == "boolean_integer":
        settings["batch_size"] = True
    elif mutation == "negative_seed":
        settings["seed"] = -1
    elif mutation == "spacing":
        settings["backend_version"] = "TensorRT  LLM"
    elif mutation == "compute":
        settings["target_compute_capability"] = "sm90"
    else:
        model_id = "local-engine"

    invalid = replace(
        spec,
        provider_name=provider_name,
        model_id=model_id,
        settings=settings,
    )
    with pytest.raises(ValueError, match=message):
        TensorRTLLMProvider().validate_config(invalid)


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        ({"strict": False}, "strict mode"),
        ({"allow_network": True}, "disable network"),
        ({"container_image_digest": None}, "container image"),
        ({"artifact_identity_sha256": None}, "artifact identity"),
        ({"artifact_identity_sha256": "0" * 64}, "does not match"),
        ({"device_kind": "cpu"}, "CUDA device"),
        ({"provider_state": None}, "runtime bindings"),
        ({"scorer": lambda *_args: None}, "in-process scorer"),
    ],
)
def test_tensorrt_llm_open_rejects_missing_security_bindings(
    tmp_path: Path, replacement: dict[str, object], message: str
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    with pytest.raises((ValueError, TensorRTLLMExecutionError), match=message):
        TensorRTLLMProvider().open(spec, replace(context, **replacement))


def test_tensorrt_llm_rejects_host_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    monkeypatch.delenv("INVARLOCK_CONTAINER_EXECUTION", raising=False)
    monkeypatch.setattr(
        tensorrt_llm_provider,
        "strict_container_boundary_present",
        lambda: False,
    )
    with pytest.raises(ValueError, match="container boundary"):
        TensorRTLLMProvider().open(spec, context)


def test_tensorrt_llm_rejects_marker_only_container_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    monkeypatch.setenv("INVARLOCK_CONTAINER_EXECUTION", "1")
    monkeypatch.setattr(
        tensorrt_llm_provider,
        "strict_container_boundary_present",
        lambda: False,
    )
    with pytest.raises(ValueError, match="container boundary"):
        TensorRTLLMProvider().open(spec, context)


def test_tensorrt_llm_rejects_unobserved_runtime_image_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_DIGEST", "sha256:" + "f" * 64)

    with pytest.raises(ValueError, match="does not match the container context"):
        TensorRTLLMProvider().open(spec, context)

    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_DIGEST", _IMAGE_DIGEST)
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE", "mutable:tag")
    with pytest.raises(ValueError, match="embed the exact runtime image digest"):
        TensorRTLLMProvider().open(spec, context)


def test_tensorrt_llm_rejects_tokenizer_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, bindings, context = _runtime_inputs(tmp_path)
    monkeypatch.setenv("INVARLOCK_CONTAINER_EXECUTION", "1")
    bindings.tokenizer_contract_path.write_bytes(b"changed")
    with pytest.raises(TensorRTLLMExecutionError, match="digest"):
        TensorRTLLMProvider().open(spec, context)


def test_tensorrt_llm_snapshot_rejects_multi_rank_engine(tmp_path: Path) -> None:
    source = _bundle(tmp_path / "source")
    config = json.loads(source.joinpath("config.json").read_text(encoding="utf-8"))
    config["pretrained_config"]["mapping"] = {
        "pp_size": 1,
        "tp_size": 2,
        "world_size": 2,
    }
    source.joinpath("config.json").write_text(
        json.dumps(config, sort_keys=True, separators=(",", ":")), encoding="utf-8"
    )
    source.joinpath("rank1.engine").write_bytes(b"second rank")

    with pytest.raises(TensorRTLLMExecutionError, match="single-rank"):
        tensorrt_llm_session._snapshot_bundle(  # noqa: SLF001
            source, tmp_path / "destination"
        )


def test_tensorrt_llm_prepare_execution_binds_root_confined_resources(
    tmp_path: Path,
) -> None:
    spec, bindings, _context = _runtime_inputs(tmp_path)
    root = Path("/")

    context = TensorRTLLMProvider().prepare_execution(
        spec,
        RuntimeArtifactResources(
            root=root,
            primary_artifact=str(bindings.engine_bundle_path).removeprefix("/"),
            support_resources={
                "tokenizer_contract": str(
                    bindings.tokenizer_contract_path
                ).removeprefix("/"),
            },
            device_kind="cuda",
            container_image_digest=_IMAGE_DIGEST,
        ),
    )

    assert context.provider_state == bindings
    assert context.allow_network is False
    assert str(tmp_path) not in repr(context)


def test_tensorrt_llm_prepare_execution_rejects_missing_tokenizer(
    tmp_path: Path,
) -> None:
    spec, bindings, _context = _runtime_inputs(tmp_path)
    root = Path("/")
    resources = RuntimeArtifactResources(
        root=root,
        primary_artifact=str(bindings.engine_bundle_path).removeprefix("/"),
        support_resources={},
        device_kind="cuda",
        container_image_digest=_IMAGE_DIGEST,
    )

    with pytest.raises(ValueError, match="tokenizer_contract"):
        TensorRTLLMProvider().prepare_execution(spec, resources)


def test_tensorrt_llm_authenticates_engine_without_loading_backend(
    tmp_path: Path,
) -> None:
    spec, bindings, _context = _runtime_inputs(tmp_path)
    provider = TensorRTLLMProvider()

    assert provider.authenticate_artifact(spec, bindings.engine_bundle_path) == (
        provider.identify_artifact(spec)
    )

    bindings.engine_bundle_path.joinpath("rank0.engine").write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity does not match"):
        provider.authenticate_artifact(spec, bindings.engine_bundle_path)


def _tensorrt_llm_preflight_inputs(
    tmp_path: Path,
) -> tuple[ModelRuntimeSpec, RuntimeArtifactResources]:
    spec, bindings, _context = _runtime_inputs(tmp_path)
    return spec, RuntimeArtifactResources(
        root=tmp_path,
        primary_artifact=bindings.engine_bundle_path.relative_to(tmp_path).as_posix(),
        support_resources={
            "tokenizer_contract": bindings.tokenizer_contract_path.relative_to(
                tmp_path
            ).as_posix(),
        },
        device_kind="cuda",
        container_image_digest=_IMAGE_DIGEST,
    )


def _tensorrt_llm_preflight_schedule(
    *, task: str = "text_causal"
) -> RuntimeBehavioralSchedule:
    return build_runtime_behavioral_schedule_from_material(
        dataset_identity={
            "provider": "local",
            "dataset_name": None,
            "config_name": None,
            "revision": None,
            "split": "qualification",
        },
        records=[
            {
                "record_id": "qualification/0",
                "input_parts": [
                    {
                        "kind": "text",
                        "role": "prompt",
                        "text": "Prompt",
                        "sha256": hashlib.sha256(b"Prompt").hexdigest(),
                    }
                ],
                "expected_output": "A",
            }
        ],
        task=task,
    )


def test_tensorrt_llm_input_preflight_authenticates_without_runtime_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, resources = _tensorrt_llm_preflight_inputs(tmp_path)
    provider = TensorRTLLMProvider()

    def unexpected_runtime_probe(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("input preflight must not probe the runner or GPU")

    monkeypatch.setattr(
        tensorrt_llm_provider,
        "inspect_tensorrt_llm_inputs",
        unexpected_runtime_probe,
    )
    monkeypatch.setattr(
        tensorrt_llm_provider,
        "official_tensorrt_llm_runner_path",
        unexpected_runtime_probe,
    )

    assert isinstance(provider, RuntimeProviderInputPreflight)
    assert (
        provider.validate_evaluation_inputs(
            spec, resources, _tensorrt_llm_preflight_schedule()
        )
        is None
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"batch_size": 9}, "batch_size exceeds the engine build limit"),
        ({"context_length": 257}, "context_length exceeds the engine build limit"),
        (
            {"max_output_tokens": 257},
            "context and output lengths exceed the engine sequence limit",
        ),
    ],
)
def test_tensorrt_llm_input_preflight_enforces_engine_limits(
    tmp_path: Path, overrides: dict[str, object], message: str
) -> None:
    spec, resources = _tensorrt_llm_preflight_inputs(tmp_path)
    bounded_spec = replace(spec, settings={**spec.settings, **overrides})

    with pytest.raises(ValueError, match=message):
        TensorRTLLMProvider().validate_evaluation_inputs(
            bounded_spec, resources, _tensorrt_llm_preflight_schedule()
        )


def test_tensorrt_llm_input_preflight_rejects_unsupported_schedule_task(
    tmp_path: Path,
) -> None:
    spec, resources = _tensorrt_llm_preflight_inputs(tmp_path)

    with pytest.raises(ValueError, match="does not support schedule task"):
        TensorRTLLMProvider().validate_evaluation_inputs(
            spec,
            resources,
            _tensorrt_llm_preflight_schedule(task="vision_text_generation"),
        )


def test_tensorrt_llm_input_preflight_and_preparation_require_cuda(
    tmp_path: Path,
) -> None:
    spec, resources = _tensorrt_llm_preflight_inputs(tmp_path)
    cpu_resources = replace(resources, device_kind="cpu")
    provider = TensorRTLLMProvider()

    with pytest.raises(ValueError, match="input preflight requires a CUDA device"):
        provider.validate_evaluation_inputs(
            spec,
            cpu_resources,
            _tensorrt_llm_preflight_schedule(),
        )
    with pytest.raises(ValueError, match="preparation requires a CUDA device"):
        provider.prepare_execution(spec, cpu_resources)


def test_tensorrt_llm_open_rejects_bound_engine_identity_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    provider = TensorRTLLMProvider()
    identity = provider.identify_artifact(spec)
    monkeypatch.setattr(
        tensorrt_llm_provider,
        "read_tensorrt_llm_artifact_identity",
        lambda *_args, **_kwargs: replace(identity, engine_metadata_sha256="0" * 64),
    )
    with pytest.raises(ValueError, match="bound TensorRT-LLM artifact identity"):
        provider.open(spec, context)


@pytest.mark.parametrize(
    ("resource_name", "message"),
    [
        ("tokenizer", "tokenizer contract fields are not closed"),
        ("engine_config", "engine config fields are not closed"),
    ],
)
def test_tensorrt_llm_input_preflight_rejects_malformed_static_contracts(
    tmp_path: Path, resource_name: str, message: str
) -> None:
    spec, resources = _tensorrt_llm_preflight_inputs(tmp_path)
    resource_path = (
        resources.support_path("tokenizer_contract")
        if resource_name == "tokenizer"
        else resources.primary_path() / "config.json"
    )
    resource_path.write_text("{}", encoding="utf-8")

    with pytest.raises(TensorRTLLMExecutionError, match=message):
        TensorRTLLMProvider().validate_evaluation_inputs(
            spec, resources, _tensorrt_llm_preflight_schedule()
        )


def test_tensorrt_llm_input_preflight_rejects_tokenizer_digest_mismatch(
    tmp_path: Path,
) -> None:
    spec, resources = _tensorrt_llm_preflight_inputs(tmp_path)
    mismatched_spec = replace(
        spec,
        settings={**spec.settings, "tokenizer_metadata_sha256": "0" * 64},
    )

    with pytest.raises(ValueError, match="tokenizer contract digest does not match"):
        TensorRTLLMProvider().validate_evaluation_inputs(
            mismatched_spec, resources, _tensorrt_llm_preflight_schedule()
        )


@pytest.mark.parametrize("resource_name", ["tokenizer", "engine_config"])
def test_tensorrt_llm_input_preflight_detects_static_input_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    resource_name: str,
) -> None:
    spec, resources = _tensorrt_llm_preflight_inputs(tmp_path)
    resource_path = (
        resources.support_path("tokenizer_contract")
        if resource_name == "tokenizer"
        else resources.primary_path() / "config.json"
    )
    real_identity_reader = tensorrt_llm_provider.read_tensorrt_llm_artifact_identity

    def mutate_after_engine_authentication(
        artifact_path: Path,
        *,
        target_compute_capability: str,
        tokenizer_metadata_sha256: str,
    ) -> TensorRTLLMArtifactIdentity:
        identity = real_identity_reader(
            artifact_path,
            target_compute_capability=target_compute_capability,
            tokenizer_metadata_sha256=tokenizer_metadata_sha256,
        )
        resource_path.write_bytes(resource_path.read_bytes() + b" ")
        return identity

    monkeypatch.setattr(
        tensorrt_llm_provider,
        "read_tensorrt_llm_artifact_identity",
        mutate_after_engine_authentication,
    )

    with pytest.raises(
        TensorRTLLMExecutionError, match="pinned file (identity|digest) changed"
    ):
        TensorRTLLMProvider().validate_evaluation_inputs(
            spec, resources, _tensorrt_llm_preflight_schedule()
        )


@_REQUIRES_POSIX_PINNING
def test_tensorrt_llm_scores_in_order_and_emits_bound_receipt(
    tmp_path: Path,
) -> None:
    spec, bindings, _context = _runtime_inputs(tmp_path)
    provider = TensorRTLLMProvider()
    root = Path("/")
    context = provider.prepare_execution(
        spec,
        RuntimeArtifactResources(
            root=root,
            primary_artifact=str(bindings.engine_bundle_path).removeprefix("/"),
            support_resources={
                "tokenizer_contract": str(
                    bindings.tokenizer_contract_path
                ).removeprefix("/"),
            },
            device_kind="cuda",
            container_image_digest=_IMAGE_DIGEST,
        ),
    )
    session = provider.open(spec, context)

    observation, receipt = score_ordered_pair(session, _batch)
    with pytest.raises(ValueError, match="configured batch_size"):
        session.score(
            _batch(*(_record(f"extra/{index}", "prompt") for index in range(5)))
        )
    assert receipt.backend.name == "TensorRT-LLM"
    assert receipt.backend.version == _BACKEND_VERSION
    assert receipt.backend.binary_sha256 == spec.settings["runner_binary_sha256"]
    assert receipt.backend.build_sha256 == _BACKEND_BUILD_SHA256
    assert receipt.backend.source_sha256 is None
    assert receipt.artifact_identity == provider.identify_artifact(spec)
    assert receipt.outer_image_digest == _IMAGE_DIGEST
    assert receipt.device.device_name == "Observed NVIDIA H200"
    assert receipt.device.compute_capability == "9.0"
    assert receipt.device.driver_version == "570.00"
    assert receipt.device.cuda_runtime_version == "12.8"
    assert_receipt_binds_records(receipt, observation)

    session.close()
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.score(_batch(_record("c", "gamma")))


def _batch_response(outputs: object, **extra: object) -> bytes:
    return json.dumps(
        {
            "format_version": "invarlock/tensorrt-llm-runner-batch-response-v1",
            "outputs": outputs,
            **extra,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()


def test_tensorrt_llm_batch_timeout_preserves_per_record_deadline_with_finite_cap() -> (
    None
):
    assert (
        tensorrt_llm_session._batch_timeout_seconds(  # noqa: SLF001
            per_record_timeout=30,
            record_count=8,
        )
        == 240
    )
    assert (
        tensorrt_llm_session._batch_timeout_seconds(  # noqa: SLF001
            per_record_timeout=3600,
            record_count=1024,
        )
        == 24 * 60 * 60
    )
    with pytest.raises(ValueError, match="outside the time bound"):
        tensorrt_llm_session._batch_timeout_seconds(  # noqa: SLF001
            per_record_timeout=30,
            record_count=0,
        )


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (_batch_response([], extra=True), "unexpected fields"),
        (_batch_response([]), "count does not match"),
        (
            _batch_response(
                [
                    {"output_text": "B", "record_id": "b"},
                    {"output_text": "A", "record_id": "a"},
                ]
            ),
            "order does not match",
        ),
        (
            _batch_response(
                [
                    {"extra": True, "output_text": "A", "record_id": "a"},
                    {"output_text": "B", "record_id": "b"},
                ]
            ),
            "fields are not closed",
        ),
        (
            _batch_response(
                [
                    {"output_text": None, "record_id": "a"},
                    {"output_text": "B", "record_id": "b"},
                ]
            ),
            "valid user-visible text",
        ),
        (
            _batch_response(
                [
                    {
                        "output_text": "x" * ((2 * 1024 * 1024) + 1),
                        "record_id": "a",
                    },
                    {"output_text": "B", "record_id": "b"},
                ]
            ),
            "byte limit",
        ),
    ],
)
def test_tensorrt_llm_batch_response_fails_closed(
    payload: bytes,
    message: str,
) -> None:
    with pytest.raises(TensorRTLLMExecutionError, match=message):
        tensorrt_llm_session._validated_batch_response(  # noqa: SLF001
            payload,
            expected_record_ids=("a", "b"),
        )


@_REQUIRES_POSIX_PINNING
def test_tensorrt_llm_rejects_runner_identity_mismatch(tmp_path: Path) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    wrong_version = ModelRuntimeSpec(
        provider_name=spec.provider_name,
        model_id=spec.model_id,
        settings={**spec.settings, "backend_version": "1.2.2"},
    )
    with pytest.raises(TensorRTLLMExecutionError, match="identity"):
        TensorRTLLMProvider().open(wrong_version, context)


@_REQUIRES_POSIX_PINNING
def test_tensorrt_llm_rejects_observed_compute_capability_mismatch(
    tmp_path: Path,
) -> None:
    spec, bindings, context = _runtime_inputs(tmp_path)
    _write_fake_runner(bindings.runner_executable_path, compute_capability="8.9")
    runner_sha256 = hashlib.sha256(
        bindings.runner_executable_path.read_bytes()
    ).hexdigest()
    mismatched_runner = ModelRuntimeSpec(
        provider_name=spec.provider_name,
        model_id=spec.model_id,
        settings={**spec.settings, "runner_binary_sha256": runner_sha256},
    )

    with pytest.raises(TensorRTLLMExecutionError, match="observed CUDA"):
        TensorRTLLMProvider().open(mismatched_runner, context)


@_REQUIRES_POSIX_PINNING
def test_tensorrt_llm_rejects_input_digest_and_runner_path_swap(
    tmp_path: Path,
) -> None:
    spec, bindings, context = _runtime_inputs(tmp_path)
    session = TensorRTLLMProvider().open(spec, context)
    invalid = EvaluationRecord(
        record_id="bad-digest",
        input_text="alpha",
        input_parts=text_parts("alpha"),
        input_sha256=evaluation_input_parts_sha256(text_parts("alpha")),
    )
    object.__setattr__(invalid, "input_sha256", "0" * 64)
    with pytest.raises(ValueError, match="does not match authenticated input material"):
        session.score(_batch(invalid))
    with pytest.raises(ValueError, match="supports only text_causal"):
        session.score(
            replace(
                _batch(_record("wrong-task", "alpha")),
                task="vision_text_generation",
            )
        )

    bindings.runner_executable_path.unlink()
    _write_fake_runner(bindings.runner_executable_path)
    with pytest.raises(TensorRTLLMExecutionError, match="identity changed"):
        session.score(_batch(_record("a", "alpha")))
    run_root = session._run_directory.path  # noqa: SLF001
    session.close()
    assert not run_root.exists()


@_REQUIRES_POSIX_PINNING
def test_tensorrt_llm_uses_private_engine_and_tokenizer_snapshots(
    tmp_path: Path,
) -> None:
    spec, bindings, context = _runtime_inputs(tmp_path)
    session = TensorRTLLMProvider().open(spec, context)

    # Engine execution uses the authenticated private bundle snapshot.
    bindings.engine_bundle_path.joinpath("rank0.engine").write_bytes(b"source changed")
    observation = session.score(_batch(_record("a", "alpha")))
    assert observation.records[0].output_text == "OUT:alpha"

    session._tokenizer_snapshot.chmod(0o600)  # noqa: SLF001
    session._tokenizer_snapshot.write_bytes(b"snapshot changed")  # noqa: SLF001
    with pytest.raises(TensorRTLLMExecutionError, match="tokenizer contract changed"):
        session.score(_batch(_record("b", "beta")))
    run_root = session._run_directory.path  # noqa: SLF001
    session.close()
    assert not run_root.exists()


def test_tensorrt_llm_modules_remain_torch_free() -> None:
    root = Path.cwd() / "src" / "invarlock" / "runtime_providers"
    source = "\n".join(
        root.joinpath(name).read_text(encoding="utf-8")
        for name in (
            "tensorrt_llm.py",
            "_network_routes.py",
            "_tensorrt_llm_execution.py",
            "_tensorrt_llm_generation.py",
            "_tensorrt_llm_inspection.py",
            "tensorrt_llm_runner.py",
            "tensorrt_llm_session.py",
        )
    )
    assert "import torch" not in source
    assert "import tensorrt" not in source
    assert "import transformers" not in source
