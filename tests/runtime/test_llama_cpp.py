from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from invarlock.core.runtime_provider import (
    EvaluationBatch,
    EvaluationRecord,
    ModelRuntimeSpec,
    RuntimeArtifactResources,
    RuntimeExecutionSettings,
    RuntimeProvider,
    RuntimeProviderInputPreflight,
    build_runtime_behavioral_schedule_from_material,
    evaluation_input_parts_sha256,
)
from invarlock.runtime_providers import llama_cpp as llama_cpp
from invarlock.runtime_providers import llama_cpp_session as llama_cpp_session
from invarlock.runtime_providers.llama_cpp import (
    LlamaCppProvider,
    LlamaCppRuntimeBindings,
)
from invarlock.runtime_providers.llama_cpp_session import LlamaCppExecutionError
from tests._support_prompt import text_parts
from tests.runtime._support import _gguf_fixture, _record
from tests.runtime._support_llama_cpp import (
    _BACKEND_VERSION,
    _IMAGE_DIGEST,
    _authenticated_test_cpu,
    _configure_llama_cpp_boundary,
    _runtime_inputs,
)
from tests.runtime._support_scoring import (
    assert_receipt_binds_records,
    score_ordered_pair,
)

_REQUIRES_FD_EXECUTION = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="descriptor-backed executable launch requires Linux /proc/self/fd",
)


@pytest.fixture(autouse=True)
def _authenticated_test_container(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_llama_cpp_boundary(monkeypatch)


def test_llama_cpp_exact_match_output_contract_is_byte_exact_and_fail_closed() -> None:
    assert (
        llama_cpp_session._extract_generated_output(  # noqa: SLF001
            "  caf\N{LATIN SMALL LETTER E WITH ACUTE}\r\n".encode("utf-8") + b"\n\n"
        )
        == "  caf\N{LATIN SMALL LETTER E WITH ACUTE}\r\n"
    )

    with pytest.raises(LlamaCppExecutionError, match="ambiguous backend EOG marker"):
        llama_cpp_session._extract_generated_output(  # noqa: SLF001
            b"visible [end of text]\n\n\n"
        )


def test_llama_cpp_exact_match_command_honors_normal_eos() -> None:
    session = object.__new__(llama_cpp_session.LlamaCppSession)
    session._config = SimpleNamespace(  # noqa: SLF001
        execution_settings=RuntimeExecutionSettings(
            seed=7,
            context_length=256,
            batch_size=1,
            max_output_tokens=16,
            timeout_seconds=30,
        ),
        cpu_threads=4,
        prompt_batch_size=32,
        prompt_microbatch_size=16,
    )

    arguments = session._arguments("/proc/self/fd/7")  # noqa: SLF001

    assert "--ignore-eos" not in arguments
    assert arguments[arguments.index("--n-predict") + 1] == "16"


def test_core_runtime_image_contains_the_llama_provider_without_addin_sources() -> None:
    repository = Path(__file__).resolve().parents[2]
    dockerfile = repository.joinpath("runtime/Dockerfile").read_text(encoding="utf-8")
    dockerignore = repository.joinpath(".dockerignore").read_text(encoding="utf-8")

    assert "COPY src /project/src" in dockerfile
    assert "llama_cpp" in dockerfile
    assert "addins" not in dockerfile
    assert "addins" not in dockerignore
    assert "--ignore-eos" not in dockerfile


def test_gguf_runtime_build_suppresses_only_backend_eog_console_marker() -> None:
    repository = Path(__file__).resolve().parents[2]
    dockerfile = repository.joinpath("runtime/Dockerfile.gguf").read_text(
        encoding="utf-8"
    )
    dockerignore = repository.joinpath(".dockerignore").read_text(encoding="utf-8")
    patch = repository.joinpath("runtime/llama-completion-user-output.patch").read_text(
        encoding="utf-8"
    )

    assert "llama-completion-user-output.patch" in dockerfile
    assert "!runtime/llama-completion-user-output.patch" in dockerignore
    assert 'LOG(" [end of text]\\n");' in patch
    assert "--ignore-eos" not in dockerfile


def _batch(*records: EvaluationRecord) -> EvaluationBatch:
    return EvaluationBatch(schedule_sha256="b" * 64, records=tuple(records))


def _schedule(*, task: str = "text_causal"):
    return build_runtime_behavioral_schedule_from_material(
        dataset_identity={
            "provider": "local",
            "dataset_name": "gguf-preflight-fixture",
            "config_name": None,
            "revision": "a" * 40,
            "split": "validation",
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


def _preflight_resources(
    tmp_path: Path,
    bindings: LlamaCppRuntimeBindings,
    *,
    device_kind: str = "cpu",
) -> RuntimeArtifactResources:
    return RuntimeArtifactResources(
        root=tmp_path,
        primary_artifact=bindings.gguf_path.name,
        support_resources={
            "backend_executable": bindings.executable_path.name,
            "backend_source": bindings.source_archive_path.name,
        },
        device_kind=device_kind,
        container_image_digest=_IMAGE_DIGEST,
    )


def test_llama_cpp_input_preflight_authenticates_static_runtime_without_native_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, bindings, _context = _runtime_inputs(tmp_path)
    provider = LlamaCppProvider()

    def unexpected_probe(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("input preflight must not execute llama.cpp")

    monkeypatch.setattr(llama_cpp, "inspect_llama_cpp_backend", unexpected_probe)
    monkeypatch.setattr(llama_cpp_session, "probe_llama_cpp_version", unexpected_probe)

    assert isinstance(provider, RuntimeProviderInputPreflight)
    assert (
        provider.validate_evaluation_inputs(
            spec,
            _preflight_resources(tmp_path, bindings),
            _schedule(),
        )
        is None
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("binary", "pinned file digest does not match"),
        ("source", "pinned file digest does not match"),
        ("executable", "binary is not executable"),
    ],
)
def test_llama_cpp_input_preflight_rejects_backend_drift(
    tmp_path: Path, mutation: str, message: str
) -> None:
    spec, bindings, _context = _runtime_inputs(tmp_path)
    if mutation == "binary":
        bindings.executable_path.write_bytes(b"changed executable")
        bindings.executable_path.chmod(0o700)
    elif mutation == "source":
        bindings.source_archive_path.write_bytes(b"changed source")
    else:
        bindings.executable_path.chmod(0o600)

    with pytest.raises(LlamaCppExecutionError, match=message):
        LlamaCppProvider().validate_evaluation_inputs(
            spec,
            _preflight_resources(tmp_path, bindings),
            _schedule(),
        )


def test_llama_cpp_input_preflight_rechecks_backend_after_both_files_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, bindings, _context = _runtime_inputs(tmp_path)
    real_open = llama_cpp_session._PinnedFile.open  # noqa: SLF001

    def open_and_mutate(path: Path, **kwargs: object):  # noqa: ANN202
        pinned = real_open(path, **kwargs)  # type: ignore[arg-type]
        if Path(path) == bindings.source_archive_path:
            bindings.executable_path.write_bytes(b"replaced after first hash")
            bindings.executable_path.chmod(0o700)
        return pinned

    monkeypatch.setattr(
        llama_cpp_session._PinnedFile,  # noqa: SLF001
        "open",
        staticmethod(open_and_mutate),
    )

    with pytest.raises(LlamaCppExecutionError, match="pinned file identity changed"):
        LlamaCppProvider().validate_evaluation_inputs(
            spec,
            _preflight_resources(tmp_path, bindings),
            _schedule(),
        )


def test_llama_cpp_input_preflight_rejects_wrong_task_or_device(
    tmp_path: Path,
) -> None:
    spec, bindings, _context = _runtime_inputs(tmp_path)
    provider = LlamaCppProvider()

    with pytest.raises(ValueError, match="does not support schedule task"):
        provider.validate_evaluation_inputs(
            spec,
            _preflight_resources(tmp_path, bindings),
            _schedule(task="text_seq2seq"),
        )

    with pytest.raises(ValueError, match="requires a CPU device"):
        provider.validate_evaluation_inputs(
            spec,
            _preflight_resources(tmp_path, bindings, device_kind="cuda"),
            _schedule(),
        )


def test_llama_cpp_config_identity_capabilities_and_private_bindings(
    tmp_path: Path,
) -> None:
    spec, bindings, _context = _runtime_inputs(tmp_path)
    provider = LlamaCppProvider()

    provider.validate_config(spec)
    identity = provider.identify_artifact(spec)

    assert isinstance(provider, RuntimeProvider)
    assert identity.artifact_name == spec.model_id
    assert identity.sha256 == spec.settings["artifact_sha256"]
    assert provider.capabilities().artifact_formats == ("gguf",)
    assert provider.capabilities().metrics == ("exact_match",)
    assert provider.capabilities().execution_modes == ("container", "local_process")
    assert str(bindings.gguf_path) not in repr(bindings)
    assert str(bindings.executable_path) not in repr(bindings)
    assert str(bindings.source_archive_path) not in repr(bindings)
    assert all("path" not in name for name in spec.settings)


def test_llama_cpp_provider_rejects_invalid_inspection_and_preparation_bindings(
    tmp_path: Path,
) -> None:
    provider = LlamaCppProvider()
    spec, bindings, _context = _runtime_inputs(tmp_path)

    with pytest.raises(ValueError, match="native runtime bindings"):
        provider.inspect_runtime_spec(  # type: ignore[arg-type]
            object(),
            seed=1,
            context_length=32,
            batch_size=1,
            cpu_threads=1,
            prompt_batch_size=16,
            prompt_microbatch_size=16,
            max_output_tokens=8,
            timeout_seconds=2,
        )

    with pytest.raises(ValueError, match="CPU device"):
        provider.prepare_execution(
            spec,
            _preflight_resources(tmp_path, bindings, device_kind="cuda"),
        )


def test_llama_cpp_open_rejects_inprocess_scorer_and_bound_artifact_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = LlamaCppProvider()
    spec, _bindings, context = _runtime_inputs(tmp_path)

    with pytest.raises(ValueError, match="in-process scorer"):
        provider.open(spec, replace(context, scorer=lambda *_args: None))

    monkeypatch.setattr(
        llama_cpp,
        "read_gguf_artifact_identity",
        lambda _path: replace(provider.identify_artifact(spec), byte_length=1),
    )
    with pytest.raises(ValueError, match="bound GGUF artifact identity"):
        provider.open(spec, context)


def test_llama_cpp_runtime_inspection_rechecks_artifact_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = LlamaCppProvider()
    spec, bindings, _context = _runtime_inputs(tmp_path)
    identity = provider.identify_artifact(spec)
    observations = iter((identity, replace(identity, byte_length=1)))
    monkeypatch.setattr(
        llama_cpp,
        "read_gguf_artifact_identity",
        lambda _path: next(observations),
    )
    monkeypatch.setattr(
        llama_cpp,
        "inspect_llama_cpp_backend",
        lambda _bindings: SimpleNamespace(
            binary_sha256=spec.settings["backend_binary_sha256"],
            source_sha256=spec.settings["backend_source_sha256"],
            version=spec.settings["backend_version"],
        ),
    )
    with pytest.raises(ValueError, match="changed during runtime inspection"):
        provider.inspect_runtime_spec(
            bindings,
            seed=7,
            context_length=256,
            batch_size=32,
            cpu_threads=4,
            prompt_batch_size=32,
            prompt_microbatch_size=16,
            max_output_tokens=16,
            timeout_seconds=1,
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("provider", "provider_name"),
        ("unknown", "unsupported llama_cpp setting"),
        ("missing", "missing llama_cpp setting"),
        ("digest", "lowercase sha256 digest"),
        ("boolean", "positive integer"),
        ("zero", "positive integer"),
        ("negative", "non-negative integer"),
        ("empty_text", "non-empty trimmed printable string"),
        ("model_id", "privacy-safe full GGUF digest name"),
        ("cpu_limit", "cpu_threads exceeds the supported limit"),
        ("prompt_batch_limit", "prompt_batch_size must not exceed"),
        ("microbatch_limit", "prompt_microbatch_size must not exceed"),
    ],
)
def test_llama_cpp_config_rejects_ambiguous_or_unbound_settings(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    spec, _bindings, _context = _runtime_inputs(tmp_path)
    settings = dict(spec.settings)
    provider_name = spec.provider_name
    model_id = spec.model_id
    if mutation == "provider":
        provider_name = "other_provider"
    elif mutation == "unknown":
        settings["unreviewed_setting"] = "enabled"
    elif mutation == "missing":
        del settings["artifact_sha256"]
    elif mutation == "digest":
        settings["artifact_sha256"] = "A" * 64
    elif mutation == "boolean":
        settings["batch_size"] = True
    elif mutation == "zero":
        settings["batch_size"] = 0
    elif mutation == "negative":
        settings["seed"] = -1
    elif mutation == "empty_text":
        settings["backend_version"] = ""
    elif mutation == "model_id":
        model_id = "private/model-name"
    elif mutation == "cpu_limit":
        settings["cpu_threads"] = 257
    elif mutation == "prompt_batch_limit":
        settings["prompt_batch_size"] = 257
    elif mutation == "microbatch_limit":
        settings["prompt_microbatch_size"] = 33
    invalid = ModelRuntimeSpec(
        provider_name=provider_name,
        model_id=model_id,
        settings=settings,
    )

    with pytest.raises(ValueError, match=message):
        LlamaCppProvider().validate_config(invalid)


@_REQUIRES_FD_EXECUTION
def test_llama_cpp_strict_open_authenticates_executable_and_version(
    tmp_path: Path,
) -> None:
    spec, bindings, context = _runtime_inputs(tmp_path)

    bad_digest = ModelRuntimeSpec(
        provider_name=spec.provider_name,
        model_id=spec.model_id,
        settings={**spec.settings, "backend_binary_sha256": "0" * 64},
    )
    with pytest.raises(LlamaCppExecutionError, match="digest"):
        LlamaCppProvider().open(bad_digest, context)

    bad_version = ModelRuntimeSpec(
        provider_name=spec.provider_name,
        model_id=spec.model_id,
        settings={
            **spec.settings,
            "backend_version": (
                "version: 4243 (test) built with TestCompiler for TestOS"
            ),
        },
    )
    with pytest.raises(LlamaCppExecutionError, match="version"):
        LlamaCppProvider().open(bad_version, context)

    bindings.gguf_path.write_bytes(_gguf_fixture() + b"changed")
    with pytest.raises((ValueError, LlamaCppExecutionError), match="identity|digest"):
        LlamaCppProvider().open(spec, context)


def test_llama_cpp_rejects_wrong_source_archive_digest(tmp_path: Path) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    bad_source = ModelRuntimeSpec(
        provider_name=spec.provider_name,
        model_id=spec.model_id,
        settings={**spec.settings, "backend_source_sha256": "0" * 64},
    )

    with pytest.raises(LlamaCppExecutionError, match="digest"):
        LlamaCppProvider().open(bad_source, context)


@_REQUIRES_FD_EXECUTION
def test_llama_cpp_scores_in_order_and_emits_bound_receipt(tmp_path: Path) -> None:
    spec, bindings, _context = _runtime_inputs(tmp_path)
    provider = LlamaCppProvider()
    context = provider.prepare_execution(
        spec,
        RuntimeArtifactResources(
            root=tmp_path,
            primary_artifact=bindings.gguf_path.name,
            support_resources={
                "backend_executable": bindings.executable_path.name,
                "backend_source": bindings.source_archive_path.name,
            },
            device_kind="cpu",
            container_image_digest=_IMAGE_DIGEST,
        ),
    )
    session = provider.open(spec, context)

    observation, receipt = score_ordered_pair(session, _batch)
    for record in observation.records:
        assert (
            record.output_sha256
            == hashlib.sha256(record.output_text.encode("utf-8")).hexdigest()
        )
    assert receipt.backend.name == "llama.cpp"
    assert receipt.backend.version == _BACKEND_VERSION
    assert receipt.backend.binary_sha256 == spec.settings["backend_binary_sha256"]
    assert receipt.backend.source_sha256 == spec.settings["backend_source_sha256"]
    assert receipt.artifact_identity == provider.identify_artifact(spec)
    assert receipt.outer_image_digest == _IMAGE_DIGEST
    assert receipt.device == _authenticated_test_cpu()
    assert receipt.device.compute_capability is None
    assert receipt.device.driver_version is None
    assert_receipt_binds_records(receipt, observation)

    session.close()
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.score(_batch(_record("c", "gamma")))


def test_llama_cpp_prepare_execution_rejects_missing_backend_resource(
    tmp_path: Path,
) -> None:
    spec, bindings, _context = _runtime_inputs(tmp_path)
    resources = RuntimeArtifactResources(
        root=tmp_path,
        primary_artifact=bindings.gguf_path.name,
        support_resources={"backend_executable": bindings.executable_path.name},
        device_kind="cpu",
        container_image_digest=_IMAGE_DIGEST,
    )

    with pytest.raises(ValueError, match="backend_source"):
        LlamaCppProvider().prepare_execution(spec, resources)


def test_llama_cpp_authenticates_gguf_without_starting_backend(
    tmp_path: Path,
) -> None:
    spec, bindings, _context = _runtime_inputs(tmp_path)
    provider = LlamaCppProvider()

    assert provider.authenticate_artifact(spec, bindings.gguf_path) == (
        provider.identify_artifact(spec)
    )

    bindings.gguf_path.write_bytes(bindings.gguf_path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="identity does not match"):
        provider.authenticate_artifact(spec, bindings.gguf_path)


def test_llama_cpp_prepare_execution_binds_root_confined_resources(
    tmp_path: Path,
) -> None:
    spec, bindings, _context = _runtime_inputs(tmp_path)

    context = LlamaCppProvider().prepare_execution(
        spec,
        RuntimeArtifactResources(
            root=tmp_path,
            primary_artifact=bindings.gguf_path.name,
            support_resources={
                "backend_executable": bindings.executable_path.name,
                "backend_source": bindings.source_archive_path.name,
            },
            device_kind="cpu",
            container_image_digest=_IMAGE_DIGEST,
        ),
    )

    assert isinstance(context.provider_state, LlamaCppRuntimeBindings)
    assert context.allow_network is False
    assert str(tmp_path) not in repr(context)


@_REQUIRES_FD_EXECUTION
def test_llama_cpp_uses_fixed_argv_and_sanitized_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    popen_calls: list[dict[str, object]] = []
    real_popen = llama_cpp_session.subprocess.Popen

    def recording_popen(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        popen_calls.append(dict(kwargs))
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(llama_cpp_session.subprocess, "Popen", recording_popen)
    monkeypatch.setenv("LLAMA_ARG_MODEL", "untrusted-model")
    monkeypatch.setenv("HF_TOKEN", "private-token")
    monkeypatch.setenv("INVARLOCK_TEST_SECRET", "private-value")
    session = LlamaCppProvider().open(spec, context)

    argv_output = session.score(_batch(_record("argv", "__argv__"))).records[0]
    argv = json.loads(argv_output.output_text)
    assert argv == [
        "--model",
        argv[1],
        "--file",
        "/dev/stdin",
        "--seed",
        "7",
        "--ctx-size",
        "256",
        "--batch-size",
        "32",
        "--ubatch-size",
        "16",
        "--n-predict",
        "16",
        "--threads",
        "4",
        "--threads-batch",
        "4",
        "--temp",
        "0",
        "--device",
        "none",
        "--fit",
        "off",
        "--no-conversation",
        "--no-display-prompt",
        "--no-warmup",
        "--no-context-shift",
        "--no-perf",
        "--no-escape",
        "--verbosity",
        "0",
        "--offline",
    ]
    assert argv[1].startswith(("/dev/fd/", "/proc/self/fd/"))

    environment_output = session.score(_batch(_record("env", "__env__"))).records[0]
    environment = json.loads(environment_output.output_text)
    assert environment["LANG"] == "C"
    assert environment["LC_ALL"] == "C"
    assert environment["NO_COLOR"] == "1"
    assert environment["HOME"] == environment["TMPDIR"]
    assert environment["HOME"] == environment["XDG_CACHE_HOME"]
    assert "LLAMA_ARG_MODEL" not in environment
    assert "HF_TOKEN" not in environment
    assert "INVARLOCK_TEST_SECRET" not in environment
    assert popen_calls
    assert all(call["shell"] is False for call in popen_calls)
    assert all(call["start_new_session"] is True for call in popen_calls)
    assert all(
        set(call["env"])
        == {
            "HOME",
            "LANG",
            "LC_ALL",
            "NO_COLOR",
            "TMPDIR",
            "XDG_CACHE_HOME",
        }
        for call in popen_calls
    )
    session.close()


@_REQUIRES_FD_EXECUTION
@pytest.mark.parametrize(
    ("prompt", "message"),
    [
        ("__sleep__", "timed out"),
        ("__flood__", "stdout limit"),
        ("__stderr__", "stderr"),
        ("__fail__", "status 7"),
        ("__invalid_utf8__", "UTF-8"),
        ("__bad_framing__", "final framing"),
    ],
)
def test_llama_cpp_fails_closed_on_subprocess_errors(
    tmp_path: Path, prompt: str, message: str
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    session = LlamaCppProvider().open(spec, context)

    with pytest.raises(LlamaCppExecutionError, match=message):
        session.score(_batch(_record("record", prompt)))

    with pytest.raises(RuntimeError, match="unavailable before scoring"):
        session.runtime_receipt()
    session.close()


@_REQUIRES_FD_EXECUTION
def test_llama_cpp_timeout_kills_the_child_process_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    killed_pids: list[int] = []
    real_kill = llama_cpp_session._kill_process_group

    def recording_kill(process):  # noqa: ANN001, ANN202
        killed_pids.append(process.pid)
        return real_kill(process)

    monkeypatch.setattr(llama_cpp_session, "_kill_process_group", recording_kill)
    session = LlamaCppProvider().open(spec, context)

    with pytest.raises(LlamaCppExecutionError, match="timed out"):
        session.score(_batch(_record("record", "__sleep__")))

    assert killed_pids
    session.close()


@_REQUIRES_FD_EXECUTION
def test_llama_cpp_rechecks_input_and_artifact_before_and_after_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, bindings, context = _runtime_inputs(tmp_path)
    session = LlamaCppProvider().open(spec, context)
    invalid_record = EvaluationRecord(
        record_id="bad",
        input_text="actual",
        input_parts=text_parts("actual"),
        input_sha256=evaluation_input_parts_sha256(text_parts("actual")),
    )
    object.__setattr__(
        invalid_record, "input_sha256", hashlib.sha256(b"different").hexdigest()
    )
    with pytest.raises(ValueError, match="input_sha256"):
        session.score(_batch(invalid_record))
    with pytest.raises(ValueError, match="supports only text_causal"):
        session.score(
            replace(
                _batch(_record("wrong-task", "value")),
                task="vision_text_generation",
            )
        )

    original_execute = session._execute_record

    def mutate_after_execution(record: EvaluationRecord) -> bytes:
        output = original_execute(record)
        bindings.gguf_path.write_bytes(_gguf_fixture() + b"mutation")
        return output

    monkeypatch.setattr(session, "_execute_record", mutate_after_execution)
    with pytest.raises((ValueError, LlamaCppExecutionError), match="identity|digest"):
        session.score(_batch(_record("record", "value")))
    with pytest.raises(RuntimeError, match="unavailable before scoring"):
        session.runtime_receipt()
    session.close()


@_REQUIRES_FD_EXECUTION
def test_llama_cpp_rechecks_source_archive_before_score(tmp_path: Path) -> None:
    spec, bindings, context = _runtime_inputs(tmp_path)
    session = LlamaCppProvider().open(spec, context)
    bindings.source_archive_path.write_bytes(b"changed-source-archive")

    with pytest.raises(LlamaCppExecutionError, match="identity|digest"):
        session.score(_batch(_record("record", "value")))

    with pytest.raises(RuntimeError, match="unavailable before scoring"):
        session.runtime_receipt()
    session.close()


@_REQUIRES_FD_EXECUTION
def test_llama_cpp_non_strict_unpinned_execution_is_explicitly_degraded(
    tmp_path: Path,
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    context = replace(
        context,
        strict=False,
        container_image_digest=None,
        artifact_identity_sha256=None,
    )
    session = LlamaCppProvider().open(spec, context)

    session.score(_batch(_record("record", "value")))
    receipt = session.runtime_receipt()

    assert receipt.outer_image_digest is None
    assert receipt.capabilities.provider_name == "llama_cpp"
    session.close()


@_REQUIRES_FD_EXECUTION
def test_llama_cpp_executes_pinned_descriptor_and_fails_closed_on_path_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, bindings, context = _runtime_inputs(tmp_path)
    session = LlamaCppProvider().open(spec, context)
    replacement_marker = tmp_path / "replacement-ran"
    replacement_path = tmp_path / "replacement-cli"
    replacement_path.write_text(
        "#!/usr/bin/env python3\n"
        "from pathlib import Path\n"
        f"Path({str(replacement_marker)!r}).write_text('ran', encoding='utf-8')\n"
        "print('REPLACEMENT')\n",
        encoding="utf-8",
    )
    replacement_path.chmod(0o700)
    real_popen = llama_cpp_session.subprocess.Popen

    def replacing_popen(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        monkeypatch.setattr(llama_cpp_session.subprocess, "Popen", real_popen)
        replacement_path.replace(bindings.executable_path)
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(llama_cpp_session.subprocess, "Popen", replacing_popen)

    with pytest.raises(LlamaCppExecutionError, match="identity changed"):
        session.score(_batch(_record("record", "value")))

    assert not replacement_marker.exists()
    with pytest.raises(RuntimeError, match="unavailable before scoring"):
        session.runtime_receipt()
    session.close()


@pytest.mark.skipif(
    sys.platform.startswith("linux"),
    reason="Linux provides descriptor-backed executable launch",
)
def test_llama_cpp_fails_closed_without_descriptor_execution_support(
    tmp_path: Path,
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)

    with pytest.raises(LlamaCppExecutionError, match="descriptor-backed"):
        LlamaCppProvider().open(spec, context)
