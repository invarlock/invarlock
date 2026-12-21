"""Exercise static inspection, runner probes and session failures without a backend."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from invarlock.core.runtime_provider import (
    EvaluationBatch,
    RuntimeExecutionSettings,
)
from invarlock.runtime_providers import _tensorrt_llm_execution as execution
from invarlock.runtime_providers import _tensorrt_llm_inspection as inspection
from invarlock.runtime_providers import tensorrt_llm_session as session
from tests._support_prompt import prompt_record as _runtime_record


def test_static_inspection_detects_short_and_growing_pinned_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pinned = SimpleNamespace(
        descriptor=7,
        initial_stat=SimpleNamespace(st_size=3),
        recheck=lambda: None,
    )
    monkeypatch.setattr(inspection.os, "lseek", lambda *_args: 0)

    reads = iter((b"",))
    monkeypatch.setattr(inspection.os, "read", lambda *_args: next(reads))
    with pytest.raises(execution.TensorRTLLMExecutionError, match="changed while"):
        inspection._read_pinned_bytes(pinned, label="contract")  # type: ignore[arg-type]  # noqa: SLF001

    reads = iter((b"abc", b"x"))
    monkeypatch.setattr(inspection.os, "read", lambda *_args: next(reads))
    with pytest.raises(execution.TensorRTLLMExecutionError, match="grew while"):
        inspection._read_pinned_bytes(pinned, label="contract")  # type: ignore[arg-type]  # noqa: SLF001


def test_static_inspection_cleanup_is_complete_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[str] = []

    class Resource:
        def __init__(self, name: str, *, fail: bool = False) -> None:
            self.name = name
            self.fail = fail
            self.sha256 = "expected"

        def close(self) -> None:
            closed.append(self.name)
            if self.fail:
                raise OSError("close failed")

    resources = inspection._ValidatedTensorRTLLMStaticInputs(  # noqa: SLF001
        tokenizer=Resource("tokenizer", fail=True),  # type: ignore[arg-type]
        engine_config=Resource("engine"),  # type: ignore[arg-type]
        engine_max_batch_size=1,
        engine_max_input_len=8,
        engine_max_seq_len=16,
    )
    with pytest.raises(execution.TensorRTLLMExecutionError, match="cleanup"):
        resources.close()
    assert closed == ["engine", "tokenizer"]

    tokenizer = Resource("opened-tokenizer")
    engine = Resource("opened-engine")
    opened = iter((tokenizer, engine))
    monkeypatch.setattr(
        inspection._PinnedFile,
        "open",
        lambda *_args, **_kwargs: next(opened),
    )
    monkeypatch.setattr(
        inspection,
        "_read_pinned_bytes",
        lambda *_args, label: b"tokenizer" if label == "tokenizer contract" else b"{}",
    )
    monkeypatch.setattr(
        inspection,
        "authenticate_tensorrt_llm_tokenizer_contract",
        lambda _payload: "changed",
    )

    with pytest.raises(execution.TensorRTLLMExecutionError, match="changed while"):
        inspection._open_validated_tensorrt_llm_static_inputs(  # noqa: SLF001
            engine_bundle_path=Path("/engine"),
            tokenizer_contract_path=Path("/tokenizer"),
        )
    assert closed[-2:] == ["opened-engine", "opened-tokenizer"]


def test_runner_info_probe_rejects_exit_and_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resources = (SimpleNamespace(),) * 4
    monkeypatch.setattr(
        session,
        "_run_bounded_process",
        lambda **_kwargs: (7, b"{}", b""),
    )
    with pytest.raises(execution.TensorRTLLMExecutionError, match="status 7"):
        session._probe_runner_info_object(*resources)  # type: ignore[arg-type]  # noqa: SLF001

    monkeypatch.setattr(
        session,
        "_run_bounded_process",
        lambda **_kwargs: (0, b"{}", b"warning"),
    )
    with pytest.raises(execution.TensorRTLLMExecutionError, match="emitted stderr"):
        session._probe_runner_info_object(*resources)  # type: ignore[arg-type]  # noqa: SLF001


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda info: info.update({"extra": "value"}), "unexpected fields"),
        (
            lambda info: info.update({"backend_build_sha256": "not-a-digest"}),
            "build identity",
        ),
        (lambda info: info.update({"cuda_device_name": " GPU"}), "device name"),
        (
            lambda info: info.update({"cuda_runtime_version": "unknown"}),
            "runtime version",
        ),
    ],
)
def test_runner_probe_rejects_ambiguous_device_identity(
    monkeypatch: pytest.MonkeyPatch,
    mutation,  # noqa: ANN001
    message: str,
) -> None:
    info: dict[str, object] = {
        "backend_build_sha256": "b" * 64,
        "backend_name": "TensorRT-LLM",
        "backend_version": "1.2.1",
        "cuda_compute_capability": "9.0",
        "cuda_device_name": "NVIDIA H200",
        "cuda_driver_version": "570.00",
        "cuda_runtime_version": "12.8",
        "device_kind": "cuda",
        "format_version": "invarlock/tensorrt-llm-runner-info-v1",
        "protocol_version": "invarlock/tensorrt-llm-runner-v1",
    }
    mutation(info)
    monkeypatch.setattr(session, "_probe_runner_info_object", lambda *_args: info)

    with pytest.raises(execution.TensorRTLLMExecutionError, match=message):
        session._probe_runner(  # type: ignore[arg-type]  # noqa: SLF001
            SimpleNamespace(),
            SimpleNamespace(),
            SimpleNamespace(),
            SimpleNamespace(),
            expected_version="1.2.1",
            expected_build_sha256=str(info["backend_build_sha256"]),
            expected_compute_capability="9.0",
        )


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            {"format_version": "wrong", "outputs": []},
            "format is unsupported",
        ),
        (
            {
                "format_version": "invarlock/tensorrt-llm-runner-batch-response-v1",
                "outputs": "wrong",
            },
            "outputs must be a list",
        ),
        (
            {
                "format_version": "invarlock/tensorrt-llm-runner-batch-response-v1",
                "outputs": [{"record_id": 1, "output_text": "answer"}],
            },
            "record_id must be text",
        ),
    ],
)
def test_batch_response_rejects_invalid_protocol_fields(
    payload: dict[str, object], message: str
) -> None:
    with pytest.raises(execution.TensorRTLLMExecutionError, match=message):
        session._validated_batch_response(  # noqa: SLF001
            json.dumps(payload).encode(),
            expected_record_ids=("record",) if payload.get("outputs") else (),
        )


def test_tensorrt_inspection_rejects_non_bindings() -> None:
    with pytest.raises(ValueError, match="native runtime bindings"):
        session.inspect_tensorrt_llm_inputs(object())  # type: ignore[arg-type]


def test_snapshot_copy_rejects_truncated_and_growing_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(session, "_fcntl", None)
    source = tmp_path / "source"
    source.write_bytes(b"abc")
    descriptor = os.open(source, os.O_RDONLY)
    try:
        with pytest.raises(execution.TensorRTLLMExecutionError, match="changed"):
            session._copy_from_descriptor(  # noqa: SLF001
                descriptor,
                tmp_path / "truncated",
                4,
            )
        with pytest.raises(execution.TensorRTLLMExecutionError, match="changed"):
            session._copy_from_descriptor(  # noqa: SLF001
                descriptor,
                tmp_path / "growing",
                2,
            )
    finally:
        os.close(descriptor)


@pytest.mark.parametrize("entries", [(), ("unexpected",)])
def test_snapshot_bundle_rejects_invalid_layouts(
    tmp_path: Path, entries: tuple[str, ...]
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    for name in entries:
        source.joinpath(name).write_bytes(b"value")
    with pytest.raises(execution.TensorRTLLMExecutionError, match="count|single-rank"):
        session._snapshot_bundle(source, tmp_path / "snapshot")  # noqa: SLF001


@pytest.mark.skipif(
    not hasattr(os, "mkfifo") or not hasattr(os, "O_NONBLOCK"),
    reason="nonblocking named pipes unavailable",
)
def test_snapshot_bundle_rejects_named_pipe_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    source.joinpath("config.json").write_bytes(b"{}")
    pipe = source / "rank0.engine"
    os.mkfifo(pipe)
    real_open = os.open

    def checked_open(path, flags, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        if path == pipe:
            assert flags & os.O_NONBLOCK
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(session.os, "open", checked_open)
    with pytest.raises(execution.TensorRTLLMExecutionError, match="non-regular"):
        session._snapshot_bundle(source, tmp_path / "snapshot")  # noqa: SLF001


def test_tensorrt_network_namespace_requires_loopback_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def route_text(path: Path, **_kwargs: object) -> str:
        if path.name == "route":
            return "Iface Destination\nlo 00000000\n"
        return "prefix values lo\n"

    monkeypatch.setattr(Path, "read_text", route_text)
    session._require_isolated_network_namespace()  # noqa: SLF001

    def routable(path: Path, **_kwargs: object) -> str:
        if path.name == "route":
            return "Iface Destination\neth0 00000000\n"
        return ""

    monkeypatch.setattr(Path, "read_text", routable)
    with pytest.raises(execution.TensorRTLLMExecutionError, match="network-disabled"):
        session._require_isolated_network_namespace()  # noqa: SLF001


def _bare_tensorrt_session() -> session.TensorRTLLMSession:
    candidate = object.__new__(session.TensorRTLLMSession)
    candidate._closed = False  # noqa: SLF001
    candidate._runner = SimpleNamespace()  # noqa: SLF001
    candidate._vendor_python = SimpleNamespace()  # noqa: SLF001
    candidate._execution_boundary = SimpleNamespace()  # noqa: SLF001
    candidate._run_directory = SimpleNamespace()  # noqa: SLF001
    candidate._engine_snapshot = Path("/engine")  # noqa: SLF001
    candidate._tokenizer_snapshot = Path("/tokenizer")  # noqa: SLF001
    candidate._config = SimpleNamespace(  # noqa: SLF001
        execution_settings=RuntimeExecutionSettings(
            seed=1,
            context_length=32,
            batch_size=1,
            max_output_tokens=8,
            timeout_seconds=2,
        )
    )
    return candidate


def test_batch_request_and_score_reject_unbounded_or_malformed_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = _bare_tensorrt_session()
    record = _runtime_record()
    monkeypatch.setattr(session, "_MAX_INPUT_BYTES", 0)
    with pytest.raises(ValueError, match="batch input exceeds"):
        candidate._batch_request((record,))  # noqa: SLF001

    monkeypatch.setattr(session, "_MAX_INPUT_BYTES", 1024 * 1024)
    candidate._score_lock = threading.Lock()  # noqa: SLF001
    candidate._latest_observation_sha256 = None  # noqa: SLF001
    with pytest.raises(TypeError, match="EvaluationBatch"):
        candidate.score(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="text_causal"):
        candidate.score(
            EvaluationBatch(
                schedule_sha256="a" * 64,
                records=(record,),
                task="vision_text_generation",
            )
        )
    monkeypatch.setattr(session, "_MAX_BATCH_RECORDS", 0)
    with pytest.raises(ValueError, match="record limit"):
        candidate.score(EvaluationBatch("a" * 64, (record,)))
    monkeypatch.setattr(session, "_MAX_BATCH_RECORDS", 1024)
    with pytest.raises(ValueError, match="one prompt text input part"):
        candidate.score(EvaluationBatch("a" * 64, (_runtime_record(role="context"),)))


def test_runtime_receipt_requires_observed_device() -> None:
    candidate = _bare_tensorrt_session()
    candidate._score_lock = threading.Lock()  # noqa: SLF001
    candidate._latest_observation_sha256 = "a" * 64  # noqa: SLF001
    candidate._device = None  # noqa: SLF001
    with pytest.raises(RuntimeError, match="device facts are unavailable"):
        candidate.runtime_receipt()


def test_snapshot_bundle_reports_listing_open_and_file_type_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    destination = tmp_path / "destination"
    monkeypatch.setattr(
        Path,
        "iterdir",
        lambda _self: (_ for _ in ()).throw(OSError("unavailable")),
    )
    with pytest.raises(execution.TensorRTLLMExecutionError, match="cannot be listed"):
        session._snapshot_bundle(source, destination)  # noqa: SLF001

    monkeypatch.undo()
    source.joinpath("config.json").write_bytes(b"{}")
    source.joinpath("rank0.engine").mkdir()
    with pytest.raises(execution.TensorRTLLMExecutionError, match="non-regular"):
        session._snapshot_bundle(source, tmp_path / "second")  # noqa: SLF001


def test_inspection_rejects_engine_identity_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    static = SimpleNamespace(
        tokenizer_sha256="a" * 64,
        engine_max_batch_size=1,
        engine_max_input_len=8,
        engine_max_seq_len=9,
        recheck=lambda: None,
        close=lambda: None,
    )
    first = SimpleNamespace(name="first")
    second = SimpleNamespace(name="second")
    identities = iter((first, second))
    monkeypatch.setattr(
        session, "_open_validated_tensorrt_llm_static_inputs", lambda **_kwargs: static
    )
    monkeypatch.setattr(
        session,
        "_authenticated_official_runner_info",
        lambda _runner: (
            {
                "backend_build_sha256": "b" * 64,
                "backend_name": "TensorRT-LLM",
                "backend_version": "1.2.1",
                "cuda_compute_capability": "9.0",
                "cuda_device_name": "GPU",
                "cuda_driver_version": "1",
                "cuda_runtime_version": "12.8",
                "device_kind": "cuda",
                "format_version": "invarlock/tensorrt-llm-runner-info-v1",
                "protocol_version": "invarlock/tensorrt-llm-runner-v1",
            },
            "c" * 64,
        ),
    )
    monkeypatch.setattr(
        session,
        "read_tensorrt_llm_artifact_identity",
        lambda *_args, **_kwargs: next(identities),
    )
    bindings = session.TensorRTLLMRuntimeBindings(
        Path("/engine"), Path("/tokenizer"), Path("/runner")
    )
    with pytest.raises(
        execution.TensorRTLLMExecutionError, match="changed during runtime inspection"
    ):
        session.inspect_tensorrt_llm_inputs(bindings)
