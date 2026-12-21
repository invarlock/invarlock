"""Exercise runner launch, environment isolation and process group cleanup."""

from __future__ import annotations

import json
import os
import signal
import threading
import time
from pathlib import Path

import pytest

from invarlock.runtime_providers import (
    _tensorrt_llm_execution as tensorrt_llm_execution,
)
from invarlock.runtime_providers.tensorrt_llm import TensorRTLLMProvider
from invarlock.runtime_providers.tensorrt_llm_session import (
    TensorRTLLMExecutionError,
)
from tests.runtime._support import (
    _REQUIRES_POSIX_PINNING,
    _batch,
    _configure_tensorrt_boundary,
    _linux_process_state_is_running,
    _parse_linux_process_stat,
    _process_diagnostic,
    _process_is_running,
    _record,
    _runtime_inputs,
)


@pytest.fixture(autouse=True)
def _authenticated_container_boundary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _configure_tensorrt_boundary(monkeypatch, tmp_path)


def test_tensorrt_llm_closed_environment_pins_vendor_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LD_LIBRARY_PATH", "/tmp/ambient-libraries")
    monkeypatch.setenv("OPAL_PREFIX", "/tmp/ambient-opal")
    monkeypatch.setenv("PATH", "/tmp/ambient-bin")
    monkeypatch.setenv("INVARLOCK_TEST_SECRET", "must-not-cross-boundary")
    monkeypatch.setattr(tensorrt_llm_execution.os, "getuid", lambda: 12001)
    run_directory = tensorrt_llm_execution._RunDirectory(  # noqa: SLF001
        path=tmp_path,
        descriptor=-1,
        initial_stat=tmp_path.stat(),
    )
    monkeypatch.setattr(run_directory, "recheck", lambda: None)

    environment = run_directory.environment()

    rendered = str(tmp_path)
    assert environment == {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "DO_NOT_TRACK": "1",
        "FORCE_DETERMINISTIC": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_OFFLINE": "1",
        "HOME": rendered,
        "INVARLOCK_CONTAINER_EXECUTION": "1",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "LD_LIBRARY_PATH": "/usr/local/tensorrt/lib",
        "LOGNAME": "12001",
        "NO_COLOR": "1",
        "NO_PROXY": "*",
        "OPAL_PREFIX": "/opt/hpcx/ompi",
        "PATH": "/opt/hpcx/ompi/bin:/usr/bin:/bin",
        "TELEMETRY_DISABLED": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "TORCHINDUCTOR_CACHE_DIR": f"{rendered}/torchinductor",
        "TRANSFORMERS_OFFLINE": "1",
        "TRITON_CACHE_DIR": f"{rendered}/triton",
        "TRTLLM_NO_USAGE_STATS": "1",
        "TMPDIR": rendered,
        "USER": "12001",
        "XDG_CACHE_HOME": rendered,
    }
    fixed_paths = [environment["OPAL_PREFIX"]]
    fixed_paths.extend(
        entry
        for variable in ("LD_LIBRARY_PATH", "PATH")
        for entry in environment[variable].split(":")
    )
    assert all(
        Path(entry).is_absolute() and entry not in {rendered, "/tmp", "/var/tmp"}
        for entry in fixed_paths
    )


@_REQUIRES_POSIX_PINNING
def test_tensorrt_llm_invokes_one_runner_process_for_multi_record_score(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    session = TensorRTLLMProvider().open(spec, context)
    calls: list[tuple[str, ...]] = []
    real_popen = tensorrt_llm_execution.subprocess.Popen

    def recording_popen(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        calls.append(tuple(args[0][2:]))
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(tensorrt_llm_execution.subprocess, "Popen", recording_popen)

    observation = session.score(
        _batch(
            _record("a", "alpha"),
            _record("b", "beta"),
            _record("c", "gamma"),
        )
    )

    assert tuple(record.output_text for record in observation.records) == (
        "OUT:alpha",
        "OUT:beta",
        "OUT:gamma",
    )
    assert calls == [("--invarlock-score-batch-v1",)]
    session.close()


@_REQUIRES_POSIX_PINNING
def test_tensorrt_llm_uses_closed_request_and_sanitized_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    real_popen = tensorrt_llm_execution.subprocess.Popen

    def recording_popen(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        calls.append((args, dict(kwargs)))
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(tensorrt_llm_execution.subprocess, "Popen", recording_popen)
    monkeypatch.setenv("HF_TOKEN", "private-token")
    monkeypatch.setenv("HTTP_PROXY", "http://private-proxy")
    monkeypatch.setenv("INVARLOCK_TEST_SECRET", "private-value")
    session = TensorRTLLMProvider().open(spec, context)

    request_record = session.score(_batch(_record("request", "__request__"))).records[0]
    request = json.loads(request_record.output_text)
    assert request["format_version"] == "invarlock/tensorrt-llm-runner-batch-request-v1"
    assert request["protocol_version"] == "invarlock/tensorrt-llm-runner-v1"
    assert request["records"] == [{"input_text": "__request__", "record_id": "request"}]
    assert request["settings"] == {
        "allow_network": False,
        "batch_size": 4,
        "context_length": 256,
        "max_output_tokens": 16,
        "seed": 7,
        "timeout_seconds": 1,
    }
    assert request["engine_bundle"].endswith("/engine")
    assert request["tokenizer_contract"].endswith("/tokenizer.json")

    env_record = session.score(_batch(_record("env", "__env__"))).records[0]
    environment = json.loads(env_record.output_text)
    assert environment["DO_NOT_TRACK"] == "1"
    assert environment["FORCE_DETERMINISTIC"] == "1"
    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["TRANSFORMERS_OFFLINE"] == "1"
    assert environment["NO_PROXY"] == "*"
    assert environment["INVARLOCK_CONTAINER_EXECUTION"] == "1"
    assert environment["TELEMETRY_DISABLED"] == "1"
    assert environment["TRTLLM_NO_USAGE_STATS"] == "1"
    assert environment["HOME"] == environment["TMPDIR"]
    assert environment["HOME"] == environment["XDG_CACHE_HOME"]
    assert environment["LOGNAME"] == str(os.getuid())
    assert environment["USER"] == str(os.getuid())
    assert "HF_TOKEN" not in environment
    assert "HTTP_PROXY" not in environment
    assert "INVARLOCK_TEST_SECRET" not in environment
    assert calls
    vendor_python_path = str(session._vendor_python.path)  # noqa: SLF001
    runner_path = str(session._runner.path)  # noqa: SLF001
    run_path = session._run_directory.path  # noqa: SLF001
    assert [tuple(positional[0][2:]) for positional, _keywords in calls] == [
        ("--invarlock-runtime-info-v1",),
        ("--invarlock-score-batch-v1",),
        ("--invarlock-score-batch-v1",),
    ]
    for positional, keywords in calls:
        argv = positional[0]
        assert keywords["executable"] == argv[0] == vendor_python_path
        assert argv[1] == runner_path
        assert "/proc/self/fd/" not in " ".join(argv)
        assert keywords["cwd"] == run_path
        process_environment = keywords["env"]
        assert process_environment["HOME"] == str(run_path)
        assert process_environment["TMPDIR"] == str(run_path)
        assert process_environment["XDG_CACHE_HOME"] == str(run_path)
        assert process_environment["TORCHINDUCTOR_CACHE_DIR"] == str(
            run_path / "torchinductor"
        )
        assert process_environment["TRITON_CACHE_DIR"] == str(run_path / "triton")
        assert process_environment["LOGNAME"] == str(os.getuid())
        assert process_environment["USER"] == str(os.getuid())
        assert keywords["shell"] is False
        assert keywords["close_fds"] is True
        assert keywords["pass_fds"] == ()
        assert keywords["start_new_session"] is True
    session.close()
    assert not run_path.exists()


@pytest.mark.parametrize(
    ("prompt", "message"),
    [
        ("__sleep__", "timed out"),
        ("__flood__", "limit exceeded"),
        ("__stderr__", "emitted stderr"),
        ("__fail__", "status 7"),
        ("__bad_json__", "strict JSON"),
        ("__duplicate__", "duplicate key"),
        ("__extra__", "unexpected fields"),
    ],
)
@_REQUIRES_POSIX_PINNING
def test_tensorrt_llm_fails_closed_on_runner_errors(
    tmp_path: Path, prompt: str, message: str
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    session = TensorRTLLMProvider().open(spec, context)
    run_root = session._run_directory.path  # noqa: SLF001
    try:
        with pytest.raises(TensorRTLLMExecutionError, match=message):
            session.score(_batch(_record("bad", prompt)))
    finally:
        session.close()
    assert not run_root.exists()


@_REQUIRES_POSIX_PINNING
def test_tensorrt_llm_timeout_kills_the_child_process_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    killed: list[int] = []
    real_kill = tensorrt_llm_execution._kill_process_group

    def recording_kill(process):  # noqa: ANN001, ANN202
        killed.append(process.pid)
        real_kill(process)

    monkeypatch.setattr(tensorrt_llm_execution, "_kill_process_group", recording_kill)
    session = TensorRTLLMProvider().open(spec, context)
    run_root = session._run_directory.path  # noqa: SLF001
    try:
        with pytest.raises(TensorRTLLMExecutionError, match="timed out"):
            session.score(_batch(_record("sleep", "__sleep__")))
        assert killed
    finally:
        session.close()
    assert not run_root.exists()


def test_tensorrt_llm_kills_process_group_after_leader_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, signal.Signals]] = []

    class ExitedLeader:
        pid = 24680

        @staticmethod
        def wait(*, timeout: float) -> int:
            assert timeout == 2
            return 0

        @staticmethod
        def kill() -> None:
            raise AssertionError(
                "the already-exited leader must not need a direct kill"
            )

    monkeypatch.setattr(
        tensorrt_llm_execution.os,
        "killpg",
        lambda process_group, sent_signal: calls.append((process_group, sent_signal)),
    )

    tensorrt_llm_execution._kill_process_group(ExitedLeader())  # type: ignore[arg-type]

    assert calls == [(ExitedLeader.pid, signal.SIGKILL)]


@pytest.mark.parametrize(
    ("state", "expected_running"),
    [("R", True), ("S", True), ("D", True), ("Z", False), ("X", False), ("x", False)],
)
def test_linux_process_state_classification(state: str, expected_running: bool) -> None:
    assert _linux_process_state_is_running(state) is expected_running


def test_linux_process_stat_parser_handles_complex_command_names() -> None:
    fields = ["S", "1", "77", *(["0"] * 16), "999"]
    process_stat = f"123 (worker ) with spaces) {' '.join(fields)}"

    assert _parse_linux_process_stat(process_stat) == ("S", 77, 999)


@pytest.mark.parametrize(
    "process_stat",
    [
        "123 worker S 1 2",
        "123 (worker) S 1 2",
        "123 (worker) S 1 invalid " + "0 " * 17,
    ],
)
def test_linux_process_stat_parser_rejects_malformed_records(
    process_stat: str,
) -> None:
    with pytest.raises(ValueError, match="Linux process stat"):
        _parse_linux_process_stat(process_stat)


def _assert_descendant_stopped(pid_path: Path) -> None:
    grandchild_pid = int(pid_path.read_text(encoding="ascii"))
    try:
        deadline = time.monotonic() + 10
        while _process_is_running(grandchild_pid) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not _process_is_running(grandchild_pid), _process_diagnostic(
            grandchild_pid
        )
    finally:
        if _process_is_running(grandchild_pid):
            os.kill(grandchild_pid, signal.SIGKILL)


@_REQUIRES_POSIX_PINNING
def test_tensorrt_llm_timeout_kills_descendant_after_leader_exits(
    tmp_path: Path,
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    session = TensorRTLLMProvider().open(spec, context)
    pid_path = session._run_directory.path / "grandchild.pid"  # noqa: SLF001

    try:
        with pytest.raises(TensorRTLLMExecutionError, match="timed out"):
            session.score(_batch(_record("orphan", "__orphan_pipe__")))
        _assert_descendant_stopped(pid_path)
    finally:
        session.close()


@_REQUIRES_POSIX_PINNING
@pytest.mark.parametrize("_attempt", range(5))
def test_tensorrt_llm_success_kills_descendant_that_closed_inherited_fds(
    tmp_path: Path,
    _attempt: int,
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    session = TensorRTLLMProvider().open(spec, context)
    pid_path = session._run_directory.path / "detached.pid"  # noqa: SLF001

    try:
        observation = session.score(_batch(_record("detached", "__detached_success__")))
        assert observation.records[0].output_text == "OUT:__detached_success__"
        _assert_descendant_stopped(pid_path)
    finally:
        session.close()


@_REQUIRES_POSIX_PINNING
def test_tensorrt_llm_close_waits_for_active_score_and_then_removes_tree(
    tmp_path: Path,
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    session = TensorRTLLMProvider().open(spec, context)
    run_root = session._run_directory.path  # noqa: SLF001
    started_path = run_root / "score.started"
    release_path = run_root / "score.release"
    score_results: list[str] = []
    thread_errors: list[BaseException] = []
    close_started = threading.Event()
    close_lock_attempted = threading.Event()
    close_finished = threading.Event()

    class ObservedLock:
        def __init__(self) -> None:
            self._lock = threading.Lock()

        def __enter__(self) -> ObservedLock:
            if threading.current_thread().name == "tensorrt-close":
                close_lock_attempted.set()
            self._lock.acquire()
            return self

        def __exit__(
            self,
            _exc_type: object,
            _exc: object,
            _traceback: object,
        ) -> None:
            self._lock.release()

    session._score_lock = ObservedLock()  # type: ignore[assignment]  # noqa: SLF001

    def score() -> None:
        try:
            observation = session.score(_batch(_record("wait", "__wait_for_release__")))
            score_results.append(observation.records[0].output_text or "")
        except BaseException as exc:
            thread_errors.append(exc)

    def close() -> None:
        close_started.set()
        try:
            session.close()
        except BaseException as exc:
            thread_errors.append(exc)
        finally:
            close_finished.set()

    score_thread = threading.Thread(target=score, name="tensorrt-score")
    score_thread.start()
    close_thread = threading.Thread(target=close, name="tensorrt-close")
    close_thread_started = False
    try:
        deadline = time.monotonic() + 1
        while not started_path.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert started_path.exists()

        close_thread.start()
        close_thread_started = True
        assert close_started.wait(timeout=1)
        assert close_lock_attempted.wait(timeout=1)
        assert not close_finished.wait(timeout=0.1)
        assert run_root.exists()
    finally:
        if run_root.exists():
            release_path.write_text("release", encoding="ascii")
        score_thread.join(timeout=2)
        if close_thread_started:
            close_thread.join(timeout=2)
        elif run_root.exists():
            session.close()

    assert not score_thread.is_alive()
    assert not close_thread.is_alive()
    assert thread_errors == []
    assert score_results == ["released"]
    assert not run_root.exists()
