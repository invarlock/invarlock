from __future__ import annotations

import functools
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

import invarlock.evaluation_oci as evaluation_oci
from invarlock.evaluation_oci import (
    OciEvaluationError,
    OciWorkerLimits,
    compose_side_worker_command,
)
from tests.runtime._support_oci import _launch


@pytest.mark.parametrize(
    "limits",
    [
        {"cpus": "0"},
        {"cpus": "1e3"},
        {"memory_mib": 127},
        {"memory_mib": "08"},
        {"user": "0:0"},
        {"user": "nobody:nogroup"},
    ],
)
def test_worker_limits_reject_ambiguous_or_unbounded_values(
    limits: dict[str, object],
) -> None:
    with pytest.raises(OciEvaluationError):
        OciWorkerLimits(**limits)  # type: ignore[arg-type]


def test_side_commands_are_isolated_argv_only_and_preserve_nvidia_initialization(
    tmp_path: Path,
) -> None:
    resources = tmp_path / "resources"
    resources.mkdir()
    job = tmp_path / "job"
    job.mkdir()
    output_parent = tmp_path / "output-root"
    output_parent.mkdir()
    launch = replace(_launch(), worker_limits=OciWorkerLimits(user="12001:13001"))
    baseline = compose_side_worker_command(
        launch=launch,
        side_launch=launch.baseline,
        provider_name="hf_transformers",
        artifact_source=resources,
        support_sources={},
        job_root=job,
        output_root=output_parent,
    )
    subject = compose_side_worker_command(
        launch=launch,
        side_launch=launch.subject,
        provider_name="tensorrt_llm",
        artifact_source=resources,
        support_sources={},
        job_root=job,
        output_root=output_parent,
    )

    assert baseline[:4] == ["docker", "run", "--rm", "--init"]
    assert baseline[baseline.index("--entrypoint") + 1] == "python"
    assert (
        subject[subject.index("--entrypoint") + 1] == "/opt/nvidia/nvidia_entrypoint.sh"
    )
    assert "/opt/invarlock/cli-venv/bin/python" in subject
    assert ["--gpus", "device=3"] == subject[
        subject.index("--gpus") : subject.index("--gpus") + 2
    ]
    for command in (baseline, subject):
        joined = " ".join(command)
        assert "signing" not in joined.lower()
        assert "--network none" in joined
        assert "--pull=never" in command
        assert command[command.index("--cpus") + 1] == "4"
        assert command[command.index("--memory") + 1] == "65536m"
        assert command[command.index("--user") + 1] == "12001:13001"
        environments = [
            command[index + 1] for index, item in enumerate(command) if item == "-e"
        ]
        assert "HOME=/tmp" in environments
        assert "HF_HOME=/tmp/huggingface" in environments
        assert "LOGNAME=12001" in environments
        assert "TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor" in environments
        assert "TRITON_CACHE_DIR=/tmp/triton" in environments
        assert "USER=12001" in environments
        assert command[command.index("--cidfile") + 1] == str(job / "container.cid")
        mounts = [
            command[index + 1]
            for index, item in enumerate(command)
            if item == "--mount"
        ]
        assert any(
            f"source={job.resolve()}" in mount
            and "target=/invarlock/job" in mount
            and "readonly" in mount
            for mount in mounts
        )
        assert any(
            f"source={output_parent.resolve()}" in mount
            and "target=/invarlock/output-root" in mount
            and "readonly" not in mount
            for mount in mounts
        )
        assert not (output_parent / "side").exists()
        assert command[-3:] == [
            "-m",
            "invarlock.evaluation_side_worker",
            "/invarlock/job/job.json",
        ]


def test_side_commands_reject_artifacts_the_worker_user_cannot_read(
    tmp_path: Path,
) -> None:
    resources = tmp_path / "resources"
    resources.mkdir()
    checkpoint = resources / "model.safetensors"
    checkpoint.write_bytes(b"weights")
    checkpoint.chmod(0o600)
    job = tmp_path / "job"
    job.mkdir()
    output_parent = tmp_path / "output-root"
    output_parent.mkdir()
    launch = replace(_launch(), worker_limits=OciWorkerLimits(user="12001:13001"))

    compose = functools.partial(
        compose_side_worker_command,
        launch=launch,
        side_launch=launch.baseline,
        provider_name="hf_transformers",
        artifact_source=resources,
        support_sources={},
        job_root=job,
        output_root=output_parent,
    )

    with pytest.raises(
        OciEvaluationError,
        match=r"not readable by the runtime worker user 12001:13001.*"
        r"model\.safetensors",
    ):
        compose()

    checkpoint.chmod(0o644)
    assert compose()[:3] == ["docker", "run", "--rm"]

    support = tmp_path / "support"
    support.mkdir()
    tokenizer = support / "tokenizer.json"
    tokenizer.write_bytes(b"{}")
    tokenizer.chmod(0o600)
    with pytest.raises(
        OciEvaluationError,
        match=r"side support resource is not readable by the runtime worker",
    ):
        compose(support_sources={"tokenizer": support})


def test_tensorrt_worker_scratch_scales_with_engine_and_stays_bounded(
    tmp_path: Path,
) -> None:
    engine = tmp_path / "engine"
    engine.mkdir()
    engine.joinpath("config.json").write_text("{}")
    engine.joinpath("rank0.engine").touch()

    assert (
        evaluation_oci._worker_tmpfs_size_gib(  # noqa: SLF001
            provider_name="tensorrt_llm", artifact_source=engine
        )
        == 4
    )
    with engine.joinpath("rank0.engine").open("wb") as stream:
        stream.truncate(3 * 1024**3 + 1)
    assert (
        evaluation_oci._worker_tmpfs_size_gib(  # noqa: SLF001
            provider_name="tensorrt_llm", artifact_source=engine
        )
        == 8
    )
    with engine.joinpath("rank0.engine").open("wb") as stream:
        stream.truncate(32 * 1024**3)
    with pytest.raises(OciEvaluationError, match="bounded worker scratch"):
        evaluation_oci._worker_tmpfs_size_gib(  # noqa: SLF001
            provider_name="tensorrt_llm", artifact_source=engine
        )


def test_tensorrt_worker_scratch_rejects_symbolic_entries(tmp_path: Path) -> None:
    engine = tmp_path / "engine"
    engine.mkdir()
    engine.joinpath("config.json").write_text("{}")
    engine.joinpath("rank0.engine").symlink_to(engine / "config.json")

    with pytest.raises(OciEvaluationError, match="symbolic links"):
        evaluation_oci._worker_tmpfs_size_gib(  # noqa: SLF001
            provider_name="tensorrt_llm", artifact_source=engine
        )


def test_worker_diagnostics_are_drained_but_bounded() -> None:
    completed = evaluation_oci.run_side_worker(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.write('o' * 100000); "
            "sys.stderr.write('e' * 100000)",
        ],
        timeout_seconds=10,
    )

    assert completed.returncode == 0
    assert len(completed.stdout.encode("utf-8")) == 64 * 1024
    assert len(completed.stderr.encode("utf-8")) == 64 * 1024


def test_worker_cancellation_stops_late_identified_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cidfile = tmp_path / "container.cid"
    container_id = "a" * 64

    class Stream:
        closed = False

        @staticmethod
        def read(_size: int) -> bytes:
            return b""

        def close(self) -> None:
            self.closed = True

    class Process:
        stdout = Stream()
        stderr = Stream()
        running = True
        waits = 0

        def wait(self, *, timeout: int) -> int:
            self.waits += 1
            if self.waits == 1:
                assert timeout == 10
                raise KeyboardInterrupt
            assert timeout == evaluation_oci._CONTAINER_STOP_SECONDS  # noqa: SLF001
            self.running = False
            return -15

        def poll(self) -> int | None:
            return None if self.running else -15

        def terminate(self) -> None:
            cidfile.write_text(container_id, encoding="ascii")

        @staticmethod
        def kill() -> None:
            raise AssertionError("graceful launcher termination should be enough")

    process = Process()

    def popen(command: list[str], **kwargs: object) -> Process:
        assert command[0] == "/usr/bin/docker"
        assert kwargs["bufsize"] == 0
        return process

    monkeypatch.setattr(evaluation_oci.subprocess, "Popen", popen)
    controls: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        evaluation_oci,
        "_container_control",
        lambda engine, action, identity: controls.append((engine, action, identity)),
    )

    with pytest.raises(KeyboardInterrupt):
        evaluation_oci.run_side_worker(
            ["/usr/bin/docker", "run", "--cidfile", str(cidfile)],
            timeout_seconds=10,
        )

    assert controls == [
        ("/usr/bin/docker", "stop", container_id),
        ("/usr/bin/docker", "kill", container_id),
    ]
    assert process.stdout.closed is True
    assert process.stderr.closed is True
    assert not cidfile.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipe inheritance contract")
def test_worker_return_is_bounded_when_a_descendant_inherits_diagnostic_pipes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ready = tmp_path / "descendant-ready"
    release = tmp_path / "release-descendant"
    launcher_exited = threading.Event()

    class ObservedProcess(subprocess.Popen[bytes]):
        def wait(self, timeout: float | None = None) -> int:
            returncode = super().wait(timeout=timeout)
            launcher_exited.set()
            return returncode

    monkeypatch.setattr(evaluation_oci.subprocess, "Popen", ObservedProcess)
    descendant = (
        "import pathlib, sys, time\n"
        "ready, release = map(pathlib.Path, sys.argv[1:])\n"
        "ready.touch()\n"
        "while not release.exists():\n"
        "    time.sleep(0.01)\n"
    )
    launcher = (
        "import pathlib, subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', sys.argv[1], *sys.argv[2:]], "
        "stdout=sys.stdout, stderr=sys.stderr)\n"
        "ready = pathlib.Path(sys.argv[2])\n"
        "while not ready.exists():\n"
        "    time.sleep(0.01)\n"
        "print('parent complete')\n"
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(
            evaluation_oci.run_side_worker,
            [sys.executable, "-c", launcher, descendant, str(ready), str(release)],
            timeout_seconds=10,
        )
        try:
            # Interpreter startup and host scheduling are not pipe cleanup.
            assert launcher_exited.wait(timeout=10)
            assert ready.is_file()
            # Keep both inherited pipes open until after the worker returns.
            # Waiting for descendant EOF must fail, even on a slow test host.
            completed = result.result(timeout=2)
        finally:
            release.touch()

    assert completed.returncode == 0
    assert "parent complete" in completed.stdout


def test_worker_outer_deadline_terminates_a_hung_process() -> None:
    completed = evaluation_oci.run_side_worker(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        timeout_seconds=1,
    )

    assert completed.returncode == 124
    assert "1-second outer deadline" in completed.stderr


def test_worker_cancellation_event_terminates_a_running_process(tmp_path: Path) -> None:
    ready = tmp_path / "worker-ready"
    cancellation_event = threading.Event()
    worker = (
        "import pathlib, sys, time\n"
        "sys.stderr.write('partial')\n"
        "sys.stderr.flush()\n"
        "pathlib.Path(sys.argv[1]).touch()\n"
        "time.sleep(60)\n"
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(
            evaluation_oci.run_side_worker,
            [sys.executable, "-c", worker, str(ready)],
            timeout_seconds=10,
            cancellation_event=cancellation_event,
        )
        # Measure cancellation after the worker writes, independent of startup time.
        deadline = time.monotonic() + 10
        while not ready.is_file() and not result.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        cancellation_event.set()
        completed = result.result(timeout=2)

    assert ready.is_file()
    assert completed.returncode == evaluation_oci._WORKER_CANCELLED_STATUS  # noqa: SLF001
    assert completed.stderr == "partial\nworker cancelled after paired side failure"


def test_worker_honors_cancellation_before_starting_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancellation_event = threading.Event()
    cancellation_event.set()
    monkeypatch.setattr(
        evaluation_oci.subprocess,
        "Popen",
        lambda *_args, **_kwargs: pytest.fail("cancelled worker must not start"),
    )

    completed = evaluation_oci.run_side_worker(
        [sys.executable, "-c", "raise SystemExit(99)"],
        timeout_seconds=10,
        cancellation_event=cancellation_event,
    )

    assert completed.returncode == evaluation_oci._WORKER_CANCELLED_STATUS  # noqa: SLF001
    assert completed.stdout == ""
    assert "cancelled after paired side failure" in completed.stderr


def test_worker_with_cancellation_token_preserves_normal_completion() -> None:
    completed = evaluation_oci.run_side_worker(
        [sys.executable, "-c", "print('complete')"],
        timeout_seconds=10,
        cancellation_event=threading.Event(),
    )

    assert completed.returncode == 0
    assert completed.stdout.strip() == "complete"
    assert completed.stderr == ""


def test_worker_with_cancellation_token_still_enforces_outer_deadline() -> None:
    completed = evaluation_oci.run_side_worker(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        timeout_seconds=1,
        cancellation_event=threading.Event(),
    )

    assert completed.returncode == 124
    assert "1-second outer deadline" in completed.stderr


def test_timeout_cleanup_stops_then_kills_the_engine_issued_container(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cidfile = tmp_path / "container.cid"
    container_id = "a" * 64
    cidfile.write_text(container_id + "\n", encoding="ascii")
    controls: list[list[str]] = []

    def control(
        command: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        controls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=b"", stderr=b"")

    class Process:
        terminated = False

        @staticmethod
        def poll() -> None:
            return None

        def terminate(self) -> None:
            self.terminated = True

        @staticmethod
        def wait(*, timeout: int) -> int:
            assert timeout == 5
            return -15

    process = Process()
    monkeypatch.setattr(evaluation_oci, "_run_bounded_command", control)

    evaluation_oci._terminate_worker(  # type: ignore[arg-type]  # noqa: SLF001
        process,
        ["/usr/bin/docker", "run", "--cidfile", str(cidfile)],
        cidfile,
    )

    assert controls == [
        ["/usr/bin/docker", "stop", "--time", "5", container_id],
        ["/usr/bin/docker", "kill", container_id],
    ]
    assert process.terminated is True


def test_worker_deadline_is_derived_from_timeout_and_schedule_size() -> None:
    assert (
        evaluation_oci._worker_outer_timeout_seconds(  # noqa: SLF001
            {"timeout_seconds": 30}, record_count=8
        )
        == 300
    )
    assert (
        evaluation_oci._worker_outer_timeout_seconds(  # noqa: SLF001
            {"timeout_seconds": 3600}, record_count=10_000
        )
        == 24 * 60 * 60
    )
    with pytest.raises(OciEvaluationError, match="positive integer"):
        evaluation_oci._worker_outer_timeout_seconds(  # noqa: SLF001
            {"timeout_seconds": True}, record_count=8
        )
