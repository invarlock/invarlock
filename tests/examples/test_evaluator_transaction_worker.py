from __future__ import annotations

import io
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

import examples.integrations.evaluator_transaction.worker as oci

IMAGE = "sha256:" + "a" * 64
ENTRYPOINT = ("python", "/opt/evaluator.py", "worker")


def test_evaluator_transaction_command_keeps_control_file_private_and_output_bounded(
    tmp_path: Path,
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    dataset = tmp_path / "records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "transaction" / "result"
    output.parent.mkdir()
    control = tmp_path / "control"
    control.mkdir(mode=0o700)

    command = oci.compose_evaluator_worker_command(
        engine="docker",
        image=IMAGE,
        entrypoint=ENTRYPOINT,
        worker_arguments=("--output", "/outputs/result"),
        model_source=model,
        dataset_source=dataset,
        output=output,
        control_root=control,
        environment={"INVARLOCK_TEST": "1"},
        timeout_seconds=30,
        output_limit_bytes=1024 * 1024,
    )

    cidfile = Path(command[command.index("--cidfile") + 1])
    assert cidfile.parent == control.resolve()
    assert str(output.parent) not in command
    tmpfs_values = [
        command[index + 1]
        for index, value in enumerate(command[:-1])
        if value == "--tmpfs"
    ]
    assert any(
        value.startswith("/outputs:") and "size=1114112" in value
        for value in tmpfs_values
    )
    assert all(
        not (value.startswith("type=bind") and "target=/outputs" in value)
        for value in command
    )


@pytest.mark.parametrize(
    ("engine", "device", "expected"),
    [
        ("docker", "cuda", ["--gpus", "all"]),
        ("docker", "cuda:2", ["--gpus", "device=2"]),
        ("podman", "cuda", ["--device", "nvidia.com/gpu=all"]),
        ("podman", "cuda:2", ["--device", "nvidia.com/gpu=2"]),
    ],
)
def test_evaluator_worker_routes_only_closed_cuda_selectors(
    tmp_path: Path, engine: str, device: str, expected: list[str]
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    dataset = tmp_path / "records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "transaction" / "result"
    output.parent.mkdir()
    control = tmp_path / "control"
    control.mkdir(mode=0o700)

    command = oci.compose_evaluator_worker_command(
        engine=engine,
        image=IMAGE,
        entrypoint=ENTRYPOINT,
        worker_arguments=("--output", "/outputs/result"),
        model_source=model,
        dataset_source=dataset,
        output=output,
        control_root=control,
        timeout_seconds=30,
        device=device,
    )

    offset = command.index(expected[0])
    assert command[offset : offset + 2] == expected
    assert f"INVARLOCK_EVALUATOR_DEVICE={device.split(':', 1)[0]}" in command


@pytest.mark.parametrize("device", ["gpu", "cuda:-1", "cuda:all", "cuda:1,2"])
def test_evaluator_worker_rejects_ambiguous_device_selectors(
    tmp_path: Path, device: str
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    dataset = tmp_path / "records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "transaction" / "result"
    output.parent.mkdir()
    control = tmp_path / "control"
    control.mkdir(mode=0o700)

    with pytest.raises(oci.OciEvaluationError, match="device"):
        oci.compose_evaluator_worker_command(
            engine="docker",
            image=IMAGE,
            entrypoint=ENTRYPOINT,
            worker_arguments=("--output", "/outputs/result"),
            model_source=model,
            dataset_source=dataset,
            output=output,
            control_root=control,
            timeout_seconds=30,
            device=device,
        )


def test_evaluator_transaction_worker_transfers_then_removes_preserved_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    dataset = tmp_path / "records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "transaction" / "result"
    observed_handles: list[str] = []
    observed: list[list[str]] = []

    def fake_run_side_worker(
        command: list[str], *, timeout_seconds: int
    ) -> subprocess.CompletedProcess[str]:
        assert timeout_seconds == 30
        handle = "a" * 64
        Path(command[command.index("--cidfile") + 1]).write_text(
            handle, encoding="ascii"
        )
        observed_handles.append(handle)
        return subprocess.CompletedProcess(command, 0, "", "")

    def fake_bounded_command(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        observed.append(command)
        if command[1] == "exec" and command[3] == "cat":
            return subprocess.CompletedProcess(command, 0, b"0", b"")
        if command[1] == "exec" and command[3] == "tar":
            archive_bytes = io.BytesIO()
            with tarfile.open(fileobj=archive_bytes, mode="w") as archive:
                directory = tarfile.TarInfo("result")
                directory.type = tarfile.DIRTYPE
                archive.addfile(directory)
                manifest = tarfile.TarInfo("result/run-manifest.json")
                manifest.size = 2
                archive.addfile(manifest, io.BytesIO(b"{}"))
            archive_path = kwargs["stdout_path"]
            assert isinstance(archive_path, Path)
            archive_path.write_bytes(archive_bytes.getvalue())
            return subprocess.CompletedProcess(command, 0, b"", b"")
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(oci, "run_side_worker", fake_run_side_worker)
    monkeypatch.setattr(oci, "_run_bounded_command", fake_bounded_command)

    result = oci.run_evaluator_worker(
        engine="docker",
        image=IMAGE,
        entrypoint=ENTRYPOINT,
        worker_arguments=("--output", "/outputs/result"),
        model_source=model,
        dataset_source=dataset,
        output=output,
        timeout_seconds=30,
    )

    assert result.returncode == 0
    assert output.is_dir()
    assert len(observed_handles) == 1
    container_handle = observed_handles[0]
    assert observed[0][1:4] == ["exec", container_handle, "cat"]
    assert observed[1][1] == "exec"
    assert observed[2][1] == "rm"
    assert container_handle in observed[1]


def test_evaluator_transaction_worker_returns_bounded_container_diagnostics_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    dataset = tmp_path / "records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "transaction" / "result"
    observed_handle: list[str] = []

    def fake_run_side_worker(
        command: list[str], *, timeout_seconds: int
    ) -> subprocess.CompletedProcess[str]:
        assert timeout_seconds == 30
        handle = "b" * 64
        Path(command[command.index("--cidfile") + 1]).write_text(
            handle, encoding="ascii"
        )
        observed_handle.append(handle)
        return subprocess.CompletedProcess(command, 0, "container-id", "")

    def fake_bounded_command(
        command: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        if command[1] == "exec":
            return subprocess.CompletedProcess(command, 0, b"7", b"")
        if command[1] == "logs":
            return subprocess.CompletedProcess(
                command, 0, b"native evaluator failed\n", b""
            )
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(oci, "run_side_worker", fake_run_side_worker)
    monkeypatch.setattr(oci, "_run_bounded_command", fake_bounded_command)

    result = oci.run_evaluator_worker(
        engine="docker",
        image=IMAGE,
        entrypoint=ENTRYPOINT,
        worker_arguments=("--output", "/outputs/result"),
        model_source=model,
        dataset_source=dataset,
        output=output,
        timeout_seconds=30,
    )

    assert result.returncode == 7
    assert result.stdout == ""
    assert result.stderr == "native evaluator failed\n"
    assert observed_handle == ["b" * 64]


def test_evaluator_transaction_output_archive_rejects_links(tmp_path: Path) -> None:
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w") as archive:
        directory = tarfile.TarInfo("result")
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)
        link = tarfile.TarInfo("result/escape")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc"
        archive.addfile(link)

    with pytest.raises(oci.OciEvaluationError, match="unsafe entry"):
        oci._extract_output_archive(
            archive_bytes.getvalue(),
            staging_root=tmp_path / "staging",
            output_name="result",
            max_bytes=1024,
        )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("engine", "runc", "engine"),
        ("image", "latest", "immutable digest"),
        ("entrypoint", (), "entrypoint"),
        ("worker_arguments", ("bad\x00",), "arguments"),
        ("timeout_seconds", 0, "timeout"),
        ("output_limit_bytes", 0, "output limit"),
        ("environment", {"BAD=KEY": "value"}, "environment"),
    ],
)
def test_compose_worker_rejects_untrusted_boundary_values(
    tmp_path: Path, field: str, value: object, match: str
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    dataset = tmp_path / "records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "transaction" / "result"
    output.parent.mkdir()
    control = tmp_path / "control"
    control.mkdir()
    values: dict[str, object] = {
        "engine": "docker",
        "image": IMAGE,
        "entrypoint": ENTRYPOINT,
        "worker_arguments": ("--output", "/outputs/result"),
        "model_source": model,
        "dataset_source": dataset,
        "output": output,
        "control_root": control,
        "timeout_seconds": 30,
        "output_limit_bytes": 1024,
    }
    values[field] = value

    with pytest.raises(oci.OciEvaluationError, match=match):
        oci.compose_evaluator_worker_command(**values)  # type: ignore[arg-type]


def test_compose_worker_rejects_symlink_and_existing_destinations(
    tmp_path: Path,
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    dataset = tmp_path / "records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    control = tmp_path / "control"
    control.mkdir()
    output = tmp_path / "transaction" / "result"
    output.parent.mkdir()
    base = {
        "engine": "docker",
        "image": IMAGE,
        "entrypoint": ENTRYPOINT,
        "worker_arguments": ("--output", "/outputs/result"),
        "model_source": model,
        "dataset_source": dataset,
        "output": output,
        "control_root": control,
        "timeout_seconds": 30,
    }

    (tmp_path / "model-link").symlink_to(model, target_is_directory=True)
    with pytest.raises(oci.OciEvaluationError, match="not a symlink"):
        oci.compose_evaluator_worker_command(
            **{**base, "model_source": tmp_path / "model-link"}
        )

    existing_output = output
    existing_output.mkdir()
    with pytest.raises(oci.OciEvaluationError, match="must be new"):
        oci.compose_evaluator_worker_command(**base)

    existing_output.rmdir()
    (control / "container.cid").write_text("x", encoding="ascii")
    with pytest.raises(oci.OciEvaluationError, match="ID destination"):
        oci.compose_evaluator_worker_command(**base)


@pytest.mark.parametrize("member_name", ["../escape", "/result/escape", "other/file"])
def test_output_archive_rejects_paths_outside_the_requested_result(
    tmp_path: Path, member_name: str
) -> None:
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w") as archive:
        member = tarfile.TarInfo(member_name)
        member.size = 1
        archive.addfile(member, io.BytesIO(b"x"))

    with pytest.raises(oci.OciEvaluationError, match="unsafe path"):
        oci._extract_output_archive(
            archive_bytes.getvalue(),
            staging_root=tmp_path / "staging",
            output_name="result",
            max_bytes=1024,
        )


def test_output_archive_rejects_empty_special_duplicate_and_oversized_payloads(
    tmp_path: Path,
) -> None:
    empty = io.BytesIO()
    with tarfile.open(fileobj=empty, mode="w"):
        pass
    with pytest.raises(oci.OciEvaluationError, match="empty"):
        oci._extract_output_archive(
            empty.getvalue(),
            staging_root=tmp_path / "empty",
            output_name="result",
            max_bytes=1024,
        )

    special = io.BytesIO()
    with tarfile.open(fileobj=special, mode="w") as archive:
        member = tarfile.TarInfo("result/device")
        member.type = tarfile.CHRTYPE
        archive.addfile(member)
    with pytest.raises(oci.OciEvaluationError, match="unsafe entry"):
        oci._extract_output_archive(
            special.getvalue(),
            staging_root=tmp_path / "special",
            output_name="result",
            max_bytes=1024,
        )

    duplicate = io.BytesIO()
    with tarfile.open(fileobj=duplicate, mode="w") as archive:
        directory = tarfile.TarInfo("result")
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)
        for _ in range(2):
            member = tarfile.TarInfo("result/value")
            member.size = 1
            archive.addfile(member, io.BytesIO(b"x"))
    with pytest.raises(oci.OciEvaluationError, match="duplicate"):
        oci._extract_output_archive(
            duplicate.getvalue(),
            staging_root=tmp_path / "duplicate",
            output_name="result",
            max_bytes=1024,
        )

    with pytest.raises(oci.OciEvaluationError, match="size limit"):
        oci._extract_output_archive(
            b"x" * (1024 + oci._EVALUATOR_STATUS_RESERVE_BYTES + 1),
            staging_root=tmp_path / "oversized",
            output_name="result",
            max_bytes=1024,
        )


def test_worker_command_bounds_real_timeout_and_output(tmp_path: Path) -> None:
    with pytest.raises(oci.OciEvaluationError, match="limit exceeded"):
        oci._run_bounded_command(
            [sys.executable, "-c", "print('x' * 100)"],
            timeout_seconds=10,
            stdout_limit=8,
        )
    with pytest.raises(oci.OciEvaluationError, match="timed out"):
        oci._run_bounded_command(
            [sys.executable, "-c", "import time; time.sleep(2)"],
            timeout_seconds=1,
            stdout_limit=1024,
        )


def test_worker_mount_permissions_and_bounded_file_output(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(oci.OciEvaluationError, match="unavailable"):
        oci._artifact_mount_source(missing, label="missing")
    bad_path = tmp_path / "bad,source"
    bad_path.mkdir()
    with pytest.raises(oci.OciEvaluationError, match="represented"):
        oci._artifact_mount_source(bad_path, label="bad")
    link = tmp_path / "link"
    link.symlink_to(bad_path, target_is_directory=True)
    with pytest.raises(oci.OciEvaluationError, match="symlink"):
        oci._artifact_mount_source(link, label="link")

    unreadable = tmp_path / "unreadable"
    unreadable.write_text("secret", encoding="utf-8")
    unreadable.chmod(0)
    try:
        with pytest.raises(oci.OciEvaluationError, match="not readable"):
            oci._assert_worker_readable(
                unreadable, user="65532:65532", label="unreadable"
            )
    finally:
        unreadable.chmod(0o644)

    destination = tmp_path / "stdout.bin"
    completed = oci._run_bounded_command(
        [sys.executable, "-c", "print('bounded')"],
        timeout_seconds=10,
        stdout_limit=1024,
        stdout_path=destination,
    )
    assert completed.returncode == 0
    assert destination.read_bytes() == b"bounded\n"


def test_worker_process_and_container_handle_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cidfile = tmp_path / "cid"
    command = ["docker", "run", "--cidfile", str(cidfile)]
    assert oci._worker_cidfile(command) == cidfile
    assert oci._worker_container_handle(command, cidfile) is None
    cidfile.write_text("c" * 64, encoding="ascii")
    assert oci._worker_container_handle(command, cidfile) == "c" * 64
    cidfile.unlink()
    assert oci._worker_container_handle(command, cidfile, "d" * 64 + "\n") == ("d" * 64)
    assert oci._worker_container_handle(command, cidfile, "not-an-id\n") is None
    assert (
        oci._worker_container_handle(
            ["unknown-engine", "run", "--cidfile", str(cidfile)],
            cidfile,
            "e" * 64 + "\n",
        )
        is None
    )
    assert oci._worker_cidfile(["docker", "run"]) is None


def test_worker_archive_path_and_stream_error_boundaries(tmp_path: Path) -> None:
    archive_path = tmp_path / "output.tar"
    with tarfile.open(archive_path, mode="w") as archive:
        directory = tarfile.TarInfo("result")
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)
        member = tarfile.TarInfo("result/value")
        member.size = 1
        archive.addfile(member, io.BytesIO(b"x"))
    staging = tmp_path / "staging"
    assert oci._extract_output_archive(
        archive_path, staging_root=staging, output_name="result", max_bytes=1024
    ).is_dir()

    with pytest.raises(oci.OciEvaluationError, match="unavailable"):
        oci._extract_output_archive(
            tmp_path / "missing.tar",
            staging_root=tmp_path / "missing-staging",
            output_name="result",
            max_bytes=1024,
        )
    link = tmp_path / "archive-link"
    link.symlink_to(archive_path)
    with pytest.raises(oci.OciEvaluationError, match="unsafe"):
        oci._extract_output_archive(
            link,
            staging_root=tmp_path / "link-staging",
            output_name="result",
            max_bytes=1024,
        )
    with pytest.raises(oci.OciEvaluationError, match="could not be extracted"):
        oci._extract_output_archive(
            b"not-a-tar",
            staging_root=tmp_path / "invalid-staging",
            output_name="result",
            max_bytes=1024,
        )

    oversized = io.BytesIO()
    with tarfile.open(fileobj=oversized, mode="w") as archive:
        directory = tarfile.TarInfo("result")
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)
        member = tarfile.TarInfo("result/value")
        payload = b"x" * 2048
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))
    with pytest.raises(oci.OciEvaluationError, match="size limit"):
        oci._extract_output_archive(
            oversized.getvalue(),
            staging_root=tmp_path / "oversized-content",
            output_name="result",
            max_bytes=1024,
        )


def test_worker_removal_command_propagates_cleanup_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_command(
        command: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(oci, "_run_bounded_command", fake_command)
    oci._remove_worker_container("docker", "worker")
    assert calls == [["docker", "rm", "--force", "--volumes", "worker"]]

    def failing_command(
        command: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(command, 4, b"", b"cleanup failed")

    monkeypatch.setattr(oci, "_run_bounded_command", failing_command)
    with pytest.raises(oci.OciEvaluationError, match="cleanup failed"):
        oci._remove_worker_container("docker", "worker")
    monkeypatch.setattr(
        oci,
        "_run_bounded_command",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            oci.OciEvaluationError("control")
        ),
    )
    with pytest.raises(oci.OciEvaluationError, match="cleanup did not complete"):
        oci._remove_worker_container("docker", "worker")


@pytest.mark.parametrize("failure", ["timeout is invalid", "cleanup failed"])
def test_worker_discards_private_transfer_files_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    dataset = tmp_path / "records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "transaction" / "result"
    control_files: list[Path] = []

    def failed_launch(
        command: list[str], *, timeout_seconds: int
    ) -> subprocess.CompletedProcess[str]:
        assert timeout_seconds == 30
        cidfile = Path(command[command.index("--cidfile") + 1])
        cidfile.write_text("a" * 64, encoding="ascii")
        control_files.append(cidfile)
        return subprocess.CompletedProcess(command, 1, "", "engine failed")

    def failed_cleanup(
        command: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        assert command[1:] == ["rm", "--force", "--volumes", "a" * 64]
        return subprocess.CompletedProcess(command, 4, b"", b"cleanup failed")

    monkeypatch.setattr(oci, "run_side_worker", failed_launch)
    monkeypatch.setattr(oci, "_run_bounded_command", failed_cleanup)
    with pytest.raises(oci.OciEvaluationError, match=failure):
        oci.run_evaluator_worker(
            engine="docker",
            image=IMAGE,
            entrypoint=ENTRYPOINT,
            worker_arguments=("--output", "/outputs/result"),
            model_source=model,
            dataset_source=dataset,
            output=output,
            timeout_seconds=30 if failure == "cleanup failed" else 0,
        )
    assert all(not path.parent.exists() for path in control_files)
    assert not list(output.parent.iterdir())


def test_worker_returns_engine_failures_and_rejects_missing_handles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    dataset = tmp_path / "records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "transaction" / "result"

    monkeypatch.setattr(
        oci,
        "run_side_worker",
        lambda command, **_kwargs: subprocess.CompletedProcess(
            command, 9, "", "engine failed"
        ),
    )
    monkeypatch.setattr(oci, "_worker_container_handle", lambda *_args: "worker")
    monkeypatch.setattr(
        oci,
        "_run_bounded_command",
        lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0, b"", b""),
    )
    failed = oci.run_evaluator_worker(
        engine="docker",
        image=IMAGE,
        entrypoint=ENTRYPOINT,
        worker_arguments=("--output", "/outputs/result"),
        model_source=model,
        dataset_source=dataset,
        output=output,
        timeout_seconds=30,
    )
    assert failed.returncode == 9

    monkeypatch.setattr(
        oci,
        "run_side_worker",
        lambda command, **_kwargs: subprocess.CompletedProcess(command, 0, "", ""),
    )
    monkeypatch.setattr(oci, "_worker_container_handle", lambda *_args: None)
    with pytest.raises(oci.OciEvaluationError, match="container handle"):
        oci.run_evaluator_worker(
            engine="docker",
            image=IMAGE,
            entrypoint=ENTRYPOINT,
            worker_arguments=("--output", "/outputs/result"),
            model_source=model,
            dataset_source=dataset,
            output=output,
            timeout_seconds=30,
        )
