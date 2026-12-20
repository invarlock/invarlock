from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from invarlock.core.runtime_provider import (
    EvaluationBatch,
    EvaluationInputPart,
    EvaluationRecord,
    RuntimeExecutionSettings,
    evaluation_input_parts_sha256,
)
from invarlock.runtime_providers import _pinned_file
from invarlock.runtime_providers import _tensorrt_llm_execution as execution
from invarlock.runtime_providers import _tensorrt_llm_inspection as inspection
from invarlock.runtime_providers import tensorrt_llm_runner as runner
from invarlock.runtime_providers import tensorrt_llm_session as session


def test_runtime_resource_budgets_match_static_inspection_for_qwen3_contract() -> None:
    assert runner._MAX_CONFIG_BYTES == inspection._MAX_ENGINE_CONFIG_BYTES  # noqa: SLF001
    assert (  # noqa: SLF001
        runner._MAX_TOKENIZER_BYTES == inspection._MAX_TOKENIZER_CONTRACT_BYTES
    )
    assert runner._MAX_JSON_DEPTH == inspection._MAX_JSON_DEPTH  # noqa: SLF001
    assert runner._MAX_JSON_ITEMS == inspection._MAX_JSON_ITEMS  # noqa: SLF001
    assert runner._MAX_JSON_ITEMS >= 1_060_694  # noqa: SLF001
    assert runner._MAX_JSON_ITEMS <= 1_250_000  # noqa: SLF001


def test_strict_json_rejects_ambiguous_or_unbounded_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(runner.TensorRTLLMRunnerError, match="duplicate object key"):
        runner._strict_json_object(b'{"value":1,"value":2}', label="request")  # noqa: SLF001

    with pytest.raises(runner.TensorRTLLMRunnerError, match="non-finite number"):
        runner._strict_json_object(b'{"value":NaN}', label="request")  # noqa: SLF001

    with pytest.raises(runner.TensorRTLLMRunnerError, match="not strict JSON"):
        runner._strict_json_object(b"\xff", label="request")  # noqa: SLF001

    with pytest.raises(runner.TensorRTLLMRunnerError, match="must be a JSON object"):
        runner._strict_json_object(b"[]", label="request")  # noqa: SLF001

    monkeypatch.setattr(runner, "_MAX_JSON_DEPTH", 0)
    with pytest.raises(runner.TensorRTLLMRunnerError, match="maximum nesting depth"):
        runner._validate_json_budget({"nested": {}})  # noqa: SLF001

    monkeypatch.setattr(runner, "_MAX_JSON_DEPTH", 64)
    monkeypatch.setattr(runner, "_MAX_JSON_ITEMS", 1)
    with pytest.raises(runner.TensorRTLLMRunnerError, match="maximum item count"):
        runner._validate_json_budget({"value": 1})  # noqa: SLF001

    monkeypatch.setattr(runner, "_MAX_JSON_ITEMS", 100)
    with pytest.raises(runner.TensorRTLLMRunnerError, match="not text"):
        runner._validate_json_budget({1: "value"})  # type: ignore[dict-item]  # noqa: SLF001

    assert runner._validate_json_budget([1]) == 2  # noqa: SLF001
    with pytest.raises(runner.TensorRTLLMRunnerError, match="non-finite number"):
        runner._validate_json_budget(float("nan"))  # noqa: SLF001


def test_runner_file_and_path_helpers_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(runner.TensorRTLLMRunnerError, match="exceeds the byte limit"):
        runner._read_bounded(  # noqa: SLF001
            stream=io.BytesIO(b"too-long"),
            limit=3,
            label="request",
        )

    missing = tmp_path / "missing.json"
    with pytest.raises(runner.TensorRTLLMRunnerError, match="is unavailable"):
        runner._read_regular_file(missing, 32, label="request")  # noqa: SLF001

    directory = tmp_path / "directory"
    directory.mkdir()
    with pytest.raises(runner.TensorRTLLMRunnerError, match="bounded regular file"):
        runner._read_regular_file(directory, 32, label="request")  # noqa: SLF001

    with pytest.raises(runner.TensorRTLLMRunnerError, match="path is invalid"):
        runner._canonical_path("", label="request")  # noqa: SLF001
    with pytest.raises(runner.TensorRTLLMRunnerError, match="canonical and absolute"):
        runner._canonical_path("relative.json", label="request")  # noqa: SLF001
    with pytest.raises(runner.TensorRTLLMRunnerError, match="path is unavailable"):
        runner._canonical_path(str(missing), label="request")  # noqa: SLF001

    target = tmp_path / "target.json"
    target.write_text("{}", encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(
        runner.TensorRTLLMRunnerError, match="must not contain symlinks"
    ):
        runner._canonical_path(str(link), label="request")  # noqa: SLF001

    with pytest.raises(runner.TensorRTLLMRunnerError, match="supported bound"):
        runner._positive_integer(True, label="value", maximum=8)  # noqa: SLF001
    with pytest.raises(runner.TensorRTLLMRunnerError, match="supported bound"):
        runner._nonnegative_integer(-1, label="value", maximum=8)  # noqa: SLF001


@pytest.mark.skipif(
    os.name != "posix" or not hasattr(os, "O_NOFOLLOW"),
    reason="secure file pinning requires POSIX nofollow support",
)
def test_pinned_file_rejects_size_mode_and_digest_drift(tmp_path: Path) -> None:
    candidate = tmp_path / "runner"
    candidate.write_bytes(b"authenticated-runner")

    with pytest.raises(execution.TensorRTLLMExecutionError, match="size bound"):
        execution._PinnedFile.open(  # noqa: SLF001
            candidate,
            expected_sha256=None,
            require_executable=False,
            max_bytes=4,
        )

    with pytest.raises(execution.TensorRTLLMExecutionError, match="not executable"):
        execution._PinnedFile.open(  # noqa: SLF001
            candidate,
            expected_sha256=None,
            require_executable=True,
        )

    candidate.chmod(0o700)
    with pytest.raises(
        execution.TensorRTLLMExecutionError, match="digest does not match"
    ):
        execution._PinnedFile.open(  # noqa: SLF001
            candidate,
            expected_sha256=hashlib.sha256(b"different").hexdigest(),
            require_executable=True,
        )

    pinned = execution._PinnedFile.open(  # noqa: SLF001
        candidate,
        expected_sha256=hashlib.sha256(b"authenticated-runner").hexdigest(),
        require_executable=True,
    )
    pinned.close()
    pinned.close()
    with pytest.raises(
        execution.TensorRTLLMExecutionError, match="pinned file is closed"
    ):
        pinned.recheck()


@pytest.mark.skipif(
    not hasattr(os, "mkfifo") or not hasattr(os, "O_NONBLOCK"),
    reason="nonblocking named pipes unavailable",
)
def test_pinned_file_rejects_named_pipe_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipe = tmp_path / "runner.pipe"
    os.mkfifo(pipe)
    real_open = os.open

    def checked_open(path, flags, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        if path == pipe.name:
            assert flags & os.O_NONBLOCK
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(execution.os, "open", checked_open)
    with pytest.raises(
        execution.TensorRTLLMExecutionError, match="changed while being opened"
    ):
        execution._PinnedFile.open(  # noqa: SLF001
            pipe, expected_sha256=None, require_executable=False
        )


@pytest.mark.skipif(
    os.name != "posix" or not hasattr(os, "O_NOFOLLOW"),
    reason="secure file pinning requires POSIX nofollow support",
)
def test_pinned_file_rejects_untrusted_parent_and_open_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = tmp_path / "runner"
    candidate.write_bytes(b"authenticated-runner")

    real_open = execution.os.open
    monkeypatch.setattr(
        execution.os,
        "open",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("denied")),
    )
    with pytest.raises(execution.TensorRTLLMExecutionError, match="root cannot"):
        execution._PinnedFile.open(  # noqa: SLF001
            candidate,
            expected_sha256=None,
            require_executable=False,
        )

    monkeypatch.setattr(execution.os, "open", real_open)
    monkeypatch.setattr(
        _pinned_file, "_parent_entry_is_protected", lambda *_args: False
    )
    with pytest.raises(execution.TensorRTLLMExecutionError, match="writable parent"):
        execution._PinnedFile.open(  # noqa: SLF001
            candidate,
            expected_sha256=None,
            require_executable=False,
            require_secure_parents=True,
        )

    monkeypatch.undo()
    real_parent = tmp_path / "real-parent"
    real_parent.mkdir()
    real_parent.joinpath("runner").write_bytes(b"authenticated-runner")
    linked_parent = tmp_path / "linked-parent"
    linked_parent.symlink_to(real_parent, target_is_directory=True)
    with pytest.raises(
        execution.TensorRTLLMExecutionError,
        match="symlink or inaccessible directory",
    ):
        execution._PinnedFile.open(  # noqa: SLF001
            linked_parent / "runner",
            expected_sha256=None,
            require_executable=False,
        )

    identities = iter(((1, 2, 3), (1, 2, 4)))
    monkeypatch.setattr(_pinned_file, "stat_identity", lambda _value: next(identities))
    with pytest.raises(execution.TensorRTLLMExecutionError, match="changed while"):
        execution._PinnedFile.open(  # noqa: SLF001
            candidate,
            expected_sha256=None,
            require_executable=False,
        )


def test_proc_fact_reader_rejects_missing_oversized_and_non_ascii_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(execution.TensorRTLLMExecutionError, match="is unavailable"):
        execution._read_bounded_proc_text(  # noqa: SLF001
            tmp_path / "missing",
            label="process fact",
        )

    oversized = tmp_path / "oversized"
    oversized.write_bytes(b"abc")
    monkeypatch.setattr(execution, "_MAX_PROC_FACT_BYTES", 2)
    with pytest.raises(execution.TensorRTLLMExecutionError, match="size limit"):
        execution._read_bounded_proc_text(oversized, label="process fact")  # noqa: SLF001

    non_ascii = tmp_path / "non-ascii"
    non_ascii.write_bytes(b"\xff")
    monkeypatch.setattr(execution, "_MAX_PROC_FACT_BYTES", 128)
    with pytest.raises(execution.TensorRTLLMExecutionError, match="canonical ASCII"):
        execution._read_bounded_proc_text(non_ascii, label="process fact")  # noqa: SLF001


def test_proc_read_failure_closes_the_open_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fact = tmp_path / "status"
    fact.write_bytes(b"status")
    opened = []

    def fail_read(descriptor: int, _size: int) -> bytes:
        opened.append(descriptor)
        raise OSError("read interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(execution.os, "read", fail_read)
        with pytest.raises(
            execution.TensorRTLLMExecutionError, match="process fact cannot be read"
        ) as caught:
            execution._read_bounded_proc_text(fact, label="process fact")

    assert isinstance(caught.value.__cause__, OSError)
    (descriptor,) = opened
    with pytest.raises(OSError):
        os.fstat(descriptor)


def test_process_status_and_vendor_interpreter_contracts_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(execution.TensorRTLLMExecutionError, match="incomplete"):
        execution._parse_restricted_process_status("ignored line\n")  # noqa: SLF001

    duplicated = (
        "NoNewPrivs:\t1\n"
        "NoNewPrivs:\t1\n"
        "CapInh:\t0000000000000000\n"
        "CapPrm:\t0000000000000000\n"
        "CapEff:\t0000000000000000\n"
        "CapBnd:\t0000000000000000\n"
        "CapAmb:\t0000000000000000\n"
    )
    with pytest.raises(execution.TensorRTLLMExecutionError, match="not canonical"):
        execution._parse_restricted_process_status(duplicated)  # noqa: SLF001

    monkeypatch.setattr(execution, "_VENDOR_PYTHON", tmp_path / "missing-python")
    with pytest.raises(execution.TensorRTLLMExecutionError, match="cannot be resolved"):
        execution._resolve_vendor_python()  # noqa: SLF001


def test_run_directory_rejects_use_after_cleanup() -> None:
    run_directory = execution._RunDirectory.create()  # noqa: SLF001
    assert run_directory.environment()["HOME"] == str(run_directory.path)
    run_directory.close()
    run_directory.close()
    with pytest.raises(
        execution.TensorRTLLMExecutionError, match="directory is closed"
    ):
        run_directory.recheck()


@pytest.mark.parametrize("blocked", [False, True])
def test_run_directory_does_not_report_success_when_files_remain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blocked: bool
) -> None:
    root = tmp_path.resolve() / "run"
    root.mkdir()
    monkeypatch.setattr(execution.tempfile, "mkdtemp", lambda **kwargs: str(root))
    directory = execution._RunDirectory.create()
    payload = root / "payload"
    payload.write_bytes(b"pending")

    def incomplete_removal(path: Path) -> None:
        assert path == root
        if blocked:
            raise PermissionError("removal denied")

    with monkeypatch.context() as patch:
        patch.setattr(execution.shutil, "rmtree", incomplete_removal)
        with pytest.raises(
            execution.TensorRTLLMExecutionError, match="directory cleanup failed"
        ) as caught:
            directory.close()

    assert payload.read_bytes() == b"pending"
    if blocked:
        assert isinstance(caught.value.__cause__, PermissionError)
    else:
        assert "cleanup left files behind" in str(caught.value.__cause__)
    with pytest.raises(OSError):
        os.fstat(directory.descriptor)


def test_finite_float_parser_rejects_nonfinite_values() -> None:
    assert runner._finite_float("1.25") == 1.25  # noqa: SLF001
    with pytest.raises(runner.TensorRTLLMRunnerError, match="non-finite number"):
        runner._finite_float("nan")  # noqa: SLF001


def test_strict_json_accepts_canonical_finite_object() -> None:
    payload = json.dumps(
        {"nested": [1, 2.5]},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    assert runner._strict_json_object(payload, label="request") == {  # noqa: SLF001
        "nested": [1, 2.5]
    }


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


def test_execution_identity_helpers_cover_protected_and_rejected_entries() -> None:
    protected = SimpleNamespace(st_mode=stat.S_IFDIR | 0o755, st_uid=os.geteuid())
    entry = SimpleNamespace(st_uid=os.geteuid())
    assert _pinned_file._parent_entry_is_protected(protected, entry) is True  # noqa: SLF001

    writable = SimpleNamespace(st_mode=stat.S_IFDIR | 0o777, st_uid=99999)
    assert _pinned_file._parent_entry_is_protected(writable, entry) is False  # noqa: SLF001

    assert execution._parse_mount_id("mnt_id:\t42\n") == 42  # noqa: SLF001
    for payload in ("", "mnt_id: 0\n", "mnt_id: 1\nmnt_id: 2\n"):
        with pytest.raises(
            execution.TensorRTLLMExecutionError,
            match="mount identity is not canonical",
        ):
            execution._parse_mount_id(payload)  # noqa: SLF001


def test_readonly_and_process_status_checks_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        execution.os,
        "fstatvfs",
        lambda _descriptor: SimpleNamespace(f_flag=0),
    )
    with pytest.raises(execution.TensorRTLLMExecutionError, match="read-only"):
        execution._require_readonly_descriptor(1, label="runtime")  # noqa: SLF001

    restricted = (
        "NoNewPrivs:\t0\n"
        "CapInh:\t0000000000000000\n"
        "CapPrm:\t0000000000000000\n"
        "CapEff:\t0000000000000000\n"
        "CapBnd:\t0000000000000000\n"
        "CapAmb:\t0000000000000000\n"
    )
    with pytest.raises(
        execution.TensorRTLLMExecutionError,
        match="permits privilege acquisition",
    ):
        execution._parse_restricted_process_status(restricted)  # noqa: SLF001


def test_official_runner_and_trusted_executable_checks_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(execution.TensorRTLLMExecutionError, match="official installed"):
        execution._pin_official_runner(  # noqa: SLF001
            tmp_path / "other",
            expected_sha256=None,
        )

    executable = tmp_path / "runner"
    executable.write_bytes(b"runner")
    executable.chmod(0o755)
    monkeypatch.setattr(execution, "_REQUIRED_EXECUTABLE_OWNER", (99999, 99999))
    with pytest.raises(
        execution.TensorRTLLMExecutionError, match="ownership is invalid"
    ):
        execution._pin_trusted_executable(  # noqa: SLF001
            executable,
            expected_sha256=None,
            label="runner",
        )


def test_pinned_file_recheck_detects_unavailability_and_digest_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = tmp_path / "runner"
    candidate.write_bytes(b"authenticated-runner")
    pinned = execution._PinnedFile.open(  # noqa: SLF001
        candidate,
        expected_sha256=None,
        require_executable=False,
    )
    try:
        real_stat = execution.os.stat

        def unavailable(*args: object, **kwargs: object) -> os.stat_result:
            if kwargs.get("dir_fd") == pinned.parent_descriptor:
                raise FileNotFoundError("gone")
            return real_stat(*args, **kwargs)

        monkeypatch.setattr(execution.os, "stat", unavailable)
        with pytest.raises(execution.TensorRTLLMExecutionError, match="unavailable"):
            pinned.recheck()
    finally:
        pinned.close()


def test_immutable_boundary_and_run_directory_reject_changed_state(
    tmp_path: Path,
) -> None:
    boundary = execution._ImmutableExecutionBoundary(  # noqa: SLF001
        root_descriptor=-1,
        root_initial_stat=tmp_path.stat(),
        mount_id=1,
    )
    boundary._closed = True  # noqa: SLF001
    with pytest.raises(execution.TensorRTLLMExecutionError, match="boundary is closed"):
        boundary.recheck(SimpleNamespace(), SimpleNamespace())  # type: ignore[arg-type]

    run_directory = execution._RunDirectory.create()  # noqa: SLF001
    original = run_directory.path
    moved = original.with_name(original.name + "-moved")
    original.rename(moved)
    try:
        with pytest.raises(
            execution.TensorRTLLMExecutionError, match="directory became unavailable"
        ):
            run_directory.recheck()
        original.mkdir()
        try:
            with pytest.raises(
                execution.TensorRTLLMExecutionError, match="runtime directory changed"
            ):
                run_directory.recheck()
        finally:
            original.rmdir()
    finally:
        moved.rename(original)
        run_directory.close()


def test_execution_boundary_and_cleanup_reject_named_object_replacement(
    tmp_path: Path,
) -> None:
    descriptor = os.open(tmp_path, os.O_RDONLY)
    boundary = execution._ImmutableExecutionBoundary(  # noqa: SLF001
        root_descriptor=descriptor,
        root_initial_stat=os.fstat(descriptor),
        mount_id=1,
    )
    try:
        with pytest.raises(
            execution.TensorRTLLMExecutionError,
            match="root filesystem changed",
        ):
            boundary.recheck(  # type: ignore[arg-type]
                SimpleNamespace(),
                SimpleNamespace(),
            )
    finally:
        boundary.close()

    run_directory = execution._RunDirectory.create()  # noqa: SLF001
    original = run_directory.path
    moved = original.with_name(original.name + "-moved")
    original.rename(moved)
    original.mkdir()
    try:
        with pytest.raises(
            execution.TensorRTLLMExecutionError,
            match="cleanup failed",
        ):
            run_directory.close()
    finally:
        original.rmdir()
        moved.rmdir()


def test_hash_descriptor_rejects_truncation_and_growth(tmp_path: Path) -> None:
    candidate = tmp_path / "payload"
    candidate.write_bytes(b"abc")
    descriptor = os.open(candidate, os.O_RDONLY)
    try:
        with pytest.raises(execution.TensorRTLLMExecutionError, match="changed"):
            execution._PinnedFile._hash_descriptor(descriptor, 4)  # noqa: SLF001
        with pytest.raises(execution.TensorRTLLMExecutionError, match="grew"):
            execution._PinnedFile._hash_descriptor(descriptor, 2)  # noqa: SLF001
    finally:
        os.close(descriptor)


def test_pinned_file_rejects_unsupported_or_invalid_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(execution.os, "name", "nt")
    with pytest.raises(execution.TensorRTLLMExecutionError, match="POSIX"):
        execution._PinnedFile.open(  # noqa: SLF001
            "candidate",
            expected_sha256=None,
            require_executable=False,
        )

    monkeypatch.setattr(execution.os, "name", "posix")

    class InvalidPath:
        def __fspath__(self) -> str:
            raise TypeError("invalid")

    with pytest.raises(execution.TensorRTLLMExecutionError, match="path is invalid"):
        execution._PinnedFile.open(  # type: ignore[arg-type]  # noqa: SLF001
            InvalidPath(),
            expected_sha256=None,
            require_executable=False,
        )


def test_pinned_file_recheck_detects_content_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate = tmp_path / "payload"
    candidate.write_bytes(b"one")
    pinned = execution._PinnedFile.open(  # noqa: SLF001
        candidate,
        expected_sha256=None,
        require_executable=False,
    )
    try:
        candidate.write_bytes(b"two")
        monkeypatch.setattr(
            _pinned_file,
            "stat_identity",
            lambda value: (value.st_dev, value.st_ino, value.st_size),
        )
        with pytest.raises(execution.TensorRTLLMExecutionError, match="digest changed"):
            pinned.recheck()
    finally:
        pinned.close()


def test_proc_and_descriptor_fact_helpers_cover_success_and_io_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        execution,
        "_read_bounded_proc_text",
        lambda *_args, **_kwargs: "mnt_id:\t533\n",
    )
    assert execution._descriptor_mount_id(3) == 533  # noqa: SLF001

    monkeypatch.setattr(
        execution.os,
        "fstatvfs",
        lambda _descriptor: (_ for _ in ()).throw(OSError("unavailable")),
    )
    with pytest.raises(
        execution.TensorRTLLMExecutionError, match="facts are unavailable"
    ):
        execution._require_readonly_descriptor(3, label="runtime")  # noqa: SLF001


def test_restricted_process_status_reader_accepts_closed_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    restricted = (
        "NoNewPrivs:\t1\n"
        "CapInh:\t0000000000000000\n"
        "CapPrm:\t0000000000000000\n"
        "CapEff:\t0000000000000000\n"
        "CapBnd:\t0000000000000000\n"
        "CapAmb:\t0000000000000000\n"
    )
    monkeypatch.setattr(
        execution,
        "_read_bounded_proc_text",
        lambda *_args, **_kwargs: restricted,
    )
    execution._require_restricted_process_status()  # noqa: SLF001


def test_execution_boundary_create_and_recheck_report_filesystem_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    real_open = execution.os.open

    def denied(path: object, *args: object, **kwargs: object) -> int:
        if path == "/":
            raise PermissionError("denied")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(execution.os, "open", denied)
    with pytest.raises(execution.TensorRTLLMExecutionError, match="cannot be opened"):
        execution._ImmutableExecutionBoundary.create(  # noqa: SLF001
            SimpleNamespace(),  # type: ignore[arg-type]
            SimpleNamespace(),  # type: ignore[arg-type]
        )

    monkeypatch.setattr(execution.os, "open", real_open)
    descriptor = os.open(tmp_path, os.O_RDONLY)
    boundary = execution._ImmutableExecutionBoundary(  # noqa: SLF001
        root_descriptor=descriptor,
        root_initial_stat=os.fstat(descriptor),
        mount_id=1,
    )
    monkeypatch.setattr(
        execution.os,
        "fstat",
        lambda _descriptor: (_ for _ in ()).throw(OSError("gone")),
    )
    try:
        with pytest.raises(execution.TensorRTLLMExecutionError, match="unavailable"):
            boundary.recheck(  # type: ignore[arg-type]
                SimpleNamespace(),
                SimpleNamespace(),
            )
    finally:
        monkeypatch.undo()
        boundary.close()
        boundary.close()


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


def _runtime_record(
    *, role: str = "prompt", digest: str | None = None
) -> EvaluationRecord:
    text = "prompt"
    part = EvaluationInputPart(
        kind="text",
        role=role,
        text=text,
        sha256=hashlib.sha256(text.encode()).hexdigest(),
    )
    return EvaluationRecord(
        record_id="record",
        input_text=text,
        input_sha256=digest or evaluation_input_parts_sha256((part,)),
        input_parts=(part,),
    )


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


@pytest.mark.parametrize("failure", ["parent_close", "leaf_close", "hash_interrupt"])
def test_pinned_file_cleanup_keeps_ownership_on_failures(
    tmp_path, monkeypatch, failure
):
    source = tmp_path / "pinned"
    source.write_bytes(b"pinned payload")
    original_open, original_close = os.open, os.close
    active = set()
    failed = False
    armed = failure == "parent_close"

    def open_tracked(*args, **kwargs):
        descriptor = original_open(*args, **kwargs)
        active.add(descriptor)
        return descriptor

    def close_checked(descriptor):
        nonlocal failed
        original_close(descriptor)
        active.discard(descriptor)
        if not failed and armed and failure in {"parent_close", "leaf_close"}:
            failed = True
            raise OSError("close failed")

    def interrupt_hash(*args):
        raise KeyboardInterrupt("hash interrupted")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, "open", open_tracked)
            patch.setattr(os, "close", close_checked)
            if failure == "hash_interrupt":
                patch.setattr(execution._PinnedFile, "_hash_descriptor", interrupt_hash)
            expected = KeyboardInterrupt if failure == "hash_interrupt" else OSError
            with pytest.raises(expected):
                pinned = execution._PinnedFile.open(
                    source, expected_sha256=None, require_executable=False
                )
                armed = True
                pinned.close()
        assert not active, f"leaked descriptors {active}"
    finally:
        for descriptor in active:
            original_close(descriptor)
