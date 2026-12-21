from __future__ import annotations

import hashlib
import io
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

import invarlock.evidence_pack_json as strict_json
from invarlock.evidence_pack_json import (
    StrictJsonError,
    copy_regular_file_snapshot,
    load_json,
    load_json_object,
    parse_json_bytes,
    read_json_object_snapshot,
    read_jsonl_snapshot,
    read_regular_file_bytes,
    sha256_prefixed,
)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b'{"key":1,"key":2}', "duplicate key"),
        (b'{"value":NaN}', "non-standard constant"),
        (b'{"value":Infinity}', "non-standard constant"),
        (b'{"value":1e9999}', "non-finite number"),
        (b'{"value":', "not valid JSON"),
        (b'{"value":"\xff"}', "not UTF-8 JSON"),
    ],
)
def test_strict_json_rejects_ambiguous_or_nonstandard_bytes(
    payload: bytes, message: str
) -> None:
    with pytest.raises(StrictJsonError, match=message):
        parse_json_bytes(payload, label="evidence input")


def test_strict_json_rejects_excessive_nesting_without_leaking_recursion() -> None:
    payload = (b'{"x":' * 100_000) + b"null" + (b"}" * 100_000)

    with pytest.raises(StrictJsonError, match="not valid JSON"):
        parse_json_bytes(payload, label="nested observation")


def test_regular_file_reader_is_bounded_and_rejects_unsafe_nodes(
    tmp_path: Path,
) -> None:
    source = tmp_path / "input.json"
    source.write_bytes(b'{"ok":true}')

    assert read_regular_file_bytes(source, label="input") == b'{"ok":true}'
    assert (
        read_regular_file_bytes(source, label="input", max_bytes=11) == b'{"ok":true}'
    )
    for invalid_limit in (0, -1, True, 1.5):
        with pytest.raises(StrictJsonError, match="positive integer"):
            read_regular_file_bytes(
                source,
                label="input",
                max_bytes=invalid_limit,  # type: ignore[arg-type]
            )
    with pytest.raises(StrictJsonError, match="size limit"):
        read_regular_file_bytes(source, label="input", max_bytes=10)

    link = tmp_path / "input-link.json"
    link.symlink_to(source)
    with pytest.raises(StrictJsonError, match="must not be a symlink"):
        read_regular_file_bytes(link, label="input")
    with pytest.raises(StrictJsonError, match="regular file"):
        read_regular_file_bytes(tmp_path, label="input")
    with pytest.raises(StrictJsonError, match="unavailable"):
        read_regular_file_bytes(tmp_path / "missing.json", label="input")


@pytest.mark.parametrize("operation", ["read", "copy"])
def test_regular_file_open_rejects_fifo_replacement_without_blocking(
    tmp_path: Path, operation: str
) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("named pipes are unavailable")
    source = tmp_path / "source.json"
    source.write_bytes(b"{}")
    # Bound the child so a regression cannot hang the test runner. Replace the
    # actual file between lstat and open, then exercise the real OS descriptor.
    script = """
import errno
import os
import sys
from pathlib import Path
from invarlock.evidence_pack_json import (
    StrictJsonError, copy_regular_file_snapshot, read_regular_file_bytes,
)
source = Path(sys.argv[1])
destination = source.with_name('snapshot.json')
real_open = os.open
opened = []
def swap(path, flags, *args, **kwargs):
    if Path(path) == source:
        source.unlink()
        os.mkfifo(source)
    descriptor = real_open(path, flags, *args, **kwargs)
    opened.append(descriptor)
    return descriptor
os.open = swap
try:
    if sys.argv[2] == 'read':
        read_regular_file_bytes(source, label='input', max_bytes=1024)
    else:
        copy_regular_file_snapshot(source, destination, label='input', max_bytes=1024)
except StrictJsonError:
    pass
else:
    raise AssertionError('FIFO replacement was accepted')
assert not destination.exists()
assert opened
for descriptor in opened:
    try:
        os.fstat(descriptor)
    except OSError as exc:
        assert exc.errno == errno.EBADF
    else:
        raise AssertionError('descriptor leaked')
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(source), operation],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_snapshot_copy_is_exact_no_clobber_and_preserves_requested_mode(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"authenticated bytes")
    destination = tmp_path / "snapshot.bin"

    copy_regular_file_snapshot(source, destination, label="artifact", mode=0o440)

    assert destination.read_bytes() == source.read_bytes()
    assert destination.stat().st_mode & 0o777 == 0o440
    with pytest.raises(StrictJsonError, match="could not be copied safely"):
        copy_regular_file_snapshot(source, destination, label="artifact")

    linked_source = tmp_path / "linked-source.bin"
    linked_source.symlink_to(source)
    with pytest.raises(StrictJsonError, match="must not be a symlink"):
        copy_regular_file_snapshot(
            linked_source, tmp_path / "unsafe.bin", label="artifact"
        )


def test_snapshot_copy_enforces_its_streaming_byte_limit(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"12345")
    destination = tmp_path / "snapshot.bin"

    with pytest.raises(StrictJsonError, match="4-byte size limit"):
        copy_regular_file_snapshot(
            source,
            destination,
            label="artifact",
            max_bytes=4,
        )

    assert not destination.exists()

    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    copy_regular_file_snapshot(
        empty,
        destination,
        label="empty artifact",
        max_bytes=0,
    )
    assert destination.read_bytes() == b""


def test_json_object_snapshot_binds_exact_bytes_and_requires_an_object(
    tmp_path: Path,
) -> None:
    source = tmp_path / "object.json"
    exact = b'{"candidate":"subject","score":0.5}\n'
    source.write_bytes(exact)

    snapshot, payload = read_json_object_snapshot(source, label="candidate")

    assert snapshot == exact
    assert payload == {"candidate": "subject", "score": 0.5}
    assert load_json(source, label="candidate") == payload
    assert load_json_object(source, label="candidate") == payload
    assert sha256_prefixed(snapshot) == "sha256:" + hashlib.sha256(exact).hexdigest()

    source.write_text("[]\n", encoding="utf-8")
    with pytest.raises(StrictJsonError, match="JSON object"):
        read_json_object_snapshot(source, label="candidate")


def test_jsonl_snapshot_rejects_empty_blank_and_ambiguous_rows(
    tmp_path: Path,
) -> None:
    path = tmp_path / "records.jsonl"
    path.write_bytes(b'{"id":"one"}\n{"id":"two"}\n')

    exact, records = read_jsonl_snapshot(path, label="paired records")

    assert exact == path.read_bytes()
    assert records == [{"id": "one"}, {"id": "two"}]

    path.write_bytes(b"")
    with pytest.raises(StrictJsonError, match="no JSON records"):
        read_jsonl_snapshot(path, label="paired records")
    path.write_bytes(b'{"id":"one"}\n\n')
    with pytest.raises(StrictJsonError, match="blank row at line 2"):
        read_jsonl_snapshot(path, label="paired records")
    path.write_bytes(b'{"id":"one","id":"two"}\n')
    with pytest.raises(StrictJsonError, match="duplicate key"):
        read_jsonl_snapshot(path, label="paired records")


def test_regular_file_reader_rejects_named_pipe_without_opening_it(
    tmp_path: Path,
) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("named pipes are unavailable")
    fifo = tmp_path / "unsafe.fifo"
    os.mkfifo(fifo)

    with pytest.raises(StrictJsonError, match="regular file"):
        read_regular_file_bytes(fifo, label="input")


def _simulate_metadata_drift_after_open(monkeypatch: pytest.MonkeyPatch) -> None:
    real_fstat = strict_json.os.fstat
    calls = 0

    def drifting_fstat(descriptor: int) -> os.stat_result:
        nonlocal calls
        calls += 1
        file_stat = real_fstat(descriptor)
        if calls >= 2:
            values = list(file_stat)
            values[stat.ST_CTIME] = file_stat.st_ctime + 1
            return os.stat_result(values)
        return file_stat

    monkeypatch.setattr(strict_json.os, "fstat", drifting_fstat)


def test_regular_file_reader_rejects_metadata_drift_during_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "mutable.json"
    source.write_bytes(b'{"status":"observation"}\n')
    _simulate_metadata_drift_after_open(monkeypatch)

    with pytest.raises(StrictJsonError, match="changed while being read"):
        read_regular_file_bytes(source, label="observation")


def test_snapshot_copy_removes_partial_destination_when_source_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "mutable.bin"
    source.write_bytes(b"authenticated observation bytes")
    destination = tmp_path / "snapshot.bin"
    _simulate_metadata_drift_after_open(monkeypatch)

    with pytest.raises(StrictJsonError, match="changed while being copied"):
        copy_regular_file_snapshot(source, destination, label="observation")

    assert not destination.exists()


@pytest.mark.parametrize("fail_on", [1, 2], ids=["before-copy", "after-copy"])
def test_snapshot_stat_failure_removes_only_the_new_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_on: int
) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"source")
    destination = tmp_path / "snapshot.bin"
    if fail_on == 1:
        destination.write_bytes(b"other writer")

    real_fstat = os.fstat
    failure = OSError("source metadata unavailable")
    checks: list[int] = []

    def fail_check(descriptor: int) -> os.stat_result:
        checks.append(descriptor)
        if len(checks) == fail_on:
            raise failure
        return real_fstat(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(strict_json.os, "fstat", fail_check)
        with pytest.raises(
            StrictJsonError, match="source could not be copied safely"
        ) as exc:
            copy_regular_file_snapshot(source, destination, label="source")
    assert exc.value.__cause__ is failure
    with pytest.raises(OSError):
        real_fstat(checks[-1])
    if fail_on == 1:
        assert destination.read_bytes() == b"other writer"
    else:
        assert not destination.exists()


def test_regular_reader_rejects_open_and_initial_identity_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "input.json"
    source.write_bytes(b"{}")
    real_open = strict_json.os.open
    monkeypatch.setattr(
        strict_json.os,
        "open",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("denied")),
    )
    with pytest.raises(StrictJsonError, match="could not be opened safely"):
        read_regular_file_bytes(source, label="input")

    monkeypatch.setattr(strict_json.os, "open", real_open)
    real_fstat = strict_json.os.fstat

    def changed_fstat(descriptor: int) -> os.stat_result:
        file_stat = real_fstat(descriptor)
        values = list(file_stat)
        values[1] = file_stat.st_ino + 1
        return os.stat_result(values)

    monkeypatch.setattr(strict_json.os, "fstat", changed_fstat)
    with pytest.raises(StrictJsonError, match="changed while being opened"):
        read_regular_file_bytes(source, label="input")


def test_snapshot_copy_rejects_invalid_limit_open_failure_and_mode_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"bytes")
    destination = tmp_path / "destination.bin"
    for invalid_limit in (-1, True, 1.5):
        with pytest.raises(StrictJsonError, match="non-negative integer"):
            copy_regular_file_snapshot(
                source,
                destination,
                label="artifact",
                max_bytes=invalid_limit,  # type: ignore[arg-type]
            )

    real_open = strict_json.os.open
    monkeypatch.setattr(
        strict_json.os,
        "open",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("denied")),
    )
    with pytest.raises(StrictJsonError, match="could not be opened safely"):
        copy_regular_file_snapshot(source, destination, label="artifact")

    monkeypatch.setattr(strict_json.os, "open", real_open)
    monkeypatch.setattr(
        Path,
        "chmod",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("denied")),
    )
    with pytest.raises(StrictJsonError, match="mode could not be preserved"):
        copy_regular_file_snapshot(source, destination, label="artifact", mode=0o440)
    assert not destination.exists()


def test_snapshot_copy_rejects_nonregular_descriptor_and_stream_overrun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"12345")
    destination = tmp_path / "destination.bin"
    real_fstat = strict_json.os.fstat

    def nonregular_fstat(descriptor: int) -> os.stat_result:
        value = real_fstat(descriptor)
        fields = list(value)
        fields[0] = stat.S_IFDIR | 0o700
        return os.stat_result(fields)

    monkeypatch.setattr(strict_json.os, "fstat", nonregular_fstat)
    with pytest.raises(StrictJsonError, match="changed while being opened"):
        copy_regular_file_snapshot(source, destination, label="artifact")
    assert not destination.exists()

    monkeypatch.setattr(strict_json.os, "fstat", real_fstat)
    real_read = strict_json.os.read
    first_read = True

    def oversized_read(descriptor: int, size: int) -> bytes:
        nonlocal first_read
        chunk = real_read(descriptor, size)
        if first_read and chunk:
            first_read = False
            return chunk + b"6"
        return chunk

    monkeypatch.setattr(strict_json.os, "read", oversized_read)
    with pytest.raises(StrictJsonError, match="5-byte size limit"):
        copy_regular_file_snapshot(
            source,
            destination,
            label="artifact",
            max_bytes=5,
        )
    assert not destination.exists()


def test_snapshot_copy_removes_output_when_source_identity_drifts_after_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"authenticated")
    destination = tmp_path / "destination.bin"
    real_stat = strict_json._regular_file_stat
    calls = 0

    def drift_after_copy(path: Path, *, label: str) -> os.stat_result:
        nonlocal calls
        calls += 1
        value = real_stat(path, label=label)
        if calls != 2:
            return value
        fields = list(value)
        fields[9] = value.st_ctime + 1
        return os.stat_result(fields)

    monkeypatch.setattr(strict_json, "_regular_file_stat", drift_after_copy)

    with pytest.raises(StrictJsonError, match="changed while being copied"):
        copy_regular_file_snapshot(source, destination, label="artifact")
    assert not destination.exists()


def test_regular_reader_rejects_nonregular_open_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "input.json"
    source.write_bytes(b"{}")
    real_fstat = strict_json.os.fstat

    def nonregular_fstat(descriptor: int) -> os.stat_result:
        file_stat = real_fstat(descriptor)
        values = list(file_stat)
        values[0] = (file_stat.st_mode & ~0o170000) | 0o040000
        return os.stat_result(values)

    monkeypatch.setattr(strict_json.os, "fstat", nonregular_fstat)

    with pytest.raises(StrictJsonError, match="must be a regular file"):
        read_regular_file_bytes(source, label="input")


@pytest.mark.parametrize(
    ("size", "limit"), [(4, sys.maxsize), (8, 1024), (150_000, 2**24)]
)
def test_bounded_reader_sizes_first_read_to_file_and_preserves_extra_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int, limit: int
) -> None:
    payload = b"x" * size
    source = tmp_path / "input.json"
    source.write_bytes(payload[:4])
    requests = []

    class Reader(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            requests.append(size)
            return super().read(size)

    monkeypatch.setattr(strict_json.os, "fdopen", lambda *a, **kw: Reader(payload))
    assert read_regular_file_bytes(source, label="input", max_bytes=limit) == payload
    assert requests[0] == 5
    assert max(requests) <= 64 * 1024
    assert sum(requests) <= limit + 1


def test_small_file_with_large_limit_does_not_reserve_limit(tmp_path: Path) -> None:
    source = tmp_path / "input.json"
    source.write_bytes(b"1234")
    assert (
        read_regular_file_bytes(source, label="input", max_bytes=sys.maxsize) == b"1234"
    )


@pytest.mark.parametrize(
    ("grown", "message"),
    [(b"123456", "changed while being read"), (b"123456789", "8-byte size limit")],
)
def test_bounded_reader_distinguishes_changes_from_growth_past_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, grown: bytes, message: str
) -> None:
    source = tmp_path / "input.json"
    source.write_bytes(b"1234")
    real_fdopen = strict_json.os.fdopen

    def grow(descriptor: int, mode: str, *, closefd: bool):
        source.write_bytes(grown)
        return real_fdopen(descriptor, mode, closefd=closefd)

    monkeypatch.setattr(strict_json.os, "fdopen", grow)
    with pytest.raises(StrictJsonError, match=message):
        read_regular_file_bytes(source, label="input", max_bytes=8)


def test_regular_reader_enforces_bound_against_post_open_growth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "input.json"
    source.write_bytes(b"1234")
    real_fdopen = strict_json.os.fdopen

    class GrowingReader:
        def __init__(self, descriptor: int) -> None:
            self._handle = real_fdopen(descriptor, "rb", closefd=False)

        def __enter__(self) -> GrowingReader:
            self._handle.__enter__()
            return self

        def __exit__(self, *args: object) -> object:
            return self._handle.__exit__(*args)

        def read(self, _amount: int = -1) -> bytes:
            return b"12345"

    monkeypatch.setattr(
        strict_json.os,
        "fdopen",
        lambda descriptor, *_args, **_kwargs: GrowingReader(descriptor),
    )

    with pytest.raises(StrictJsonError, match="4-byte size limit"):
        read_regular_file_bytes(source, label="input", max_bytes=4)


def test_regular_reader_rejects_path_identity_change_after_descriptor_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "input.json"
    source.write_bytes(b"{}")
    real_stat = strict_json._regular_file_stat
    calls = 0

    def changed_final_identity(path: Path, *, label: str) -> os.stat_result:
        nonlocal calls
        calls += 1
        file_stat = real_stat(path, label=label)
        if calls >= 2:
            values = list(file_stat)
            values[1] = file_stat.st_ino + 1
            return os.stat_result(values)
        return file_stat

    monkeypatch.setattr(strict_json, "_regular_file_stat", changed_final_identity)

    with pytest.raises(StrictJsonError, match="changed while being read"):
        read_regular_file_bytes(source, label="input")
