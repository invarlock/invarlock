"""Private tasks must be published only after the full canonical stream lands."""

import asyncio
import errno
import os
import stat

import pytest

from invarlock.captured_contracts import atomic_write
from invarlock.workflows import collect, collection, ratings
from invarlock.workflows.contracts import encode, read
from tests.workflows.test_criterion_review import panel


def test_mask_streams_without_building_a_second_task(tmp_path, monkeypatch):
    path, trust, key, people = panel(tmp_path, mixed=True)
    work = tmp_path / "journal"
    for side in ("baseline", "subject"):
        collect(path, trust, key, work, side)
    original = collection.atomic_write
    files = []

    def observe(target, payload):
        assert not isinstance(payload, bytes)
        original(target, payload)
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
        task = read(target)
        assert target.read_bytes() == encode(task)
        files.append(task["reviewer"])

    monkeypatch.setattr(collection, "atomic_write", observe)
    assert collect(path, trust, key, work, "mask") == {"assignments": len(people)}
    assert set(files) == set(people)


def test_interrupted_task_never_appears_and_retry_preserves_existing(
    tmp_path, monkeypatch
):
    path, trust, key, people = panel(tmp_path)
    work = tmp_path / "journal"
    for side in ("baseline", "subject"):
        collect(path, trust, key, work, side)

    original = ratings.task_chunks

    def interrupted(task):
        if not list(tmp_path.glob("tasks-*.json")):
            yield from original(task)
            return
        yield b'{"partial":"' + b"p" * 65536
        assert len(list(tmp_path.glob("tasks-*.json"))) == 1
        raise OSError(errno.ENOSPC, "out of space")

    with monkeypatch.context() as patch:
        patch.setattr(ratings, "task_chunks", interrupted)
        with pytest.raises(OSError, match="out of space"):
            collect(path, trust, key, work, "mask")
    (existing,) = tmp_path.glob("tasks-*.json")
    assert not list(tmp_path.glob(".invarlock-write-*"))
    # An interruption after one reviewer is recoverable into a fresh directory.
    fresh = tmp_path / "retry"
    result = collect(path, trust, key, work, "mask", resources=fresh)
    assert result == {"assignments": len(people)}
    assert (fresh / existing.name).read_bytes() == existing.read_bytes()
    existing.write_bytes(b"incomplete prior file")
    with pytest.raises(FileExistsError):
        collect(path, trust, key, work, "mask")
    assert existing.read_bytes() == b"incomplete prior file"


@pytest.mark.parametrize("stream", [True, False])
def test_short_write_leaves_no_output(tmp_path, monkeypatch, stream):
    fdopen = os.fdopen

    class ShortOutput:
        def __init__(self, *args, **kwargs):
            self.stream = fdopen(*args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def flush(self):
            self.stream.flush()

        def write(self, chunk):
            return self.stream.write(chunk[:-1])

    monkeypatch.setattr(os, "fdopen", ShortOutput)
    with pytest.raises(OSError, match="short write"):
        payload = b"unfinished"
        atomic_write(tmp_path / "result", iter([payload]) if stream else payload)
    assert not list(tmp_path.iterdir())


def test_chunks_reach_staging_before_the_next_is_requested(tmp_path):
    destination = tmp_path / "assignment"
    block = b"v" * 1024**2

    def source():
        for _ in range(9):
            yield block
        assert not destination.exists()
        assert next(tmp_path.glob(".invarlock-write-*/payload")).stat().st_size
        yield b"\n"

    atomic_write(destination, source())
    assert destination.stat().st_size == 9 * len(block) + 1


def test_empty_or_truncated_stream_never_publishes(tmp_path, monkeypatch):
    target = tmp_path / "assignment"
    with pytest.raises(ValueError, match="empty output"):
        atomic_write(target, iter(()))
    sync = os.fsync

    def truncate(fd):
        if stat.S_ISREG(os.fstat(fd).st_mode):
            os.ftruncate(fd, 1)
        sync(fd)

    monkeypatch.setattr(os, "fsync", truncate)
    with pytest.raises(ValueError, match="size changed"):
        atomic_write(target, iter([b"abc", b"def"]))
    with pytest.raises(ValueError, match="size changed"):
        atomic_write(target, b"abcdef")
    assert not list(tmp_path.iterdir())


def test_cancelled_task_stream_discards_staging(tmp_path):
    def cancelled():
        yield b"partial"
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        atomic_write(tmp_path / "tasks", cancelled())
    assert not list(tmp_path.iterdir())
