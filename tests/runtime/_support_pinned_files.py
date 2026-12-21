"""Exercise descriptor ownership through each provider's pinned file class."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from invarlock.runtime_providers._pinned_file import PinnedFile


def assert_hash_rejects_size_drift(
    tmp_path: Path, pinned_file: type[PinnedFile], error: type[RuntimeError]
) -> None:
    candidate = tmp_path / "payload"
    candidate.write_bytes(b"abc")
    descriptor = os.open(candidate, os.O_RDONLY)
    try:
        with pytest.raises(error, match="changed"):
            pinned_file._hash_descriptor(descriptor, 4)  # noqa: SLF001
        with pytest.raises(error, match="grew"):
            pinned_file._hash_descriptor(descriptor, 2)  # noqa: SLF001
    finally:
        os.close(descriptor)


def assert_pinned_file_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pinned_file: type[PinnedFile],
    failure: str,
) -> None:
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
                patch.setattr(pinned_file, "_hash_descriptor", interrupt_hash)
            expected = KeyboardInterrupt if failure == "hash_interrupt" else OSError
            with pytest.raises(expected):
                pinned = pinned_file.open(
                    source, expected_sha256=None, require_executable=False
                )
                armed = True
                pinned.close()
        assert not active, f"leaked descriptors {active}"
    finally:
        for descriptor in active:
            original_close(descriptor)
