"""Recipient-side artifact hashing and file replacement boundaries."""

from __future__ import annotations

import hashlib
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

import invarlock.acceptance_attestation as target
from invarlock.acceptance_attestation import AcceptanceAttestationError


def test_subject_file_hashing_rejects_unsafe_paths_and_detects_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"artifact")
    expected = "sha256:" + hashlib.sha256(b"artifact").hexdigest()
    assert target._artifact_path_digest(artifact, digest_kind="file_sha256") == expected

    symlink = tmp_path / "link.gguf"
    symlink.symlink_to(artifact)
    with pytest.raises(AcceptanceAttestationError, match="symlink"):
        target._file_sha256(symlink)
    with pytest.raises(AcceptanceAttestationError, match="regular file"):
        target._file_sha256(tmp_path)
    with pytest.raises(AcceptanceAttestationError, match="read safely"):
        target._file_sha256(tmp_path / "missing")

    before = artifact.stat()
    changed = SimpleNamespace(
        st_dev=before.st_dev,
        st_ino=before.st_ino,
        st_mode=before.st_mode,
        st_size=before.st_size,
        st_mtime_ns=before.st_mtime_ns + 1,
        st_ctime_ns=before.st_ctime_ns,
    )
    real_fstat = target.os.fstat
    monkeypatch.setattr(
        target.os,
        "fstat",
        lambda fd: changed if stat.S_ISREG(real_fstat(fd).st_mode) else real_fstat(fd),
    )
    with pytest.raises(AcceptanceAttestationError, match="changed"):
        target._file_sha256(artifact)


def test_subject_file_hashing_rejects_fifo_replacement_without_blocking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not hasattr(target.os, "mkfifo") or not hasattr(target.os, "O_NONBLOCK"):
        pytest.skip("nonblocking named pipes are unavailable")
    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"artifact")
    real_open = target.os.open

    def replace_with_fifo(path: str, flags: int, *, dir_fd: int | None = None) -> int:
        if path == artifact.name:
            assert dir_fd is not None
            assert flags & target.os.O_NONBLOCK
            assert flags & target.os.O_NOFOLLOW
            artifact.unlink()
            target.os.mkfifo(artifact)
        return real_open(path, flags, dir_fd=dir_fd)

    monkeypatch.setattr(target.os, "open", replace_with_fifo)
    with pytest.raises(AcceptanceAttestationError, match="changed"):
        target._file_sha256(artifact)
