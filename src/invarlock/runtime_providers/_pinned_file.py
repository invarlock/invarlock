"""Descriptor-backed files and run directories for native runtime providers."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Self

_IO_CHUNK_BYTES = 64 * 1024


def stat_identity(value: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def directory_identity(value: os.stat_result) -> tuple[int, int, int]:
    return (value.st_dev, value.st_ino, value.st_mode)


def _parent_entry_is_protected(
    parent: os.stat_result,
    entry: os.stat_result,
) -> bool:
    if parent.st_mode & 0o022 == 0:
        return True
    trusted_uids = {0, os.geteuid()}
    return (
        stat.S_ISDIR(parent.st_mode)
        and parent.st_mode & stat.S_ISVTX != 0
        and parent.st_uid in trusted_uids
        and entry.st_uid in trusted_uids
    )


@dataclass
class PinnedFile:
    """Hold the descriptor and its parent until the provider closes them."""

    error_type: ClassVar[type[RuntimeError]]
    executable_label: ClassVar[str]

    path: Path = field(repr=False)
    descriptor: int = field(repr=False)
    parent_descriptor: int = field(repr=False)
    basename: str
    initial_stat: os.stat_result = field(repr=False)
    sha256: str
    _closed: bool = field(default=False, init=False, repr=False)

    @classmethod
    def _hash_descriptor(cls, descriptor: int, expected_size: int) -> str:
        os.lseek(descriptor, 0, os.SEEK_SET)
        remaining = expected_size
        digest = hashlib.sha256()
        while remaining:
            chunk = os.read(descriptor, min(remaining, _IO_CHUNK_BYTES))
            if not chunk:
                raise cls.error_type("pinned file changed while being hashed")
            digest.update(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1):
            raise cls.error_type("pinned file grew while being hashed")
        return digest.hexdigest()

    @classmethod
    def _open_parent(
        cls, absolute: Path, *, require_secure_parents: bool
    ) -> tuple[int, os.stat_result | None]:
        """Transfer ownership of only the last directory descriptor to open()."""
        flags = (
            os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | os.O_DIRECTORY | os.O_NOFOLLOW
        )
        try:
            parent_descriptor = os.open(absolute.anchor, flags)
        except OSError as exc:
            raise cls.error_type("pinned file root cannot be opened") from exc
        try:
            parent_stat = (
                os.fstat(parent_descriptor) if require_secure_parents else None
            )
            for component in absolute.parts[1:-1]:
                try:
                    next_descriptor = os.open(
                        component, flags, dir_fd=parent_descriptor
                    )
                except OSError as exc:
                    raise cls.error_type(
                        "pinned file path contains a symlink or inaccessible directory"
                    ) from exc
                try:
                    if parent_stat is not None:
                        next_stat = os.fstat(next_descriptor)
                        if not _parent_entry_is_protected(parent_stat, next_stat):
                            raise cls.error_type(
                                "pinned file path has a group- or other-writable parent"
                            )
                        parent_stat = next_stat
                except BaseException:
                    os.close(next_descriptor)
                    raise
                previous_descriptor = parent_descriptor
                parent_descriptor = next_descriptor
                os.close(previous_descriptor)
            return parent_descriptor, parent_stat
        except BaseException:
            os.close(parent_descriptor)
            raise

    @classmethod
    def open(
        cls,
        path: str | os.PathLike[str],
        *,
        expected_sha256: str | None,
        require_executable: bool,
        require_secure_parents: bool = False,
        max_bytes: int | None = None,
    ) -> Self:
        if os.name != "posix" or not hasattr(os, "O_NOFOLLOW"):
            raise cls.error_type(
                "secure pinned-file execution requires POSIX nofollow support"
            )
        try:
            absolute = Path(os.path.abspath(os.fspath(path)))
        except (TypeError, ValueError, OSError) as exc:
            raise cls.error_type("pinned file path is invalid") from exc
        parent_descriptor, parent_stat = cls._open_parent(
            absolute, require_secure_parents=require_secure_parents
        )
        try:
            try:
                named = os.stat(
                    absolute.name,
                    dir_fd=parent_descriptor,
                    follow_symlinks=False,
                )
                if parent_stat is not None and not _parent_entry_is_protected(
                    parent_stat, named
                ):
                    raise cls.error_type(
                        "pinned file path has a group- or other-writable parent"
                    )
                descriptor = os.open(
                    absolute.name,
                    os.O_RDONLY
                    | getattr(os, "O_CLOEXEC", 0)
                    | os.O_NOFOLLOW
                    | getattr(os, "O_NONBLOCK", 0),
                    dir_fd=parent_descriptor,
                )
            except OSError as exc:
                raise cls.error_type(
                    "pinned file cannot be opened without following symlinks"
                ) from exc
            try:
                opened = os.fstat(descriptor)
                if not stat.S_ISREG(opened.st_mode) or stat_identity(
                    named
                ) != stat_identity(opened):
                    raise cls.error_type("pinned file changed while being opened")
                if max_bytes is not None and opened.st_size > max_bytes:
                    raise cls.error_type(
                        "pinned file exceeds the configured size bound"
                    )
                if require_executable and opened.st_mode & 0o111 == 0:
                    raise cls.error_type(
                        f"pinned {cls.executable_label} is not executable"
                    )
                observed_sha256 = cls._hash_descriptor(descriptor, opened.st_size)
                if expected_sha256 is not None and observed_sha256 != expected_sha256:
                    raise cls.error_type("pinned file digest does not match")
                return cls(
                    path=absolute,
                    descriptor=descriptor,
                    parent_descriptor=parent_descriptor,
                    basename=absolute.name,
                    initial_stat=opened,
                    sha256=observed_sha256,
                )
            except BaseException:
                os.close(descriptor)
                raise
        except BaseException:
            os.close(parent_descriptor)
            raise

    def _require_open(self) -> None:
        if self._closed:
            raise self.error_type("pinned file is closed")

    def recheck(self) -> None:
        self._require_open()
        expected = stat_identity(self.initial_stat)
        try:
            opened = os.fstat(self.descriptor)
            named = os.stat(
                self.basename,
                dir_fd=self.parent_descriptor,
                follow_symlinks=False,
            )
        except OSError as exc:
            raise self.error_type("pinned file became unavailable") from exc
        if stat_identity(opened) != expected or stat_identity(named) != expected:
            raise self.error_type("pinned file identity changed")
        if self._hash_descriptor(self.descriptor, opened.st_size) != self.sha256:
            raise self.error_type("pinned file digest changed")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            os.close(self.descriptor)
        finally:
            os.close(self.parent_descriptor)


@dataclass
class PinnedRunDirectory:
    """Bind a private workspace to its descriptor until provider-specific cleanup."""

    error_type: ClassVar[type[RuntimeError]]

    path: Path = field(repr=False)
    descriptor: int = field(repr=False)
    initial_stat: os.stat_result = field(repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    @classmethod
    def _open(cls, path: Path) -> Self:
        path.chmod(0o700)
        flags = (
            os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | os.O_DIRECTORY | os.O_NOFOLLOW
        )
        try:
            descriptor = os.open(path, flags)
        except OSError:
            shutil.rmtree(path, ignore_errors=True)
            raise
        try:
            initial_stat = os.fstat(descriptor)
        except OSError:
            os.close(descriptor)
            shutil.rmtree(path, ignore_errors=True)
            raise
        return cls(path=path, descriptor=descriptor, initial_stat=initial_stat)

    def recheck(self) -> None:
        if self._closed:
            raise self.error_type("isolated runtime directory is closed")
        try:
            opened = os.fstat(self.descriptor)
            named = self.path.lstat()
        except OSError as exc:
            raise self.error_type(
                "isolated runtime directory became unavailable"
            ) from exc
        expected = directory_identity(self.initial_stat)
        if (
            not stat.S_ISDIR(opened.st_mode)
            or directory_identity(opened) != expected
            or directory_identity(named) != expected
        ):
            raise self.error_type("isolated runtime directory changed")
