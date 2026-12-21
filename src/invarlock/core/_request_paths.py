"""Validate request-relative paths without following symlinks."""

from __future__ import annotations

import errno
import os
import re
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Literal

from ._request_document import EvaluationRequestError

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_DIRECTORY_OPEN_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
)
_FILE_OPEN_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
)


def _reference_parts(reference: str, *, label: str) -> tuple[str, ...]:
    if (
        not reference
        or reference.startswith(("/", "~", "\\"))
        or _WINDOWS_DRIVE_RE.match(reference) is not None
        or "://" in reference
        or "\\" in reference
        or any(ord(character) < 32 or ord(character) == 127 for character in reference)
    ):
        raise EvaluationRequestError(f"{label} must be a safe relative reference")
    parts = PurePosixPath(reference).parts
    if (
        not parts
        or any(part in {"", ".", ".."} for part in parts)
        or "//" in reference
        or reference.endswith("/")
    ):
        raise EvaluationRequestError(f"{label} must be a safe relative reference")
    return tuple(parts)


def _is_symlink_at(parent_fd: int, name: str) -> bool:
    try:
        return stat.S_ISLNK(
            os.stat(name, dir_fd=parent_fd, follow_symlinks=False).st_mode
        )
    except OSError:
        return False


def _unsafe_component_error(
    *, label: str, parent_fd: int, component: str, exc: OSError
) -> EvaluationRequestError:
    if exc.errno == errno.ELOOP or _is_symlink_at(parent_fd, component):
        return EvaluationRequestError(f"{label} traverses a symlink")
    return EvaluationRequestError(f"{label} is not a root-confined regular path: {exc}")


@contextmanager
def _open_reference(
    root: Path, parts: tuple[str, ...], *, label: str, output_parent: bool
) -> Iterator[int | None]:
    """Yield the input or its output parent, allowing missing output ancestors."""
    root_fd = os.open(root, _DIRECTORY_OPEN_FLAGS)
    current_fd = root_fd
    try:
        for index, component in enumerate(parts):
            leaf = not output_parent and index == len(parts) - 1
            flags = _FILE_OPEN_FLAGS if leaf else _DIRECTORY_OPEN_FLAGS
            try:
                child_fd = os.open(component, flags, dir_fd=current_fd)
            except OSError as exc:
                if output_parent and isinstance(exc, FileNotFoundError):
                    yield None
                    return
                raise _unsafe_component_error(
                    label=label,
                    parent_fd=current_fd,
                    component=component,
                    exc=exc,
                ) from exc
            # Own the new descriptor even if retiring its parent fails.
            previous_descriptor = current_fd
            current_fd = child_fd
            if previous_descriptor != root_fd:
                os.close(previous_descriptor)
        yield current_fd
    finally:
        try:
            if current_fd != root_fd:
                os.close(current_fd)
        finally:
            os.close(root_fd)


def _resolve_existing_reference(
    root: Path,
    reference: str,
    *,
    label: str,
    expected: Literal["file", "artifact"],
) -> Path:
    parts = _reference_parts(reference, label=label)
    with _open_reference(root, parts, label=label, output_parent=False) as current_fd:
        assert current_fd is not None
        mode = os.fstat(current_fd).st_mode
        if expected == "file" and not stat.S_ISREG(mode):
            raise EvaluationRequestError(f"{label} must reference a regular file")
        if expected == "artifact" and not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise EvaluationRequestError(
                f"{label} must reference a regular file or directory"
            )
    return root.joinpath(*parts)


def _resolve_output_reference(root: Path, reference: str, *, label: str) -> Path:
    parts = _reference_parts(reference, label=label)
    with _open_reference(
        root, parts[:-1], label=label, output_parent=True
    ) as current_fd:
        if current_fd is None:
            return root.joinpath(*parts)
        destination = parts[-1]
        try:
            os.stat(destination, dir_fd=current_fd, follow_symlinks=False)
        except FileNotFoundError:
            return root.joinpath(*parts)
        except OSError as exc:
            raise EvaluationRequestError(f"{label} cannot be inspected: {exc}") from exc
        raise EvaluationRequestError(f"{label} already exists")
