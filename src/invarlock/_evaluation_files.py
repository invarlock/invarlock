"""Root-confined input reads and output directory checks for evaluation requests."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from invarlock._evaluation_results import EvaluationTransactionError
from invarlock.core.evaluation_request import EvaluationRequest

_MAX_REQUEST_INPUT_BYTES = 64 * 1024 * 1024
_DIRECTORY_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
)
_FILE_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
)


@dataclass
class _OutputParentAnchor:
    descriptor: int
    device: int
    inode: int
    destination_name: str

    def close(self) -> None:
        os.close(self.descriptor)


def _root_relative_parts(root: Path, path: Path, *, label: str) -> tuple[str, ...]:
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise EvaluationTransactionError(f"{label} escapes the request root") from exc
    if not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
        raise EvaluationTransactionError(f"{label} is not a safe request reference")
    return relative.parts


def _close_traversal(root_fd: int, current_fd: int) -> None:
    try:
        if current_fd != root_fd:
            os.close(current_fd)
    finally:
        os.close(root_fd)


def _file_identity(value: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _read_request_file(
    root: Path,
    path: Path,
    *,
    label: str,
    max_bytes: int = _MAX_REQUEST_INPUT_BYTES,
) -> bytes:
    """Repeat root-confined no-follow traversal at the exact read boundary."""

    parts = _root_relative_parts(root, path, label=label)
    root_fd = os.open(root, _DIRECTORY_FLAGS)
    current_fd = root_fd
    try:
        for index, component in enumerate(parts):
            final = index == len(parts) - 1
            try:
                child_fd = os.open(
                    component,
                    _FILE_FLAGS if final else _DIRECTORY_FLAGS,
                    dir_fd=current_fd,
                )
            except OSError as exc:
                raise EvaluationTransactionError(
                    f"{label} could not be opened without following links"
                ) from exc
            previous_descriptor = current_fd
            current_fd = child_fd
            if previous_descriptor != root_fd:
                os.close(previous_descriptor)
        opened = os.fstat(current_fd)
        if not stat.S_ISREG(opened.st_mode):
            raise EvaluationTransactionError(f"{label} must be a regular file")
        if opened.st_size > max_bytes:
            raise EvaluationTransactionError(
                f"{label} exceeds the {max_bytes}-byte size limit"
            )
        chunks: list[bytes] = []
        remaining = max_bytes + 1
        while remaining > 0:
            chunk = os.read(current_fd, min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        payload = b"".join(chunks)
        if len(payload) > max_bytes:
            raise EvaluationTransactionError(
                f"{label} exceeds the {max_bytes}-byte size limit"
            )
        after = os.fstat(current_fd)
        if _file_identity(opened) != _file_identity(after):
            raise EvaluationTransactionError(f"{label} changed while being read")
        return payload
    finally:
        _close_traversal(root_fd, current_fd)


def _validate_output_destination(request: EvaluationRequest) -> None:
    """Check that publication can begin without creating any output component."""

    destination = request.output.evidence
    if os.path.lexists(destination):
        raise EvaluationTransactionError("output.evidence already exists")
    candidate = destination.parent
    while not candidate.exists():
        if candidate == request.root or candidate.parent == candidate:
            break
        candidate = candidate.parent
    if candidate.is_symlink() or not candidate.is_dir():
        raise EvaluationTransactionError(
            "output.evidence parent is not a real directory"
        )
    try:
        candidate.relative_to(request.root)
    except ValueError as exc:
        raise EvaluationTransactionError(
            "output.evidence parent escapes the request root"
        ) from exc
    if not os.access(candidate, os.W_OK | os.X_OK):
        raise EvaluationTransactionError(
            "output.evidence parent is not writable by the caller"
        )


def _open_output_component(parent_fd: int, name: str) -> int:
    try:
        return os.open(name, _DIRECTORY_FLAGS, dir_fd=parent_fd)
    except FileNotFoundError:
        try:
            os.mkdir(name, mode=0o755, dir_fd=parent_fd)
            return os.open(name, _DIRECTORY_FLAGS, dir_fd=parent_fd)
        except OSError as exc:
            raise EvaluationTransactionError(
                "output.evidence parent could not be created safely"
            ) from exc
    except OSError as exc:
        raise EvaluationTransactionError(
            "output.evidence parent traverses an unsafe component"
        ) from exc


@contextmanager
def _output_parent(root: Path, components: tuple[str, ...]) -> Iterator[int]:
    """Create missing parents and lend the final directory descriptor to the caller."""
    root_fd = os.open(root, _DIRECTORY_FLAGS)
    current_fd = root_fd
    try:
        for name in components:
            previous = current_fd
            current_fd = _open_output_component(previous, name)
            if previous != root_fd:
                os.close(previous)
        yield current_fd
    finally:
        _close_traversal(root_fd, current_fd)


def _revalidate_output_parent(
    anchor: _OutputParentAnchor,
    destination: Path,
    *,
    published: bool,
) -> None:
    """Fail closed if publication changed or escaped the anchored parent."""

    try:
        pathname_fd = os.open(destination.parent, _DIRECTORY_FLAGS)
    except OSError as exc:
        raise EvaluationTransactionError(
            "output.evidence parent changed during publication"
        ) from exc
    try:
        pathname_stat = os.fstat(pathname_fd)
    finally:
        os.close(pathname_fd)
    if (pathname_stat.st_dev, pathname_stat.st_ino) != (anchor.device, anchor.inode):
        raise EvaluationTransactionError(
            "output.evidence parent changed during publication"
        )
    try:
        entry_stat = os.stat(
            anchor.destination_name,
            dir_fd=anchor.descriptor,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        if published:
            raise EvaluationTransactionError(
                "evidence was not published beneath the anchored output parent"
            ) from None
        return
    if not published:
        raise EvaluationTransactionError("output.evidence already exists")
    if not stat.S_ISDIR(entry_stat.st_mode):
        raise EvaluationTransactionError(
            "published evidence is not a directory beneath the anchored parent"
        )
    try:
        pathname_entry = destination.lstat()
    except OSError as exc:
        raise EvaluationTransactionError(
            "published evidence path changed during publication"
        ) from exc
    if (pathname_entry.st_dev, pathname_entry.st_ino) != (
        entry_stat.st_dev,
        entry_stat.st_ino,
    ):
        raise EvaluationTransactionError(
            "published evidence escaped the anchored output parent"
        )
