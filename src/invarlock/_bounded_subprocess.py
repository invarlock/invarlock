"""Shared bounded subprocess communication for native runtime providers."""

from __future__ import annotations

import os
import selectors
import signal
import subprocess
import time
from collections.abc import Callable
from contextlib import ExitStack
from typing import BinaryIO, cast

_IO_CHUNK_BYTES = 64 * 1024


def kill_process_group(process: subprocess.Popen[bytes]) -> None:
    """Stop all remaining children and reap the group leader."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=2)


def close_selector_stream(
    selector: selectors.BaseSelector,
    stream: BinaryIO,
) -> None:
    """Unregister and close one nonblocking subprocess stream."""

    try:
        selector.unregister(stream)
    except (KeyError, ValueError):
        pass
    stream.close()


def _write_stdin(
    selector: selectors.BaseSelector, stream: BinaryIO, data: bytes, offset: int
) -> int:
    """Keep stdin open after a partial write unless the child has stopped reading."""
    try:
        written = os.write(stream.fileno(), data[offset : offset + _IO_CHUNK_BYTES])
    except BrokenPipeError:
        pass
    else:
        offset += written
        if offset != len(data):
            return offset
    close_selector_stream(selector, stream)
    return offset


def _read_output(selector: selectors.BaseSelector, stream: BinaryIO) -> bytes | None:
    """Keep the pipe registered if a read would block and close it at EOF."""
    try:
        chunk = os.read(stream.fileno(), _IO_CHUNK_BYTES)
    except BlockingIOError:
        return None
    if not chunk:
        close_selector_stream(selector, stream)
    return chunk


def _register_pipes(
    selector: selectors.BaseSelector,
    process: subprocess.Popen[bytes],
    input_bytes: bytes,
) -> None:
    """Configure the nonblocking pipes after checking the required endpoints."""
    assert process.stdout is not None
    assert process.stderr is not None
    if not input_bytes and process.stdin is not None:
        process.stdin.close()
    streams = tuple(
        stream
        for stream in (process.stdin, process.stdout, process.stderr)
        if stream is not None and not stream.closed
    )
    for stream in streams:
        os.set_blocking(stream.fileno(), False)
    if input_bytes:
        assert process.stdin is not None
        selector.register(process.stdin, selectors.EVENT_WRITE, "stdin")
    selector.register(process.stdout, selectors.EVENT_READ, "stdout")
    selector.register(process.stderr, selectors.EVENT_READ, "stderr")


def _close_pipes(
    selector: selectors.BaseSelector | None,
    process: subprocess.Popen[bytes],
    terminate: Callable[[subprocess.Popen[bytes]], None] | None,
) -> None:
    """Attempt every close, even if termination or another close fails."""
    with ExitStack() as cleanup:
        for final_stream in (process.stderr, process.stdout, process.stdin):
            if final_stream is not None and not final_stream.closed:
                cleanup.callback(final_stream.close)
        if selector is not None:
            cleanup.callback(selector.close)
        if terminate is not None:
            terminate(process)


def communicate_bounded(
    process: subprocess.Popen[bytes],
    *,
    input_bytes: bytes,
    timeout_seconds: int,
    stdout_limit: int,
    stderr_limit: int,
    stdout_destination: BinaryIO | None = None,
    error_type: type[Exception],
    timeout_label: str,
    output_label: str,
    pipes_message: str,
    terminate: Callable[[subprocess.Popen[bytes]], None],
    terminate_after: bool = False,
) -> tuple[int, bytes, bytes]:
    """Exchange bytes with a subprocess under time and output bounds."""

    selector: selectors.BaseSelector | None = None
    failed = True
    try:
        if (
            (input_bytes and process.stdin is None)
            or process.stdout is None
            or process.stderr is None
        ):
            raise error_type(pipes_message)

        selector = selectors.DefaultSelector()
        stdout = bytearray()
        stdout_size = 0
        stderr = bytearray()
        input_offset = 0
        _register_pipes(selector, process, input_bytes)
        deadline = time.monotonic() + timeout_seconds

        while selector.get_map():
            remaining = deadline - time.monotonic()
            events = () if remaining <= 0 else selector.select(remaining)
            if not events:
                raise error_type(f"{timeout_label} timed out")
            for key, _mask in events:
                stream = cast(BinaryIO, key.fileobj)
                if key.data == "stdin":
                    input_offset = _write_stdin(
                        selector, stream, input_bytes, input_offset
                    )
                    continue

                chunk = _read_output(selector, stream)
                if not chunk:
                    continue
                if key.data == "stderr":
                    if len(stderr) + len(chunk) > stderr_limit:
                        raise error_type(f"{output_label} stderr limit exceeded")
                    stderr.extend(chunk)
                    continue

                # A write to the caller's stream cannot be rolled back.
                stdout_size += len(chunk)
                if stdout_size > stdout_limit:
                    raise error_type(f"{output_label} stdout limit exceeded")
                if stdout_destination is None:
                    stdout.extend(chunk)
                else:
                    stdout_destination.write(chunk)

        try:
            status = process.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired as exc:
            raise error_type(f"{timeout_label} timed out") from exc
        if stdout_destination is not None:
            stdout_destination.flush()
        failed = False
        return status, bytes(stdout), bytes(stderr)
    finally:
        _close_pipes(
            selector, process, terminate if failed or terminate_after else None
        )
