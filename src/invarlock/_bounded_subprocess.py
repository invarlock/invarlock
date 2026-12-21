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
        deadline = time.monotonic() + timeout_seconds

        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise error_type(f"{timeout_label} timed out")
            events = selector.select(remaining)
            if not events:
                raise error_type(f"{timeout_label} timed out")
            for key, _mask in events:
                stream = cast(BinaryIO, key.fileobj)
                if key.data == "stdin":
                    try:
                        written = os.write(
                            stream.fileno(),
                            input_bytes[input_offset : input_offset + _IO_CHUNK_BYTES],
                        )
                    except BrokenPipeError:
                        close_selector_stream(selector, stream)
                        continue
                    input_offset += written
                    if input_offset == len(input_bytes):
                        close_selector_stream(selector, stream)
                    continue

                try:
                    chunk = os.read(stream.fileno(), _IO_CHUNK_BYTES)
                except BlockingIOError:
                    continue
                if not chunk:
                    close_selector_stream(selector, stream)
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
        with ExitStack() as cleanup:
            for final_stream in (process.stderr, process.stdout, process.stdin):
                if final_stream is not None and not final_stream.closed:
                    cleanup.callback(final_stream.close)
            if selector is not None:
                cleanup.callback(selector.close)
            if failed or terminate_after:
                terminate(process)
