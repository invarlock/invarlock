"""Offline transports and paired inputs for compatible judge services."""

from __future__ import annotations

import gzip
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from invarlock.judge_measurements.contracts import canonical_payload
from invarlock.judge_measurements.openai_compatible import (
    OpenAICompatibleJudgeOptions,
    collect_openai_compatible,
)
from tests.judge_measurements._support_workflow import (
    configuration,
    stage,
)


def _inputs(tmp_path: Path) -> tuple[dict[str, Any], ...]:
    request = stage(tmp_path, "v3")
    return tuple(
        json.loads(request.inputs[name].read_bytes())
        for name in ("plan", "collection", "baseline_run", "subject_run")
    )


def _success_payload(**updates: Any) -> bytes:
    value = {
        "id": "response-1",
        "model": "test/judge",
        "system_fingerprint": "fp-1",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": '{"rating":"correct"}',
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 4},
    }
    value.update(updates)
    return canonical_payload(value)


def _install_transport(
    monkeypatch: pytest.MonkeyPatch,
    *,
    status: int = 200,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    error: BaseException | None = None,
) -> list[bytes]:
    from invarlock.judge_measurements import openai_compatible

    calls: list[bytes] = []
    payload = _success_payload() if body is None else body
    response_headers = {"content-type": "application/json", **(headers or {})}

    class Stream:
        async def __aenter__(self):
            if error is not None:
                raise error

            async def chunks(chunk_size: int):
                assert chunk_size == 64 * 1024
                served = payload
                try:
                    decoded = json.loads(payload)
                except (UnicodeError, ValueError):
                    pass
                else:
                    if decoded.get("id") == "response-1":
                        decoded["id"] = f"response-{len(calls)}"
                        served = canonical_payload(decoded)
                yield served

            return SimpleNamespace(
                status_code=status,
                headers=response_headers,
                aiter_raw=chunks,
            )

        async def __aexit__(self, *_: object) -> bool:
            return False

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_: object) -> bool:
            return False

        def stream(self, method: str, path: str, *, content: bytes):
            assert (method, path) == ("POST", "chat/completions")
            calls.append(content)
            return Stream()

    def client(config: dict[str, Any], request_headers: dict[str, str]):
        assert request_headers["accept-encoding"] == "identity"
        return Client()

    monkeypatch.setattr(openai_compatible, "_client", client)
    monkeypatch.setenv("INVARLOCK_ALLOW_JUDGE_NETWORK", "1")
    return calls


def _checkpoint_options(directory: Path) -> OpenAICompatibleJudgeOptions:
    return OpenAICompatibleJudgeOptions(checkpoint_directory=directory)


def _collect_runs(plan, collection, baseline, subject, **kwargs):
    return collect_openai_compatible(
        plan,
        configuration=collection,
        baseline_run=baseline,
        subject_run=subject,
        **kwargs,
    )


def _collect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **transport: Any,
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...], list[bytes]]:
    inputs = _inputs(tmp_path)
    calls = _install_transport(monkeypatch, **transport)
    result = _collect_runs(
        *inputs, options=_checkpoint_options(tmp_path / "checkpoint")
    )
    return result, inputs, calls


class _LoopbackHandler(BaseHTTPRequestHandler):
    mode = "valid"
    release_response: threading.Event

    def log_message(self, *_: object) -> None:
        return None

    def do_POST(self) -> None:  # noqa: N802 - stdlib callback name
        if self.mode == "redirect":
            self.send_response(307)
            self.send_header("Location", "/v1/elsewhere")
            self.end_headers()
            return
        if self.mode == "hang":
            self.send_response(200)
            self.end_headers()
            self.wfile.flush()
            # Keep the body pending until the client finishes. Closing on a
            # timer can race a delayed event loop and produce a read error.
            self.release_response.wait(timeout=5)
            return
        body = _success_payload()
        if self.mode == "compressed":
            body = gzip.compress(body)
            self.send_response(200)
            self.send_header("Content-Encoding", "gzip")
        else:
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextmanager
def loopback_endpoint(mode):
    class Handler(_LoopbackHandler):
        release_response = threading.Event()

    Handler.mode = mode
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    except PermissionError:
        pytest.skip("the current sandbox forbids loopback socket binding")
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    try:
        config = configuration()
        config["base_url"] = f"http://127.0.0.1:{server.server_port}/v1/"
        yield config
    finally:
        Handler.release_response.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)
