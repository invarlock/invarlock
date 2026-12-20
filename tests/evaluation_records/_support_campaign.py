"""Evaluator campaign plans and exchanges."""

from __future__ import annotations

import importlib.util
import json
import socket
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[2] / "examples/integrations/evaluator-live"


@pytest.fixture
def modules():
    loaded = {}
    saved = {key: sys.modules.get(key) for key in ("common", "bindings")}
    try:
        for name in ("common", "bindings", "capture", "prepare"):
            spec = importlib.util.spec_from_file_location(
                f"campaign_test_{name}", HERE / f"{name}.py"
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            loaded[name] = module
            if name in saved:
                sys.modules[name] = module
        yield SimpleNamespace(**loaded)
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


def planned():
    return [
        {
            "id": "case-1",
            "input": "Original question",
            "expected": " Answer",
            "metadata": {"slice": "test"},
        }
    ]


@pytest.fixture
def exchange():
    if not hasattr(socket, "AF_UNIX"):
        pytest.skip("platform does not support Unix-domain transport")

    @contextmanager
    def start(respond):
        with tempfile.TemporaryDirectory(prefix="campaign-wire-") as directory:
            path = Path(directory) / "worker.sock"
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            listener.bind(str(path))
            listener.listen(1)
            listener.settimeout(5)
            requests, errors = [], []

            def serve():
                try:
                    with listener.accept()[0] as channel:
                        channel.settimeout(5)
                        with channel.makefile("rb") as stream:
                            request = json.loads(stream.readline(65536))
                        requests.append(request)
                        channel.sendall(respond(request))
                except Exception as exc:
                    errors.append(exc)

            thread = threading.Thread(target=serve, daemon=True)
            thread.start()
            try:
                yield path, requests
            finally:
                thread.join(timeout=6)
                listener.close()
                assert not thread.is_alive(), "test transport did not terminate"
                assert errors == []

    return start
