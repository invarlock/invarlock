"""A synchronized completion burst through the offline worker's real pipes."""

import subprocess
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invarlock.runtime_providers import vllm_offline
from invarlock.runtime_providers.vllm_steps import Stepper
from invarlock.workflows.continuous import Controls, run
from invarlock.workflows.contracts import digest
from invarlock.workflows.providers import DockerWorker
from invarlock.workflows.sessions import Session

_SIZE = 32 * 1024


def _answer(i):
    suffix = f"✓{i}"
    return "\0" * (_SIZE - len(suffix.encode())) + suffix


class _Burst:
    def __init__(self):
        self.pending = {}

    def add_request(self, key, prompt, params):
        self.pending[key] = prompt["prompt_token_ids"]

    def abort_request(self, keys):
        for key in keys:
            del self.pending[key]

    def has_unfinished_requests(self):
        return bool(self.pending)

    def step(self):
        while self.pending:
            key, ids = self.pending.popitem()
            choice = SimpleNamespace(
                text=_answer(ids[0]), token_ids=[ids[0]], finish_reason="stop"
            )
            yield SimpleNamespace(
                request_id=key, prompt_token_ids=ids, outputs=[choice], finished=True
            )


class _Simulated(vllm_offline.OfflineEngine):
    def __init__(self, model, *, tokenize_only):
        self.model = model
        self.receipt = {"simulated": True}
        self.stepper = Stepper(_Burst(), model, None)

    def render(self, messages):
        return [int(messages[0]["content"])]

    def close(self):
        self.stepper.close()


@contextmanager
def _pipe(model, *, preflight=False):
    client = object.__new__(DockerWorker)
    client._wide_ticks = model["batch_size"] > 64
    client.timeout = 15
    with subprocess.Popen(
        [sys.executable, "-IB", __file__],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    ) as process:
        client.process = process
        try:
            expected = {"simulated": True}
            if client._wide_ticks:
                expected = {"tick_transport": "base64-v1", "receipt": expected}
            assert client.exchange({"model": model, "preflight": preflight}) == expected
            yield client
        finally:
            try:
                process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise
        assert process.returncode == 0


def _model(width):
    return {
        "provider": "vllm_offline",
        "settings": {
            "scheduler": "continuous-v1",
            "cache": False,
            "token_evidence": "sha256-v1",
            "stop_ids": [],
        },
        "batch_size": width,
        "batch_tokens": width * 64,
        "output": 32,
        "context": 64,
    }


def _run(client, model, width):
    limits = {"seconds": 60, "bytes": _SIZE, "generated": 32}
    sessions = (
        Session(
            str(i),
            {"tools": {}, "initial": {}},
            [{"role": "user", "content": str(i)}],
            limits,
            model,
            role="subject",
        )
        for i in range(width)
    )
    controls = Controls(None, "", "subject", set())
    completed = []
    stats = run(
        client, model, sessions, controls, lambda s: None, completed.append, limits
    )
    return stats, completed


@pytest.mark.parametrize("width", [64, 65])
def test_preflight_startup_on_real_pipe(width):
    with _pipe(_model(width), preflight=True):
        pass


@pytest.mark.parametrize("preflight", [True, False])
def test_wide_startup_requires_transport_before_using_receipt(
    monkeypatch, tmp_path, preflight
):
    model = _model(65)
    model["settings"]["image"] = "simulated"
    receipt = {"simulated": True}
    wrapped = {"tick_transport": "base64-v1", "receipt": receipt}
    exchange, check, close = Mock(), Mock(), Mock()
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: object())
    monkeypatch.setattr(DockerWorker, "exchange", exchange)
    monkeypatch.setattr(DockerWorker, "close", close)
    monkeypatch.setattr(sys.modules[DockerWorker.__module__], "receipt_check", check)
    for startup in (
        receipt,
        {**wrapped, "tick_transport": "other"},
        {**wrapped, "extra": 1},
        {**wrapped, "receipt": None},
        {"tick_transport": "base64-v1"},
    ):
        exchange.return_value = startup
        with pytest.raises(ValueError, match="transport"):
            DockerWorker(model, tmp_path, preflight, 15)
        close.assert_called_once_with(force=True)
        close.reset_mock()
    check.assert_not_called()
    exchange.return_value = wrapped
    client = DockerWorker(model, tmp_path, preflight, 15)
    exchange.assert_called_with({"model": model, "preflight": preflight})
    check.assert_called_once_with(model, receipt, preflight=preflight)
    assert client.receipt == receipt


@pytest.mark.parametrize("width", [64, 256])
def test_simultaneous_completions_across_pipes(width):
    model = _model(width)
    with _pipe(model) as client:
        # Plain JSON escapes one NUL as six bytes, so the wide tick would
        # otherwise need about 48 MiB to cross the 16 MiB frame boundary.
        stats, completed = _run(client, model, width)
    assert stats["ticks"] == 1
    assert stats["peak_requests"] == len(completed) == width
    for index, session in enumerate(reversed(completed)):
        assert session.identifier == str(index)
        assert session.stop == "answer"
        assert digest(session.answer) == digest(_answer(index))
        reply = session.events[0]["reply"]
        assert reply["tokens"]["sha256"] == reply["rendered"] == digest([index])
        assert reply["tokens"]["width"] == width


def test_wide_host_rejects_legacy_completion():
    model = _model(64)
    with _pipe(model) as client:
        client._wide_ticks = True
        with pytest.raises(ValueError):
            _run(client, model, 1)


if __name__ == "__main__":
    vllm_offline.OfflineEngine = _Simulated
    vllm_offline.main()
