"""Exact host and worker timing across the 2**16 second clock boundary."""

from types import SimpleNamespace

import pytest

from invarlock.runtime_providers import vllm_offline, vllm_steps
from invarlock.workflows import continuous
from invarlock.workflows.contracts import digest
from invarlock.workflows.sessions import Session
from tests.workflows.test_continuous import Steps, request

# In floating seconds, subtracting 65535.002 from 65536.002 gives less than 1.
_START = 65_535_002_000_000
_MODEL = {
    "provider": "vllm_offline",
    "settings": {"scheduler": "continuous-v1", "cache": False},
    "output": 8,
    "context": 32,
    "batch_tokens": 32,
    "batch_size": 1,
}


class Clock:
    now = _START

    def monotonic_ns(self):
        return self.now

    def monotonic(self):
        return self.now / 1_000_000_000


@pytest.mark.parametrize("delta", [-1, 0, 1])
@pytest.mark.parametrize("path", ["completion", "quiet", "cancel"])
def test_session_boundary(monkeypatch, delta, path):
    clock = Clock()
    monkeypatch.setattr(continuous, "time", clock)
    limits = {"bytes": 256, "generated": 8, "seconds": 1}
    slot = Session(
        "q",
        {"initial": {}, "tools": {}},
        [{"role": "user", "content": "q"}],
        limits,
        _MODEL,
        role="subject",
    )
    count = {"rendered": digest(slot.messages), "input_tokens": 8}
    key = slot.request_id(count["rendered"])
    held = set()
    sent = []

    def tick(frame):
        sent.append(frame["cancel"])
        if frame["add"]:
            clock.now += 1_000_000_000 + delta
            if path == "cancel":
                held.add(slot.identifier)
            if path != "completion":
                return {"active": [key], "cancelled": [], "done": []}
        if frame["cancel"]:
            return {"active": [], "cancelled": frame["cancel"], "done": []}
        reply = {
            **count,
            "request_id": key,
            "finish": "stop",
            "text": "done",
            "output_tokens": 1,
            "elapsed_ms": 900,
        }
        return {"active": [], "cancelled": [], "done": [{"id": key, "reply": reply}]}

    control = SimpleNamespace(path=None, poll=lambda: (False, held.copy()))
    worker = SimpleNamespace(call=lambda group, op: [count], exchange=tick)
    continuous.run(
        worker, _MODEL, [slot], control, lambda _: None, lambda _: None, limits
    )
    expired = delta >= 0
    assert slot.stop == (
        "cancelled" if path == "cancel" else "timeout" if expired else "answer"
    )
    assert slot.elapsed == (1000 if expired else 999)
    assert sent == (
        [[]]
        if path == "completion"
        else [[], [key] if expired or path == "cancel" else []]
    )


@pytest.mark.parametrize("delta", [-1, 0, 1])
@pytest.mark.parametrize("batch", [False, True])
def test_worker_elapsed(monkeypatch, delta, batch):
    clock = Clock()
    engine = Steps()
    job = request(0, 0)

    def complete(*args, **kwargs):
        clock.now += 1_000_000_000 + delta
        return engine.step()

    if batch:
        monkeypatch.setattr(vllm_offline, "time", clock)
        worker = object.__new__(vllm_offline.OfflineEngine)
        worker.model = _MODEL
        worker.sampling = None
        engine.add_request(job["id"], {"prompt_token_ids": job["tokens"]}, None)
        worker.engine = SimpleNamespace(generate=complete)
        reply = worker.generate_tokens([job["tokens"]], "generate")[0]
    else:
        monkeypatch.setattr(vllm_steps, "time", clock)
        step = engine.step

        def timed_step():
            clock.now += 1_000_000_000 + delta
            return step()

        engine.step = timed_step
        runner = vllm_steps.Stepper(engine, _MODEL, None)
        reply = runner.tick([job], [])["done"][0]["reply"]
        runner.close()
    assert reply["elapsed_ms"] == (999 if delta < 0 else 1000)
