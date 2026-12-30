"""Terminal elapsed times share a single frame receipt timestamp."""

from types import SimpleNamespace
from unittest.mock import patch

from invarlock.workflows import continuous
from invarlock.workflows.contracts import digest
from invarlock.workflows.sessions import Session


def test_empty_cancellations_skip_live_scan_only_before_deadline(monkeypatch):
    scans = []

    class Live(dict):
        def items(self):
            scans.append(True)
            return super().items()

    class ExternalHolds(set):
        def __contains__(self, identifier):
            return identifier == "s"

    live = Live(key=SimpleNamespace(session=SimpleNamespace(identifier="s")))
    start = {"s": 0}
    now = 0
    monkeypatch.setattr(continuous, "time", SimpleNamespace(monotonic_ns=lambda: now))

    def stops(held):
        return continuous._live_stops(live, held, start, 1000, lambda _: "timeout")

    assert stops(set()) == {}
    assert not scans
    assert stops(ExternalHolds()) == {"key": "cancelled"}
    assert stops({"s"}) == {"key": "cancelled"}
    now = 1_000_000_000
    assert stops(set()) == {"key": "timeout"}


def test_abort_time_excludes_checkpoint_delay():
    now = 0
    results = []
    model = {
        "provider": "vllm_offline",
        "settings": {"scheduler": "continuous-v1"},
        "batch_size": 2,
        "batch_tokens": 32,
        "output": 8,
        "context": 32,
    }
    limits = {"bytes": 256, "generated": 8, "seconds": 1}
    slots = [
        Session(
            str(i),
            {"initial": {}, "tools": {}},
            [{"role": "user", "content": str(i)}],
            limits,
            model,
            role="subject",
        )
        for i in range(2)
    ]

    def count(group, op):
        return [{"rendered": digest(s.messages), "input_tokens": 8} for s in group]

    def tick(frame):
        nonlocal now
        now = 1_000_000_000
        return {
            "active": [j["id"] for j in frame["add"]],
            "cancelled": frame["cancel"],
            "done": [],
        }

    def commit(s):
        nonlocal now
        results.append((s.stop, s.elapsed))
        now += 500_000_000

    control = SimpleNamespace(path=None, poll=lambda: (False, {"0"} if now else set()))
    worker = SimpleNamespace(call=count, exchange=tick)
    with patch.object(continuous, "time", SimpleNamespace(monotonic_ns=lambda: now)):
        continuous.run(worker, model, slots, control, lambda s: None, commit, limits)
    assert results == [("cancelled", 1000), ("timeout", 1000)]
