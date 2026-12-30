"""Wide decode steps keep control checks while avoiding duplicate ID scans."""

import pytest

from invarlock.runtime_providers import vllm_offline, vllm_steps
from invarlock.workflows.contracts import digest, encode
from tests.workflows.test_continuous import Steps


def test_repeated_worker_ticks_reuse_only_identical_validated_ids(monkeypatch):
    width = 256
    worker = object.__new__(vllm_offline.OfflineEngine)
    worker.model = {
        "settings": {"scheduler": "continuous-v1", "cache": False},
        "context": 16,
        "output": 8,
        "batch_size": width,
        "batch_tokens": 16 * width,
    }
    worker.render = lambda _: [1]
    engine = Steps()
    engine.emit = lambda: []
    runner = worker.stepper = vllm_steps.Stepper(engine, worker.model, None)
    ids = [digest(i) for i in range(width + 1)]
    jobs = [
        {"id": key, "scope": key, "messages": [], "rendered": digest([1])}
        for key in ids
    ]
    packed = []
    pack = vllm_offline.pack_tick

    def observe(frame):
        packed.append(frame)
        return pack(frame)

    monkeypatch.setattr(vllm_offline, "pack_tick", observe)
    quiet = {"op": "tick", "add": [], "cancel": []}
    expected = {"active": ids[:-1], "done": [], "cancelled": []}
    first = worker.run({**quiet, "add": jobs[:-1]})
    assert first == expected
    for _ in range(32):
        for values in first.values():
            values.append("changed")
        first = worker.run(quiet)
        assert encode(first) == encode(expected)
    assert engine.steps == 33 * 8 and len(packed) == 1
    worker.model["batch_tokens"] = 1
    with pytest.raises(ValueError, match="active token budget"):
        worker.run(quiet)
    worker.model["batch_tokens"] = 16 * width
    refill = worker.run({**quiet, "add": jobs[-1:], "cancel": ids[:1]})
    assert refill == {"active": ids[1:], "cancelled": ids[:1], "done": []}
    assert len(packed) == 2 and engine.aborts == [ids[:1]]
    assert worker.run(quiet)["active"] == ids[1:]
    assert worker.run(quiet)["active"] == ids[1:]
    assert len(packed) == 3
    engine.active[ids[-1]]["prompt_token_ids"][0] = True
    engine.emit = None
    with pytest.raises(ValueError, match="engine changed prompt tokens"):
        worker.run(quiet)
    runner.close()


def test_quiet_worker_frame_requires_same_order_types_and_limit(monkeypatch):
    from invarlock.workflows import wide_replies

    worker = object.__new__(vllm_offline.OfflineEngine)
    ids = [digest(i) for i in range(128)]
    frame = {"active": ids, "cancelled": [], "done": []}
    assert worker._pack_step(frame) == frame
    reordered = {**frame, "active": ids[::-1]}
    assert worker._pack_step(reordered) == reordered
    with pytest.raises(ValueError, match="identities"):
        worker._pack_step({**frame, "active": [ids[0], *ids[:-1]]})
    for change in ({"extra": 1}, {"done": ()}, {"cancelled": None}):
        assert worker._pack_step(frame) == frame
        with pytest.raises(ValueError):
            worker._pack_step({**frame, **change})
    assert worker._pack_step(frame) == frame
    monkeypatch.setattr(wide_replies, "PAGE_LIMIT", len(encode(frame)) - 1)
    with pytest.raises(ValueError, match="oversized wide tick"):
        worker._pack_step(frame)
