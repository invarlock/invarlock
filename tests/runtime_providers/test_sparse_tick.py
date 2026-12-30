"""Frozen prompt commitments and bounded wide envelope sizing during decode."""

import pytest

from invarlock.runtime_providers import vllm_offline, vllm_steps
from invarlock.workflows import wide_replies
from invarlock.workflows.contracts import digest, encode
from tests.workflows.test_continuous import Steps


def test_prompt_hashed_once_but_backend_result_checked_on_finish(monkeypatch):
    model = {
        "settings": {"scheduler": "continuous-v1", "cache": False},
        "context": 4096,
        "output": 32,
        "batch_size": 128,
        "batch_tokens": 8192,
    }
    worker = object.__new__(vllm_offline.OfflineEngine)
    worker.model = model
    engine = Steps()
    engine.emit = lambda: []
    worker.stepper = vllm_steps.Stepper(engine, model, None)
    tokens = list(range(2048))
    original = tuple(tokens)
    expected = digest(tokens)
    commits = []

    def observe(value):
        if isinstance(value, (list, tuple)) and tuple(value) == original:
            commits.append(1)
        return digest(value)

    monkeypatch.setattr(vllm_offline, "digest", observe)
    monkeypatch.setattr(vllm_steps, "digest", observe)
    worker.render = lambda _: tokens
    job = {"id": digest(1), "scope": digest(2), "messages": [], "rendered": expected}
    initial = {"op": "tick", "add": [job], "cancel": []}
    quiet = {"op": "tick", "add": [], "cancel": []}
    assert worker.run(initial)["active"] == [job["id"]]
    assert len(commits) == 1
    tokens.clear()
    job["rendered"] = digest("changed")
    engine.emit = None
    reply = worker.run(quiet)["done"][0]["reply"]
    assert reply["rendered"] == expected and reply["input_tokens"] == len(original)
    assert len(commits) == 1

    tokens.extend(original)
    job["id"] = digest(3)
    with pytest.raises(ValueError, match="rendered prompt changed"):
        worker.run(initial)
    assert len(engine.adds) == 1
    job["rendered"] = expected
    engine.emit = lambda: []
    worker.run(initial)
    engine.active[job["id"]]["prompt_token_ids"][-1] += 1
    engine.emit = None
    with pytest.raises(ValueError, match="engine changed prompt tokens"):
        worker.run(quiet)
    worker.stepper.close()


@pytest.mark.parametrize("transform", ["pack_tick", "unpack_tick"])
def test_sparse_wide_envelope_avoids_serializing_live_set(monkeypatch, transform):
    frame = {
        "active": [digest(i) for i in range(255)],
        "cancelled": [digest("cancel")],
        "done": [
            {
                "id": digest("done"),
                "reply": {"text": "✓", "metadata": {"extra": "kept"}},
            }
        ],
    }
    wire = wide_replies.pack_tick(frame)
    observed = []

    def monitor(value):
        observed.append(len(value["active"]))
        return encode(value)

    monkeypatch.setattr(wide_replies, "encode", monitor)
    func = getattr(wide_replies, transform)
    before, after = (frame, wire) if transform == "pack_tick" else (wire, frame)
    assert func(before) == after
    assert observed == [0]
    limit = len(encode(wire))
    monkeypatch.setattr(wide_replies, "PAGE_LIMIT", limit)
    assert func(before) == after
    monkeypatch.setattr(wide_replies, "PAGE_LIMIT", limit - 1)
    with pytest.raises(ValueError, match="oversized wide tick"):
        func(before)


@pytest.mark.parametrize("bad", [[1], {"nested": 1}, True, 1.0])
def test_prompt_snapshot_is_immutable_including_its_elements(bad):
    with pytest.raises(ValueError, match="token"):
        vllm_steps.Prompt((bad,))


def test_unencodable_ids_or_metadata_cannot_hide_in_sparse_frames():
    item = {"id": digest(99), "reply": {"text": "OK", "more": "data"}}
    frame = {"active": [digest(i) for i in range(64)], "cancelled": [], "done": [item]}
    with pytest.raises(ValueError):
        wide_replies.pack_tick({**frame, "active": ["\ud800"]})
    item["reply"]["more"] = "\ud800"
    with pytest.raises(ValueError):
        wide_replies.pack_tick(frame)


def test_invalid_token_in_refill_cannot_cancel_or_partially_admit():
    model = {
        "settings": {"scheduler": "continuous-v1", "cache": False},
        "context": 64,
        "output": 8,
        "batch_size": 2,
        "batch_tokens": 128,
    }
    engine = Steps()
    engine.emit = lambda: []
    runner = vllm_steps.Stepper(engine, model, None)
    a, b, c = ({"id": digest(i), "scope": digest(i), "tokens": [1]} for i in range(3))
    runner.tick([a], [])
    with pytest.raises(ValueError, match="token"):
        runner.tick([b, {**c, "tokens": [True]}], [a["id"]])
    assert list(engine.active) == [a["id"]] and not engine.aborts
    assert runner.tick([b, c], [a["id"]])["active"] == [b["id"], c["id"]]
    runner.close()
