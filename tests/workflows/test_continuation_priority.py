"""A blocked tool turn already has a live deadline. New openings do not."""

from types import SimpleNamespace

import pytest

from invarlock.workflows import continuous, expectations
from invarlock.workflows.contracts import digest, effective_batch_size, read, validate
from invarlock.workflows.schedule import jobs, session
from invarlock.workflows.sessions import Session
from tests.workflows.test_continuous import setup_plan


@pytest.mark.parametrize(
    "mode",
    [
        "wait",
        "cancel",
        "expire",
        "opening",
        "frame",
        "drain",
        "solo",
        "context",
        "exact",
    ],
)
def test_wait_for_tool_credits_only(monkeypatch, mode):
    limits = {"bytes": 4096, "turns": 2, "generated": 128, "calls": 1, "seconds": 1}
    model = {
        "provider": "vllm_offline",
        "batch_size": 1 if mode == "solo" else 3,
        "batch_tokens": 2048,
        "context": 2048,
        "output": 64,
        "settings": {"scheduler": "continuous-v1"},
    }
    tools = {"read": ["note"], "write": []}
    sessions = [
        Session(
            str(i),
            {"initial": {"note": "x" * 2150}, "tools": tools},
            [{"role": "user", "content": str(i)}],
            limits,
            model,
            role="subject",
        )
        for i in range(12)
    ]
    tick = 0
    live = {}
    added = []
    groups = []
    cancelled = set()
    controls = continuous.Controls(None, "", "subject", set())
    monkeypatch.setattr(
        controls, "poll", lambda: (mode == "drain" and tick >= 1, cancelled)
    )
    monkeypatch.setattr(
        continuous, "time", SimpleNamespace(monotonic_ns=lambda: tick * 100_000_000)
    )

    def count(messages):
        large = (len(messages) > 1 and mode != "frame") or (
            mode == "opening" and messages[0]["content"] == "1"
        )
        n = {"context": 1985, "exact": 1984}.get(mode, 1917)
        return {"input_tokens": n if large else 125, "rendered": digest(messages)}

    class FIFO:
        def call(self, group, op):
            assert op == "count"
            groups.append([s.identifier for s in group])
            return [count(s.messages) for s in group]

        def exchange(self, frame):
            nonlocal tick
            for job in frame["add"]:
                messages = job["messages"]
                added.append((tick, messages[0]["content"]))
                live[job["id"]] = messages
            assert not frame["cancel"]
            tick += 1
            if tick == 2 and mode == "cancel":
                cancelled.add("0")
            if mode == "frame" and tick == 1:
                return {
                    "done": [self.reply(i < 2) for i in range(3)],
                    "active": list(live),
                    "cancelled": [],
                }
            return {
                "done": [self.reply(tick == 1 and mode != "opening")],
                "active": list(live),
                "cancelled": [],
            }

        def reply(self, first):
            key = next(iter(live))
            messages = live.pop(key)
            text = '{"call":"get","key":"note"}' if first else "ok"
            reply = dict(
                count(messages),
                request_id=key,
                finish="stop",
                text=text,
                elapsed_ms=100,
                output_tokens=1,
            )
            return {"id": key, "reply": reply}

    if mode == "frame":
        # Only the second continuation overflows this frame.
        monkeypatch.setattr(continuous, "PAGE_LIMIT", 8192)
    if mode == "expire":
        # A slow peer consumes the remaining time of the waiting session.
        for s in sessions[1:]:
            s.limits = {**limits, "seconds": 10}
        monkeypatch.setattr(continuous.time, "monotonic_ns", lambda: tick * 500_000_000)
    done = []
    continuous.run(
        FIFO(),
        model,
        sessions,
        controls,
        lambda _: None,
        done.append,
        limits,
        reserve_continuations=True,
    )
    if mode == "solo":
        assert groups[0] == ["0", "1"]
        assert added[:3] == [(0, "0"), (1, "0"), (2, "1")]
        assert len(done) == len(sessions)
        return
    assert groups[0] == list("012345")
    if mode == "drain":
        assert len(done) == 3 and added[-1] == (3, "0")
        assert sessions[0].stop == "answer"
        return
    assert len(done) == len(sessions)
    if mode == "opening":
        assert added[:3] == [(0, "0"), (0, "2"), (0, "3")]
    else:
        assert added[:3] == [(0, "0"), (0, "1"), (0, "2")]
        if mode == "frame":
            assert added[3:6] == [(1, "0"), (1, "3"), (2, "1")]
        elif mode == "context":
            assert sessions[0].stop == "context"
            assert added[3] == (1, "3")
        elif mode in ("wait", "exact"):
            assert added[3] == (3, "0")
            assert sessions[0].stop == "answer"
        else:
            assert sessions[0].stop == ("timeout" if mode == "expire" else "cancelled")
            assert added[3] == (2, "3")


@pytest.mark.parametrize("frame_split", [False, True])
def test_blocked_continuations_keep_queue_age(tmp_path, monkeypatch, frame_split):
    path, trust, key = setup_plan(tmp_path, "actions", 4)
    key.unlink()
    plan = read(path)
    plan["continuation_priority"] = "reserve-v1"
    limits, model = plan["limits"], plan["subject"]
    limits.update(seconds=1, bytes=655360)
    model.update(batch_size=8, context=2048, batch_tokens=2048, output=64)
    # Scale the request frame only, keeping the actual response width.
    if frame_split:
        monkeypatch.setattr(continuous, "PAGE_LIMIT", 8192)
    sizes = (1050, 1800) if frame_split else (1550, 1550)
    durations = (1, 1, 1, 1, 6, 1, 1, 1) if frame_split else (3, 3, 2, 2, 2, 2, 1, 1)
    turns = {0: 4, 1: 4, 4: 2 if frame_split else 6}
    for i, scenario in enumerate(plan["workflows"][0]["scenarios"]):
        for v in scenario["variants"]:
            v["prompt"] = str(i)
    for i, v in enumerate(plan["workflows"][0]["scenarios"][0]["variants"]):
        value = "x" * sizes[i] + v["initial"]["requested"]
        v["initial"]["requested"] = value
        v["grade"]["goal"].update(requested=value, confirmed=value)
    validate(plan, expectations(plan, read(trust)["signer"]))
    assert effective_batch_size(model, limits) == 4
    items = jobs(plan, "subject", {})
    pending = [session(plan, "subject", job) for job in items]
    indices = {s.scope: i for i, s in enumerate(pending)}
    tick = 0
    live = {}
    due = {}
    added = []
    monkeypatch.setattr(
        continuous, "time", SimpleNamespace(monotonic_ns=lambda: tick * 150_000_000)
    )

    def count(messages):
        # In the split case, both continuations fit the token budget, but
        # a new 964-credit opening would block the second turn next tick.
        n = 900 if int(messages[1]["content"][0]) >= 2 else 192
        if not frame_split:
            n = 192 + sum(len(m["content"]) for m in messages[2:])
        elif len(messages) > 2:
            n = 400 if len(messages[-1]["content"]) < 1500 else 1320
        return {"input_tokens": n, "rendered": digest(messages)}

    class Engine:
        def call(self, group, op):
            assert op == "count"
            return [count(s.messages) for s in group]

        def exchange(self, frame):
            nonlocal tick
            assert not frame["cancel"]
            for job in frame["add"]:
                i = indices[job["scope"]]
                added.append((tick, i))
                live[i] = job
                due[i] = tick + (durations[i] if len(job["messages"]) == 2 else 1)
            tick += 1
            assert tick < 20
            # Without a frame split, a newer session requests two tools in
            # succession while both older continuations await credits.
            done = []
            for i, job in list(live.items()):
                if tick < due[i]:
                    continue
                del live[i]
                messages = job["messages"]
                tool = len(messages) < turns.get(i, 2)
                reply = dict(
                    count(messages),
                    request_id=job["id"],
                    finish="stop",
                    text='{"call":"get","key":"requested"}' if tool else "done",
                    elapsed_ms=150,
                    output_tokens=1,
                )
                done.append({"id": job["id"], "reply": reply})
            active = [j["id"] for j in live.values()]
            return {"done": done, "active": active, "cancelled": []}

    committed = []
    stats = continuous.run(
        Engine(),
        model,
        pending,
        continuous.Controls(None, "", "subject", set()),
        lambda _: None,
        committed.append,
        limits,
        reserve_continuations=True,
    )
    assert len(committed) == len(items)
    for s, job in zip(pending, items, strict=True):
        session(plan, "subject", job).replay(s.record())
    assert stats["timed_out"] == 0, added
    if frame_split:
        assert (2, 1) in added
    else:
        assert {i for tick, i in added if tick in (4, 5)} == {0, 1}
