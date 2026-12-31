"""Identical quiet frames may repeat. Never reuse a decoded result object."""

import os
import sys
from contextlib import contextmanager
from threading import Thread
from types import SimpleNamespace

import pytest

from invarlock.workflows.continuous import _results
from invarlock.workflows.contracts import digest, encode
from invarlock.workflows.providers import DockerWorker


@contextmanager
def _wire(frames):
    req, writer = os.pipe()
    reader, resp = os.pipe()

    def simulate():
        with os.fdopen(req, "rb") as incoming, os.fdopen(resp, "wb") as outgoing:
            for frame in frames:
                if not incoming.readline():
                    break
                outgoing.write(frame)
                outgoing.flush()

    worker = object.__new__(DockerWorker)
    worker._wide_ticks = True
    worker.timeout = 10
    thread = Thread(target=simulate)
    thread.start()
    try:
        with os.fdopen(writer, "wb") as stdin, os.fdopen(reader, "rb") as stdout:
            worker.process = SimpleNamespace(stdin=stdin, stdout=stdout)
            yield worker
    finally:
        thread.join(timeout=5)
        assert not thread.is_alive()


def _tick():
    return {"op": "tick", "add": [], "cancel": []}


def test_repeated_quiet_frames_have_fresh_lists_and_check_host_expectations(
    monkeypatch,
):
    providers = sys.modules[DockerWorker.__module__]
    calls = []
    original = providers.parse_json_bytes

    def track(data, **kw):
        calls.append(data)
        return original(data, **kw)

    monkeypatch.setattr(providers, "parse_json_bytes", track)
    ids = [digest(i) for i in range(128)]
    frame = {"active": ids, "cancelled": [], "done": []}
    wire = encode(frame)
    reordered = encode({**frame, "active": ids[::-1]})
    with _wire([wire, wire, reordered, wire]) as worker:
        first = worker.exchange(_tick())
        for values in first.values():
            values.append("mutated")
        second = worker.exchange(_tick())
        assert second == frame and calls == [wire]
        assert _results(second, dict.fromkeys(ids), {}) == []
        with pytest.raises(ValueError, match="lost or unexpected"):
            _results(second, dict.fromkeys(ids[:-1]), {})
        assert worker.exchange(_tick())["active"] == ids[::-1]
        assert worker.exchange(_tick()) == frame
        assert calls == [wire, reordered, wire]
    with _wire([wire]) as worker:
        assert worker.exchange(_tick()) == frame
        assert len(calls) == 4


def test_quiet_reply_requires_byte_equality_and_strict_decoding():
    ids = [digest(0), digest(1)]
    frame = {"active": ids, "cancelled": [], "done": []}
    wire = encode(frame)
    malformed = [
        wire.replace(ids[1].encode(), ids[0].encode()),
        b'{"done":[],' + wire[1:],
        wire.replace(b'"done":[]', b'"done":null'),
        wire.replace(b'"active"', b'"activx"'),
        wire.replace(b"sha256", b"sha25\xff"),
        wire + wire,
    ]
    with _wire([wire, wire, *malformed, wire]) as worker:
        assert worker.exchange(_tick()) == worker.exchange(_tick()) == frame
        for _ in malformed:
            with pytest.raises(ValueError):
                worker.exchange(_tick())
        assert worker.exchange(_tick()) == frame


def test_oversized_hints_completions_and_cancellations_are_never_kept():
    quiet = encode({"active": ["x" * 65536], "cancelled": [], "done": []})
    cancel = encode({"active": [], "cancelled": ["a"], "done": []})
    done = encode(
        {
            "active": [],
            "cancelled": [],
            "done": [{"id": "b", "reply": {"text_b64": "b2s="}}],
        }
    )
    with _wire([quiet, cancel, done]) as worker:
        for _ in range(3):
            worker.exchange(_tick())
            assert worker._quiet is None


def test_worker_reuses_only_equal_encodings(monkeypatch):
    from contextlib import nullcontext
    from io import BytesIO

    from invarlock.runtime_providers import vllm_offline
    from invarlock.workflows.wide_replies import pack_tick

    model = {"settings": {"scheduler": "continuous-v1"}, "batch_size": 128}
    initial = encode({"model": model, "preflight": False})
    ids = [digest(i) for i in range(128)]
    a = {"active": ids, "cancelled": [], "done": []}
    b = {**a, "active": ids[::-1]}
    c = {"active": ids[1:], "cancelled": [ids[0]], "done": []}
    frames = [a, a, b, b, c, c, a]
    incoming = BytesIO(initial + encode(_tick()) * len(frames))
    outgoing = BytesIO()
    calls = []
    results = iter(frames)

    def observe(payload):
        calls.append(payload)
        return encode(payload)

    worker = SimpleNamespace(
        receipt={}, run=lambda request: pack_tick(next(results)), close=lambda: None
    )
    monkeypatch.setattr(vllm_offline, "OfflineEngine", lambda *a, **kw: worker)
    monkeypatch.setattr(vllm_offline, "encode", observe)
    monkeypatch.setattr(
        vllm_offline,
        "os",
        SimpleNamespace(
            dup=lambda x: x,
            dup2=lambda *_: None,
            fdopen=lambda *_: nullcontext(outgoing),
        ),
    )
    monkeypatch.setattr(
        vllm_offline, "sys", SimpleNamespace(stdin=SimpleNamespace(buffer=incoming))
    )
    vllm_offline.main()
    startup = {"receipt": {}, "tick_transport": "base64-v1"}
    assert outgoing.getvalue() == b"".join(map(encode, [startup, *frames]))
    assert calls == [startup, a, b, c, c, a]


def test_worker_rejects_reply_before_request_is_written():
    req, writer = os.pipe()
    reader, resp = os.pipe()
    with (
        os.fdopen(writer, "wb") as stdin,
        os.fdopen(reader, "rb") as stdout,
        os.fdopen(req, "rb"),
        os.fdopen(resp, "wb") as outgoing,
    ):
        worker = object.__new__(DockerWorker)
        worker.process = SimpleNamespace(stdin=stdin, stdout=stdout)
        worker.timeout = 2
        worker._wide_ticks = True
        # Both ends are ready in the same poll. A stale frame cannot be
        # the result of the request whose final byte we have yet to send.
        outgoing.write(encode({"active": [digest(0)], "done": [], "cancelled": []}))
        outgoing.flush()
        with pytest.raises(ValueError, match="before request"):
            worker.exchange(_tick())


@pytest.mark.parametrize("delta_ns", [-1, 0, 1, None])
def test_worker_exchange_deadline(monkeypatch, delta_ns):
    from contextlib import nullcontext
    from unittest.mock import Mock

    providers = sys.modules[DockerWorker.__module__]
    worker = object.__new__(DockerWorker)
    worker.timeout = 60
    worker.process = SimpleNamespace(stdin=object(), stdout=object())
    # Floating seconds round the deadline up across the 2**16 boundary.
    start = now = 65_476_002_000_000
    clock = SimpleNamespace(
        monotonic=lambda: now / 1_000_000_000, monotonic_ns=lambda: now
    )
    monkeypatch.setattr(providers, "time", clock)
    waits = []

    def poll(timeout):
        nonlocal now
        waits.append(timeout)
        if len(waits) == 1:
            now += 125_000_000
            return [(SimpleNamespace(fileobj=worker.process.stdin, fd=1), 0)]
        if delta_ns is None:
            return []
        now = start + 60_000_000_000 + delta_ns
        return [(SimpleNamespace(fileobj=worker.process.stdout, fd=2), 0)]

    selector = Mock(select=poll)
    monkeypatch.setattr(
        providers.selectors, "DefaultSelector", lambda: nullcontext(selector)
    )
    read = Mock(return_value=b"{}\n")
    monkeypatch.setattr(
        providers, "os", SimpleNamespace(read=read, write=lambda fd, data: len(data))
    )
    if delta_ns == -1:
        assert worker.exchange({"op": "count"}) == {}
        read.assert_called_once()
    else:
        with pytest.raises(TimeoutError, match="offline worker deadline"):
            worker.exchange({"op": "count"})
        read.assert_not_called()
    assert waits == pytest.approx([60, 59.875], abs=1e-9)
