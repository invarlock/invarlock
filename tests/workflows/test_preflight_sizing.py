"""Sizing shortcuts must preserve the exact count frames and storage estimates."""

from types import SimpleNamespace

import pytest

from invarlock.workflows import count_groups, storage
from invarlock.workflows.contracts import encode


def _session(text):
    return SimpleNamespace(messages=[{"role": "user", "content": text}])


def test_short_frames_do_not_serialize_history_twice(monkeypatch):
    sessions = [_session("context " * 1000) for _ in range(65)]

    def unexpected(*args, **kwargs):
        pytest.fail("encoded a history already bounded below the frame limit")

    monkeypatch.setattr(count_groups, "encode", unexpected)
    assert list(count_groups.count_groups(sessions)) == [sessions[:64], sessions[64:]]


def test_tight_frame_refines_each_history_at_most_once(monkeypatch):
    items = [
        _session(("x", "\0", "晴", "🥕", "\t", "\\")[i % 6] * 150) for i in range(64)
    ]
    frame = {"op": "count", "messages": [s.messages for s in items]}
    limit = len(encode(frame))
    seen = []

    def track(value, **kwargs):
        if isinstance(value, list):
            seen.append(id(value))
        return encode(value, **kwargs)

    monkeypatch.setattr(count_groups, "encode", track)
    monkeypatch.setattr(count_groups, "PAGE_LIMIT", limit)
    assert list(count_groups.count_groups(items)) == [items]
    assert len(seen) == len(set(seen))
    monkeypatch.setattr(count_groups, "PAGE_LIMIT", limit - 1)
    assert list(count_groups.count_groups(items)) == [items[:-1], items[-1:]]


@pytest.mark.parametrize("bad", ["\ud800", float("nan"), object()])
def test_short_invalid_history_is_not_admitted(bad):
    with pytest.raises(ValueError, match="not canonical JSON"):
        list(count_groups.count_groups([_session(bad)]))


@pytest.mark.parametrize("messages", [object(), [object()], [{"\udfff": "x"}]])
def test_unusual_history_uses_canonical_errors(messages):
    with pytest.raises(ValueError, match="not canonical JSON"):
        list(count_groups.count_groups([SimpleNamespace(messages=messages)]))


def test_empty_and_nonempty_state_use_canonical_lengths(monkeypatch):
    limits = {"bytes": 4096, "calls": 3}
    case = {"tools": {"read": [], "write": []}, "initial": {}}
    seen = []

    def track(value, **kwargs):
        seen.append(value)
        return encode(value, **kwargs)

    monkeypatch.setattr(storage, "encode", track)
    empty = storage._expanded_payload(case, limits)
    assert not seen
    case["initial"] = {"memo": "雪\x00"}
    computed = storage._expanded_payload(case, limits)
    assert computed - empty == len(encode(case["initial"])) - len(encode({}))
    assert seen == [case["initial"]]
