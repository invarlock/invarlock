"""Long fixed inputs are rechecked after admission without duplicate encoding."""

import pytest

from invarlock.workflows import contracts, sessions
from invarlock.workflows.contracts import digest, encode
from tests.workflows.test_history_replay_cost import reply, start


def fixed():
    session = start("vllm_offline")
    session.tools = {"read": [], "write": []}
    session.model["context"] = 65536
    session.messages[0]["content"] = '🌿"\\\n' * 8192
    return session


def test_fixed_admission_rechecks_the_same_opening_once(monkeypatch):
    session = fixed()
    pending = reply(session, "amber")
    history = digest(session.messages)
    size = len(encode(session.messages, newline=False))
    expected = digest([session.scope, 0, history, pending["rendered"]])
    seen = []

    def observe(value, **kwargs):
        if value == session.messages:
            seen.append(value)
        return encode(value, **kwargs)

    monkeypatch.setattr(contracts, "encode", observe)
    monkeypatch.setattr(sessions, "encode", observe)
    assert session.admission(pending["rendered"]) == (expected, size)
    session.apply(pending)
    assert session.events[0]["history"] == history
    assert len(seen) == 1
    replay = fixed()
    replay.replay(session.record())
    assert encode(session.record()) == encode(replay.record())
    assert len(seen) == 2


@pytest.mark.parametrize("key,value", [("content", "changed"), ("role", "system")])
def test_changes_after_fixed_admission_reject_pending_reply(key, value):
    session = fixed()
    pending = reply(session, "amber")
    assert session.admission(pending["rendered"])[0] == pending["request_id"]
    session.messages[0][key] = value
    with pytest.raises(ValueError, match="request identity differs"):
        session.apply(pending)
    session.apply(reply(session, "amber"))
    assert session.events[0]["history"] == digest(session.messages)
