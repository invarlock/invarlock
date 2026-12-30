"""History is bound once per applied turn and recomputed after mutation."""

import pytest

from invarlock.workflows import sessions
from invarlock.workflows.contracts import digest, encode


def start(provider, continuous=True):
    return sessions.Session(
        "case",
        {"initial": {"label": "amber"}, "tools": {"read": ["label"], "write": []}},
        [{"role": "user", "content": "read label"}],
        {"generated": 32, "seconds": 5, "bytes": 512, "calls": 2, "turns": 3},
        {
            "provider": provider,
            "settings": {"scheduler": "continuous-v1"} if continuous else {},
            "context": 256,
            "output": 16,
        },
        role="baseline",
    )


def reply(session, text):
    rendered = (
        digest(session.messages)
        if session.model["provider"] == "synthetic"
        else digest("rendered tokens")
    )
    answer = {
        "text": text,
        "rendered": rendered,
        "input_tokens": sum(2 + len(m["content"].split()) for m in session.messages),
        "output_tokens": len(text.split()),
        "finish": "stop",
        "elapsed_ms": 1,
    }
    if session.scope:
        answer["request_id"] = session.request_id(rendered)
    return answer


@pytest.mark.parametrize("continuous", [True, False])
@pytest.mark.parametrize("provider", ["synthetic", "vllm_offline"])
def test_apply_and_replay_hash_each_history_once(monkeypatch, provider, continuous):
    session = start(provider, continuous)
    history = digest(session.messages)
    answer = reply(session, "amber")
    if continuous:
        assert answer["request_id"] == digest(
            [digest(["baseline", "case"]), 0, history, answer["rendered"]]
        )
    event = {"turn": 0, "history": history, "reply": answer}
    replay = start(provider, continuous)
    seen = []

    def count(value):
        if value is session.messages or value is replay.messages:
            seen.append(value)
        return digest(value)

    monkeypatch.setattr(sessions, "digest", count)
    session.apply(answer)
    assert encode(session.events) == encode([event])
    replay.replay(session.record())
    assert len(seen) == 2
    assert seen[0] is session.messages and seen[1] is replay.messages


@pytest.mark.parametrize("provider", ["synthetic", "vllm_offline"])
def test_mutated_history_rejects_pending_response(provider):
    session = start(provider)
    session.apply(reply(session, '{"call":"get","key":"label"}'))
    pending = reply(session, "amber")
    session.messages[0]["content"] = "read value"
    with pytest.raises(ValueError, match="session request identity differs"):
        session.apply(pending)
    if provider == "synthetic":
        pending["request_id"] = session.request_id(pending["rendered"])
        with pytest.raises(ValueError, match="simulated token or history mismatch"):
            session.apply(pending)
    session.apply(reply(session, "amber"))
    assert len(session.events) == 2
    assert session.events[-1]["history"] == digest(session.messages)
