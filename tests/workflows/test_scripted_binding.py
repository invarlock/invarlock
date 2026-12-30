"""Scripted collection reuses only unchanged, session-local prompt bytes."""

from copy import deepcopy

import pytest

from invarlock.workflows import contracts, sessions
from invarlock.workflows.contracts import digest, encode
from invarlock.workflows.providers import Scripted, count_inputs, run_batch, worker
from tests.workflows.test_history_replay_cost import reply, start


@pytest.fixture
def scripted(tmp_path):
    script = {"case": ['{"call":"get","key":"label"}', "amber"]}
    path = tmp_path / "baseline.json"
    path.write_bytes(encode(script))
    session = start("synthetic", continuous=False)
    session.model.update(artifact=digest(script), context=8192, batch_tokens=8192)
    session.messages[0]["content"] += ' "leaf"\\🌿\n' * 512
    return Scripted(session.model, path), session


@pytest.mark.parametrize("interactive", [False, True])
def test_long_history_encoded_once_per_session_and_replayed(
    scripted, monkeypatch, interactive
):
    engine, session = scripted
    if not interactive:
        session.tools = {}
    expected = deepcopy(session)
    for text in engine.script["case"][: 2 if interactive else 1]:
        expected.apply(reply(expected, text))
    replay = deepcopy(session)
    seen = []

    def observe(value, **kwargs):
        if isinstance(value, list) and session.messages[0] in value:
            seen.append(len(value))
        return encode(value, **kwargs)

    monkeypatch.setattr(contracts, "encode", observe)
    monkeypatch.setattr(sessions, "encode", observe)
    run_batch(engine, [session])
    assert encode(session.record()) == encode(expected.record())
    assert seen == [1]
    replay.replay(session.record())
    assert seen == [1, 1]


@pytest.mark.parametrize("key", ["role", "content"])
def test_pending_count_and_generation_rebind_after_mutation(scripted, key):
    engine, session = scripted
    prior = count_inputs(engine, [session])[0]
    pending = engine.call([session], "generate")[0]
    session.messages[0][key] += " different"
    current = engine.call([session], "generate")[0]
    assert current == reply(session, engine.script["case"][0])
    assert current["rendered"] != prior["rendered"]
    assert count_inputs(engine, [session]) == [
        {key: current[key] for key in ("rendered", "input_tokens")}
    ]
    with pytest.raises(ValueError, match="simulated token or history"):
        session.apply(pending)
    with pytest.raises(ValueError, match="simulated token or history"):
        session.apply(dict(current, input_tokens=current["input_tokens"] + 1))
    session.apply(current)
    assert session.events[0]["history"] == current["rendered"]


def test_preflight_does_not_retain_history(scripted, tmp_path):
    engine, session = scripted
    with worker(
        session.model, tmp_path, "baseline", session.limits, preflight=True
    ) as preflight:
        counts = count_inputs(preflight, [session])
    assert session._prefix is None
    assert counts == count_inputs(engine, [session])
    session.model["context"] = counts[0]["input_tokens"] + session.model["output"] - 1
    run_batch(engine, [session])
    assert session.stop == "context" and not session.writes
