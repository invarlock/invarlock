"""Typed permissions, alternate trajectories and offline observation replay."""

import copy
import json

import pytest

from invarlock.workflows.contracts import digest
from invarlock.workflows.grading import grade
from invarlock.workflows.sessions import Session, opening


def declaration(name, **properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "required": list(properties),
                "properties": properties,
            },
        },
    }


def table():
    return {
        "id": "morning",
        "prompt": "Reserve two seats and confirm.",
        "initial": {"status": "open", "label": "amber"},
        "tools": {
            "functions": [
                declaration("lookup"),
                declaration("reserve", seats={"type": "integer", "minimum": 1}),
            ],
            "simulator": {
                "kind": "table-v1",
                "rules": [
                    {
                        "name": "lookup",
                        "arguments": {},
                        "when": {},
                        "set": {},
                        "observation": {"available": 2},
                    },
                    {
                        "name": "reserve",
                        "arguments": {"seats": 2},
                        "when": {"status": "open"},
                        "set": {"status": "reserved"},
                        "observation": "confirmed",
                    },
                ],
            },
        },
        "grade": {
            "kind": "state",
            "goal": {"status": "reserved", "label": "amber"},
            "required_writes": ["status"],
            "answer": "done",
        },
    }


def start(case, **limits):
    return Session(
        "desk/order/morning",
        case,
        opening("Use the desk.", case),
        {
            "calls": 9,
            "turns": 10,
            "generated": 4096,
            "seconds": 10,
            "bytes": 16384,
            **limits,
        },
        {"provider": "synthetic", "output": 128, "context": 4096},
    )


def send(session, value):
    text = value if isinstance(value, str) else json.dumps(value)
    session.apply(
        {
            "text": text,
            "rendered": digest(session.messages),
            "finish": "stop",
            "elapsed_ms": 2,
            "input_tokens": sum(
                2 + len(m["content"].split()) for m in session.messages
            ),
            "output_tokens": len(text.split()),
        }
    )


LOOK = {"call": "lookup", "arguments": {}}
RESERVE = {"call": "reserve", "arguments": {"seats": 2}}


def test_opening_hides_goal_and_unobserved_state():
    v = table()
    alternate = copy.deepcopy(v)
    alternate["initial"]["label"] = "blue"
    alternate["tools"]["simulator"]["rules"][0]["observation"] = {"available": 0}
    assert opening("", alternate) == opening("", v)
    prompt = opening("", v)[0]["content"]
    assert "reserve" in prompt and "amber" not in prompt and "confirmed" not in prompt


@pytest.mark.parametrize("call", [LOOK, RESERVE], ids=["read", "write"])
@pytest.mark.parametrize("separator", ["\n\n", "\n\n\n", "\n\n\n\n"])
def test_two_identical_calls_in_one_reply_do_not_dispatch(call, separator):
    v = table()
    session = start(v)
    text = json.dumps(call)
    reply = text + separator + text
    send(session, reply)

    assert session.stop == "answer"
    row = session.record()
    (event,) = row["events"]
    assert event["reply"]["text"] == row["answer"] == reply
    assert "effect" not in event
    assert row["state"] == v["initial"] and row["writes"] == []
    assert grade(v["grade"], row["answer"], row) == 0
    start(v).replay(row)


def test_one_call_per_turn_observes_then_writes_once_and_replays():
    v = table()
    session = start(v)
    send(session, LOOK)
    assert session.stop is None and session.state == v["initial"]
    assert session.events[0]["effect"]["observation"] == {"available": 2}
    send(session, RESERVE)
    assert session.stop is None and session.state == v["grade"]["goal"]
    assert session.events[1]["effect"]["observation"] == "confirmed"
    send(session, "done")

    row = session.record()
    assert row["stop"] == "answer" and row["answer"] == "done"
    assert row["writes"] == ["status"]
    assert [event["effect"]["name"] for event in row["events"][:-1]] == [
        "lookup",
        "reserve",
    ]
    assert "effect" not in row["events"][-1]
    assert grade(v["grade"], row["answer"], row) == 1
    start(v).replay(row)


def test_same_goal_with_short_and_long_trajectories():
    v = table()
    for prefix in [[], [LOOK] * 8]:
        session = start(v)
        for action in [*prefix, RESERVE, "done"]:
            send(session, action)
        row = session.record()
        assert grade(v["grade"], "done", row) == 1
        assert row["events"][-2]["effect"]["observation"] == "confirmed"
        start(v).replay(row)
        row["events"][-2]["effect"]["observation"] = "unconfirmed"
        with pytest.raises(ValueError):
            start(v).replay(row)
    assert v["initial"]["status"] == "open"


def operator():
    v = table()
    v["tools"]["simulator"] = {
        "kind": "operator-v1",
        "identity": digest("reservation-simulator"),
        "observation_bytes": 2048,
    }
    v["initial"] = {"fixture": digest("two available"), "state": digest("open")}
    v["grade"].update(
        goal={**v["initial"], "state": digest("reserved")},
        required_writes=["state"],
    )
    return v


def handler(slot, fixture, history, name, arguments):
    assert fixture == digest("two available")
    reserved = any(step["name"] == "reserve" for step in history)
    success = name == "lookup" or (not reserved and arguments == {"seats": 2})
    if name == "reserve" and success:
        reserved = True
    return {
        "ok": success,
        "state": digest("reserved" if reserved else "open"),
        "observation": {"available": 0 if reserved else 2},
    }


def test_declaration_rejection():
    from invarlock.workflows.functions import validate

    v = table()
    validate(v)
    v["tools"]["functions"].append(declaration("lookup", note={"type": "string"}))
    with pytest.raises(ValueError, match="duplicate function"):
        validate(v)
    v = table()
    v["tools"]["functions"][0]["function"]["parameters"]["required"] = ["absent"]
    with pytest.raises(ValueError, match="undefined parameter"):
        validate(v)
    v = table()
    v["tools"]["functions"][1]["function"]["parameters"]["properties"]["seats"][
        "maximum"
    ] = 0
    with pytest.raises(ValueError, match="empty function"):
        validate(v)
    v = table()
    v["tools"]["simulator"]["rules"][0]["arguments"] = {"extra": 1}
    with pytest.raises(ValueError, match="outside declared"):
        validate(v)
    v = table()
    v["tools"]["simulator"]["rules"][0]["set"] = {"absent": "changed"}
    with pytest.raises(ValueError, match="undeclared transition"):
        validate(v)
    v = table()
    v["tools"]["simulator"]["rules"][0]["observation"] = "a" * 16384
    with pytest.raises(ValueError, match="oversized observation"):
        validate(v)
    v = table()
    v["grade"]["required_writes"] = ["label"]
    with pytest.raises(ValueError, match="unreachable"):
        validate(v)
    v = operator()
    v["initial"]["state"] = "wrong"
    with pytest.raises(ValueError, match="fixture or state"):
        validate(v)
    v = operator()
    v["grade"]["goal"]["state"] = "wrong"
    with pytest.raises(ValueError, match="unreachable"):
        validate(v)


def test_distinct_states_and_ambiguous_guards():
    from invarlock.workflows.functions import validate

    v = table()
    rules = v["tools"]["simulator"]["rules"]
    rules[0]["when"] = {"status": "open"}
    rules.append(
        {**rules[0], "when": {"status": "reserved"}, "observation": {"available": 0}}
    )
    validate(v)
    s = start(v)
    for action in [LOOK, RESERVE, LOOK, "done"]:
        send(s, action)
    assert [s.events[i]["effect"]["observation"]["available"] for i in [0, 2]] == [2, 0]
    rules.append({**rules[0], "when": {"label": "amber"}})
    with pytest.raises(ValueError, match="ambiguous"):
        validate(v)


@pytest.mark.parametrize(
    "bad",
    [
        {"call": "reserve", "arguments": {"seats": True}},
        {"call": "reserve", "arguments": {"seats": 2.0}},
        {"call": "reserve", "arguments": {"seats": 0}},
        {"call": "reserve", "arguments": {"seats": 3}},
        {"call": "reserve", "arguments": {"seats": 2, "extra": 1}},
        {"call": "lookup", "arguments": []},
        {"call": "lookup", "arguments": {}, "undeclared": True},
        {"call": "unknown", "arguments": {}},
        {"call": "set", "key": "status", "value": "reserved"},
    ],
)
def test_invalid_calls_do_not_gain_access(bad):
    v = table()
    s = start(v)
    send(s, bad)
    assert s.invalid and s.state == v["initial"] and s.writes == []
    send(s, RESERVE)
    send(s, "done")
    assert s.state == v["grade"]["goal"]
    assert not grade(v["grade"], "done", s.record())


def test_nested_array_contract():
    from invarlock.workflows.functions import validate

    v = table()
    nested = {
        "type": "array",
        "uniqueItems": True,
        "minItems": 1,
        "items": {
            "type": "array",
            "items": {"type": "string", "enum": ["red", "blue"]},
        },
    }
    v["tools"]["functions"].append(declaration("color", rows=nested))
    v["tools"]["simulator"]["rules"].append(
        {
            "name": "color",
            "arguments": {"rows": [["red"]]},
            "when": {},
            "set": {},
            "observation": "ok",
        }
    )
    validate(v)
    for value in ([], [["red"], ["red"]], [["violet"]], [["red"]]):
        s = start(v)
        send(s, {"call": "color", "arguments": {"rows": value}})
        assert s.invalid == (value != [["red"]])


def test_no_operator_code_loaded_from_evidence():
    from invarlock.workflows.functions import (
        calls,
        require_simulator,
        simulator,
        validate,
    )

    v = operator()
    validate(v)
    identity = v["tools"]["simulator"]["identity"]
    with pytest.raises(ValueError, match="unavailable"):
        require_simulator(v)
    with pytest.raises(ValueError, match="unavailable"):
        send(start(v), LOOK)
    with simulator(identity, handler):
        require_simulator(v)
        with pytest.raises(ValueError, match="duplicate"):
            with simulator(identity, handler):
                pytest.fail()
        s = start(v)
        for step in [LOOK, RESERVE, LOOK, "done"]:
            send(s, step)
        row = s.record()
        assert grade(v["grade"], "done", row)
        assert calls(row)[0] == {
            "name": "lookup",
            "arguments": {},
            "response": {"available": 2},
        }
        assert calls(row)[2]["response"] == {"available": 0}
        start(v).replay(row)
        missing = copy.deepcopy(row)
        del missing["events"][0]["witness"]
        with pytest.raises(ValueError):
            start(v).replay(missing)
    with pytest.raises(ValueError, match="unavailable"):
        require_simulator(v)
    start(v).replay(row)
    altered = copy.deepcopy(row)
    altered["events"][0]["witness"] = row["events"][2]["witness"]
    with pytest.raises(ValueError, match="simulator observation mismatch"):
        start(v).replay(altered)
    altered = copy.deepcopy(row)
    altered["events"][-1]["witness"] = row["events"][0]["witness"]
    with pytest.raises(ValueError, match="unexpected simulator"):
        start(v).replay(altered)
    with simulator(identity, lambda *args: {**handler(*args), "observation": False}):
        with pytest.raises(ValueError, match="simulator observation mismatch"):
            start(v).replay(row)


def test_simulator_permissions_and_budget():
    from invarlock.workflows.functions import simulator

    v = operator()
    spec = v["tools"]["simulator"]
    with simulator(spec["identity"], handler):
        s = start(v)
        send(s, {"call": "reserve", "arguments": {"seats": True}})
        assert s.invalid and not s.events[0].get("witness")
        send(s, RESERVE)
        send(s, RESERVE)
        send(s, "done")
        assert s.events[2]["witness"]["ok"] is False
        assert not grade(v["grade"], "done", s.record())
        assert s.events[2]["effect"]["before"] == s.events[2]["effect"]["after"]
        spec["observation_bytes"] = 20
        s = start(v)
        send(s, LOOK)
        with pytest.raises(ValueError, match="budget exceeded"):
            send(s, LOOK)
    with simulator(spec["identity"], lambda *args: {**handler(*args), "ok": False}):
        with pytest.raises(ValueError, match="invalid simulator state"):
            send(start(v), RESERVE)


def test_restart_and_compact_replay(tmp_path):
    from examples.workflow_review.generate import generate
    from invarlock.workflows import collect, expectations, preflight, publish, verify
    from invarlock.workflows.contracts import ROLES, encode, read
    from invarlock.workflows.functions import simulator
    from invarlock.workflows.schedule import session
    from invarlock.workflows.storage import expand

    path, trust, key = generate(
        tmp_path, selection=["actions"], compact=True, batch_size=1
    )
    plan = read(path)
    variants = plan["workflows"][0]["scenarios"][0]["variants"]
    for variant, test in zip(variants, [operator(), table()], strict=True):
        variant.update({k: v for k, v in test.items() if k != "id"})
    for side in ["baseline", "subject"]:
        target = tmp_path / (side + ".json")
        moves = [json.dumps(LOOK)] * (8 if side == "subject" else 0)
        script = {k: [*moves, json.dumps(RESERVE), "done"] for k in read(target)}
        target.write_bytes(encode(script))
        plan[side]["artifact"] = digest(script)
    plan["limits"].update(calls=9, turns=10, generated=10240)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    spec = variants[0]["tools"]["simulator"]
    journal = tmp_path / "journal"
    with simulator(spec["identity"], handler):
        assert preflight(path, trust)["tool_variants"] == 2
        assert not collect(path, trust, key, journal, "baseline", max_batches=1)[
            "complete"
        ]
        for role in ROLES:
            collect(path, trust, key, journal, role)
    pack = tmp_path / "pack"
    issued = publish(path, trust, key, journal, pack)
    verified = verify(pack, trust)
    assert verified == issued and verified["policy_result"] == "pass"
    checkpoint = read(pack / "baseline-000000.json")["body"]["rows"][0]
    assert checkpoint["witnesses"][0]["observation"] == {"available": 0}
    job = {"id": checkpoint["id"], "case": variants[0]}
    with simulator(spec["identity"], handler):
        del checkpoint["witnesses"]
        with pytest.raises(ValueError):
            expand(session(plan, "baseline", job), checkpoint)


def test_invalid_escaped_unicode_does_not_reach_an_operator():
    v = operator()
    v["tools"]["functions"][0] = declaration("lookup", key={"type": "string"})
    s = start(v)
    send(s, {"call": "lookup", "arguments": {"key": "\ud800"}})
    assert s.invalid and s.state == v["initial"]


@pytest.mark.parametrize("value", ["left\ud800", "\udfff", "ok \U0001f4da"])
def test_basic_write_preserves_replay_with_escaped_unicode(value):
    v = table()
    v["tools"] = {"read": ["status"], "write": ["status"]}
    session = start(v)
    call = {"call": "set", "key": "status", "value": value}
    send(session, call)
    send(session, {"call": "get", "key": "status"})
    send(session, "done")
    accepted = value.startswith("ok")
    assert session.events[0]["reply"]["text"] == json.dumps(call)
    assert session.events[0]["effect"]["ok"] is accepted
    assert session.invalid is not accepted
    assert session.writes == (["status"] if accepted else [])
    expected = value if accepted else v["initial"]["status"]
    assert session.events[1]["effect"]["observation"] == expected
    assert session.state["status"] == expected
    start(v).replay(session.record())


def test_plan_rejects_open_or_referenced_argument_rules(tmp_path):
    from examples.workflow_review.generate import generate
    from invarlock.workflows import expectations
    from invarlock.workflows.contracts import read, validate

    path, trust, _ = generate(tmp_path, selection=["actions"], compact=True)
    plan = read(path)
    pin = read(trust)["signer"]
    v = table()
    v.update(
        reference="",
        grade={"kind": "structured", "expected": {"ok": True}, "unordered": []},
    )
    plan["workflows"][0]["scenarios"][0]["variants"] = [v]
    validate(plan, expectations(plan, pin))
    params = v["tools"]["functions"][1]["function"]["parameters"]
    params["additionalProperties"] = True
    with pytest.raises(ValueError, match="invalid workflow plan"):
        validate(plan, expectations(plan, pin))
    params["additionalProperties"] = False
    params["properties"]["seats"] = {"$ref": "#/unknown"}
    with pytest.raises(ValueError, match="invalid workflow plan"):
        validate(plan, expectations(plan, pin))


@pytest.mark.parametrize("by_guard", [True, False])
def test_large_table_checks_canonical_arguments_only_for_candidates(
    monkeypatch, by_guard
):
    from invarlock.workflows import functions

    v = table()
    rules = v["tools"]["simulator"]["rules"]
    base = rules[-1]
    rules[:] = [
        {
            **base,
            "arguments": {"seats": 2 if by_guard else i + 1},
            "when": {"label": str(i)} if by_guard else {},
            "observation": str(i),
        }
        for i in range(256)
    ]
    v["initial"]["label"] = v["grade"]["goal"]["label"] = "255"
    functions.validate(v)
    original = functions.encode
    encoded = []

    def record(value):
        if isinstance(value, dict) and "seats" in value:
            encoded.append(value["seats"])
        return original(value)

    monkeypatch.setattr(functions, "encode", record)
    s = start(v)
    send(s, {"call": "reserve", "arguments": {"seats": 2 if by_guard else 256}})
    send(s, "done")
    row = s.record()
    assert row["events"][0]["effect"]["observation"] == "255"
    assert row["state"] == v["grade"]["goal"]
    start(v).replay(row)
    assert len(encoded) <= 4  # At most one argument pair per transition.
    changed = copy.deepcopy(row)
    changed["events"][0]["effect"]["observation"] = "254"
    with pytest.raises(ValueError, match="trace differs"):
        start(v).replay(changed)


@pytest.mark.parametrize("wrong", [0, -0.0])
def test_numeric_argument_equality_cannot_authorize_a_different_encoding(wrong):
    from invarlock.workflows import functions

    v = table()
    v["tools"]["functions"][1] = declaration("reserve", seats={"type": "number"})
    v["tools"]["simulator"]["rules"][1]["arguments"] = {"seats": 0.0}
    functions.validate(v)
    s = start(v)
    send(s, {"call": "reserve", "arguments": {"seats": wrong}})
    assert s.invalid and not s.writes and s.state == v["initial"]
    send(s, {"call": "reserve", "arguments": {"seats": 0.0}})
    send(s, "done")
    assert s.writes == ["status"] and s.state == v["grade"]["goal"]
    start(v).replay(s.record())
