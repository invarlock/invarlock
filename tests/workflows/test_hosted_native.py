"""Serial service calls must bind exactly one authorized function and reply."""

import json
from copy import deepcopy

import pytest

from invarlock.workflows import hosted_wire
from invarlock.workflows.contracts import digest, encode
from tests.workflows.test_hosted_wire import _model, _response


def native():
    model = _model("openrouter", "none")
    model["settings"].update(
        profile="openrouter-tools-v1",
        routing={"quantization": "fp8", "max_price": {"prompt": 1.25, "completion": 3}},
    )
    model["artifact"] = digest(model["settings"])
    return model


FUNCTIONS = [
    {
        "type": "function",
        "function": {
            "name": "inspect",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    }
]
CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "inspect", "arguments": "{  }"},
}
OPEN = [{"role": "user", "content": "Check availability."}]
ASSISTANT = {"role": "assistant", "content": None, "tool_calls": [CALL]}
RESULT = {"role": "tool", "tool_call_id": "call_1", "content": '{"available":true}'}


def completion():
    reply = {**_response(), "model": "acme/example-2", "provider": "North Text"}
    reply["choices"][0].update(message=deepcopy(ASSISTANT), finish_reason="tool_calls")
    return reply


def test_native_profile_is_exclusive_and_binds_routing_and_history():
    model = native()
    for patch in (
        {"profile": "chat-completions-v1"},
        {"reasoning": "high"},
        {
            "routing": {
                "max_price": {"prompt": -1, "completion": 3},
                "quantization": None,
            }
        },
        {"routing": {**model["settings"]["routing"], "allow_fallbacks": True}},
    ):
        settings = {**model["settings"], **patch}
        with pytest.raises(ValueError):
            hosted_wire.request(
                {**model, "settings": settings, "artifact": digest(settings)}, OPEN
            )
    for messages in (
        [*OPEN, ASSISTANT],
        [*OPEN, RESULT],
        [*OPEN, ASSISTANT, {**RESULT, "tool_call_id": "wrong"}],
        [*OPEN, ASSISTANT, RESULT, ASSISTANT, RESULT],
        [*OPEN, {**ASSISTANT, "secret": 1}, RESULT],
    ):
        with pytest.raises(ValueError):
            hosted_wire.request(model, messages, FUNCTIONS)
    messages = [*OPEN, ASSISTANT, RESULT]
    body = json.loads(hosted_wire.request(model, messages, FUNCTIONS))
    assert body["messages"] == messages
    assert body["tools"] == FUNCTIONS
    assert body["service_tier"] == "default"
    assert body["parallel_tool_calls"] is False and body["tool_choice"] == "auto"
    assert body["provider"] == {
        "order": ["north"],
        "only": ["north"],
        "quantizations": ["fp8"],
        "allow_fallbacks": False,
        "require_parameters": True,
        "max_price": {"prompt": 1.25, "completion": 3, "request": 0},
    }
    assert "tools" not in json.loads(hosted_wire.request(model, OPEN))


def test_serial_reply_requires_explicit_marker_and_exact_call():
    model = native()
    for patch in (
        {"content": ["not plain text"]},
        {"tool_calls": []},
        {"tool_calls": [CALL, CALL]},
        {"tool_calls": [{**CALL, "extra": 2}]},
        {"tool_calls": [{**CALL, "id": ""}]},
        {"tool_calls": [{**CALL, "function": {"name": "inspect", "arguments": {}}}]},
    ):
        reply = completion()
        reply["choices"][0]["message"].update(patch)
        with pytest.raises(ValueError):
            hosted_wire.parse_response(model, encode(reply))
    for patch in ({"provider": "Other"}, {"service_tier": "priority"}):
        with pytest.raises(ValueError):
            hosted_wire.parse_response(model, encode({**completion(), **patch}))
    with pytest.raises(ValueError):
        hosted_wire.parse_response(_model("openrouter"), encode(completion()))
    reply = hosted_wire.parse_response(model, encode(completion()))
    assert reply["finish"] == "tool_calls"
    assert reply["text"] == "{  }"
    assert reply["call"] == {"id": "call_1", "name": "inspect", "content": None}


def test_native_visible_preamble_and_serial_index_are_preserved():
    model = native()
    source = completion()
    message = source["choices"][0]["message"]
    message["content"] = "Checking the record.\n\n"
    for index in (True, 0.0, -1, 1, None):
        message["tool_calls"][0]["index"] = index
        with pytest.raises(ValueError):
            hosted_wire.parse_response(model, encode(source))
    message["tool_calls"][0]["index"] = 0
    parsed = hosted_wire.parse_response(model, encode(source))
    assert hosted_wire.assistant(parsed["call"], parsed["text"]) == message
    assert parsed["call"]["content"] == message["content"]
    source["choices"][0]["finish_reason"] = "stop"
    with pytest.raises(ValueError):
        hosted_wire.parse_response(model, encode(source))
    source["choices"][0]["finish_reason"] = "tool_calls"
    message["content"] = "\t" * 400
    model["settings"]["max_response_bytes"] = 4096
    model["artifact"] = digest(model["settings"])
    with pytest.raises(ValueError, match="metadata"):
        hosted_wire.parse_response(model, encode(source))


def test_fixed_cases_and_legacy_messages_cannot_smuggle_tools():
    from invarlock.workflows.hosted import check_turn

    model = native()
    for functions in ([], [{**FUNCTIONS[0], "simulator": "private"}]):
        with pytest.raises(ValueError):
            hosted_wire.request(model, OPEN, functions)
    with pytest.raises(ValueError):
        hosted_wire.request(_model("openrouter"), OPEN, FUNCTIONS)
    with pytest.raises(ValueError):
        hosted_wire.request(model, [*OPEN, ASSISTANT, RESULT])
    turn = hosted_wire.parse_response(model, encode(completion()))
    turn["service"] = {k: turn.pop(k) for k in ("call", "response", "completion_id")}
    for messages, functions in ((OPEN, None), ([*OPEN, ASSISTANT, RESULT], FUNCTIONS)):
        turn["rendered"] = hosted_wire.admission(model, messages, functions)["rendered"]
        with pytest.raises(
            ValueError, match="unexpected hosted tool call|repeated tool"
        ):
            check_turn(model, messages, turn, functions)
    settings = {
        **model["settings"],
        "routing": {**model["settings"]["routing"], "quantization": None},
    }
    fixed = {**model, "settings": settings, "artifact": digest(settings)}
    assert (
        "quantizations" not in json.loads(hosted_wire.request(fixed, OPEN))["provider"]
    )


def test_maximum_call_metadata_fits_each_reserved_turn():
    from invarlock.workflows import storage

    plan = {
        "format": "invarlock/workflow-plan-v2",
        "checkpoint_encoding": "replies-v1",
        "limits": {"turns": 64},
        "baseline": native(),
        "subject": _model("openrouter"),
    }
    addition = storage._reply_metadata(
        plan, "baseline", True
    ) - storage._reply_metadata(plan, "subject", True)
    reply = completion()
    call = reply["choices"][0]["message"]["tool_calls"][0]
    call["id"] = '"' * 256
    call["function"]["name"] = "a" * 96
    model = plan["baseline"]
    model["settings"]["max_response_bytes"] = 4096
    model["artifact"] = digest(model["settings"])
    parsed = hosted_wire.parse_response(model, encode(reply))
    assert 64 * len(encode({"call": parsed["call"]})) <= addition
    call["id"] += "x"
    with pytest.raises(ValueError):
        hosted_wire.parse_response(model, encode(reply))


def test_preflight_rejects_declarations_the_transport_cannot_send():
    declarations = deepcopy(FUNCTIONS)
    properties = declarations[0]["function"]["parameters"]["properties"]
    properties["authorization"] = {"type": "boolean"}
    with pytest.raises(ValueError, match="credential field"):
        hosted_wire.admission(native(), OPEN, declarations)
    properties["approved"] = properties.pop("authorization")
    assert hosted_wire.admission(native(), OPEN, declarations)["input_tokens"] > 0


def test_call_allowance_is_local_to_the_pinned_native_profile():
    model = native()
    model["settings"]["max_response_bytes"] = 131072
    for value in (None, True, 767, 1024.5, 65537):
        model["settings"]["max_call_metadata_bytes"] = value
        model["artifact"] = digest(model["settings"])
        with pytest.raises(ValueError):
            hosted_wire.request(model, OPEN, FUNCTIONS)
    for other in (_model("openrouter"), _model(), native()):
        other["settings"]["max_call_metadata_bytes"] = 2048
        other["artifact"] = digest(other["settings"])
        with pytest.raises(ValueError):
            hosted_wire.request(other, OPEN)
    model["settings"]["max_call_metadata_bytes"] = 65536
    with pytest.raises(ValueError):
        hosted_wire.request(model, OPEN, FUNCTIONS)
    model["artifact"] = digest(model["settings"])
    assert b"max_call_metadata_bytes" not in hosted_wire.request(model, OPEN, FUNCTIONS)


def test_extended_call_bound_applies_to_collection_history_and_replay():
    from invarlock.workflows import hosted, storage
    from invarlock.workflows.sessions import output_bytes

    old = native()
    old["settings"].update(max_request_bytes=8192, max_response_bytes=8192)
    old["artifact"] = digest(old["settings"])
    model = deepcopy(old)
    model["settings"]["max_call_metadata_bytes"] = 2048
    model["artifact"] = digest(model["settings"])
    plan = {
        "format": "invarlock/workflow-plan-v2",
        "checkpoint_encoding": "replies-v1",
        "limits": {"turns": 10},
        "baseline": old,
        "subject": model,
    }
    source = completion()
    message = source["choices"][0]["message"]
    message["tool_calls"][0]["index"] = 0
    marker = {"id": "call_1", "name": "inspect", "index": 0, "content": "é\t"}
    marker["content"] += "x" * (2048 - len(encode({"call": marker})))
    message["content"] = marker["content"]
    raw = encode(source)
    with pytest.raises(ValueError, match="metadata"):
        hosted_wire.parse_response(old, raw)
    wire = hosted_wire.request(old, OPEN, FUNCTIONS)
    assert wire == hosted_wire.request(model, OPEN, FUNCTIONS)
    rendered = hosted_wire.admission(model, OPEN, FUNCTIONS)["rendered"]
    reply = hosted.observed_reply(model, raw, rendered, 1)
    assert reply["service"]["call"] == marker
    assert output_bytes(reply) == len(marker["content"].encode()) + len(reply["text"])
    hosted.check_turn(model, OPEN, reply, FUNCTIONS)
    with pytest.raises(ValueError, match="metadata"):
        hosted.check_turn(old, OPEN, reply, FUNCTIONS)
    messages = [*OPEN, message, RESULT]
    assert (
        json.loads(hosted_wire.request(model, messages, FUNCTIONS))["messages"]
        == messages
    )
    with pytest.raises(ValueError, match="metadata"):
        hosted_wire.request(old, messages, FUNCTIONS)
    message["content"] += "x"
    with pytest.raises(ValueError, match="metadata"):
        hosted_wire.parse_response(model, encode(source))
    with pytest.raises(ValueError, match="metadata"):
        hosted_wire.request(model, messages, FUNCTIONS)
    extra = storage._reply_metadata(plan, "subject", True) - storage._reply_metadata(
        plan, "baseline", True
    )
    assert extra == 10 * (2048 - 768)
    assert storage._reply_metadata(plan, "subject", False) == storage._reply_metadata(
        plan, "baseline", False
    )
