"""Offline contract checks for the hosted chat completion profile."""

import pytest

from invarlock.evidence_pack_contract import sha256_digest
from invarlock.workflows import hosted_wire
from invarlock.workflows.contracts import digest, encode


def _model(service="openai", reasoning=None):
    routed = service == "openrouter"
    settings = {
        "profile": "chat-completions-v1",
        "service": service,
        "request_model": "acme/example" if routed else "example",
        "response_model": "acme/example-2" if routed else "example-2",
        "route": "north" if routed else None,
        "response_provider": "North Text" if routed else None,
        "reasoning": reasoning,
        "input_overhead": 16,
        "max_request_bytes": 1024,
        "max_response_bytes": 1024,
        "timeout_seconds": 20,
    }
    return {
        "provider": "hosted_chat",
        "model": "label",
        "revision": "rev",
        "artifact": digest(settings),
        "settings": settings,
        "seed": 0,
        "context": 2048,
        "output": 32,
        "batch_tokens": 2048,
        "batch_size": 1,
    }


def _response():
    return {
        "object": "chat.completion",
        "id": "example-1",
        "model": "example-2",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "  café\n"},
            }
        ],
        "usage": {"prompt_tokens": 18, "completion_tokens": 3, "total_tokens": 21},
    }


def test_routed_completion_requires_both_declared_model_and_provider():
    model = _model("openrouter")
    reply = {**_response(), "model": "acme/example-2", "provider": "North Text"}
    for patch in ({"provider": "Other"}, {"provider": None}, {"model": "acme/example"}):
        with pytest.raises(ValueError):
            hosted_wire.parse_response(model, encode({**reply, **patch}))
    raw = encode(reply, newline=False)
    assert hosted_wire.parse_response(model, raw) == {
        "text": "  café\n",
        "finish": "stop",
        "input_tokens": 18,
        "output_tokens": 3,
        "response": sha256_digest(raw),
        "completion_id": digest(reply["id"]),
    }


@pytest.mark.parametrize("service", ["openai", "openrouter"])
@pytest.mark.parametrize("effort", [None, "none", "low"])
def test_only_visible_messages_and_pinned_service_parameters_cross_wire(
    service, effort
):
    from invarlock.workflows.sessions import opening, tool_messages

    model = _model(service, effort)
    case = {
        "prompt": "Read the title.",
        "tools": {"read": ["title"], "write": []},
        "initial": {"title": "café", "note": "private"},
    }
    messages = opening("Respond briefly.", case)
    messages += tool_messages(
        '{"call":"get","key":"title"}',
        {"ok": True, "observation": "café", "state": case["initial"]},
    )
    expected = {"messages": messages, "stream": False}
    if service == "openrouter":
        expected.update(
            model="acme/example",
            max_tokens=32,
            provider={
                "only": ["north"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
        )
        if effort is not None:
            expected["reasoning"] = {"effort": effort, "exclude": True}
    else:
        expected.update(model="example", max_completion_tokens=32)
        if effort is not None:
            expected["reasoning_effort"] = effort
    wire = hosted_wire.request(model, messages)
    assert wire == encode(expected, newline=False)
    assert b"private" not in wire
    assert hosted_wire.admission(model, messages) == {
        "input_tokens": len(wire) + 16,
        "rendered": sha256_digest(wire),
    }


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "system", "content": "answer"}],
        [{"role": "tool", "content": "data"}],
        [{"role": "user", "content": [{"text": "hello"}]}],
        [{"role": "user", "content": "hello", "state": {}}],
        [{"role": "user", "content": "\ud800"}],
        [{"role": "user", "content": "hello"}] * 2,
        [{"role": role, "content": "hello"} for role in ("user", "assistant")],
    ],
)
def test_rejects_malformed_history_and_unapproved_fields(messages):
    with pytest.raises(ValueError):
        hosted_wire.request(_model(), messages)


def test_bound_settings_required_before_encoding_or_parsing():
    model = _model()
    model["settings"]["request_model"] = "other"
    with pytest.raises(ValueError):
        hosted_wire.request(model, [{"role": "user", "content": "hello"}])
    with pytest.raises(ValueError):
        hosted_wire.parse_response(model, encode(_response()))


def test_limits_apply_to_exact_encoded_bytes():
    model = _model()
    messages = [{"role": "user", "content": "é\n"}]
    messages[0]["content"] += "x" * (1024 - len(hosted_wire.request(model, messages)))
    assert len(hosted_wire.request(model, messages)) == 1024
    messages[0]["content"] += "x"
    with pytest.raises(ValueError):
        hosted_wire.admission(model, messages)
    messages[0]["content"] = "x" * 1025
    with pytest.raises(ValueError):
        hosted_wire.request(model, messages)

    raw = encode(_response())
    padded = raw.ljust(1024)
    first = hosted_wire.parse_response(model, raw)
    assert hosted_wire.parse_response(model, padded) == {
        **first,
        "response": sha256_digest(padded),
    }
    with pytest.raises(ValueError):
        hosted_wire.parse_response(model, padded + b" ")


@pytest.mark.parametrize("text", ["", "partial\n"])
def test_length_preserves_exact_visible_text_and_usage_only(text):
    reply = _response()
    choice = reply["choices"][0]
    choice.update(finish_reason="length", native_finish_reason="max_tokens")
    choice["message"].update(
        content=text, reasoning="hidden", refusal=None, tool_calls=[]
    )
    reply["usage"] = {
        "prompt_tokens": 2016,
        "completion_tokens": 32,
        "total_tokens": 2048,
        "completion_tokens_details": {"reasoning_tokens": 30},
    }
    raw = encode(reply)
    assert hosted_wire.parse_response(_model(), raw) == {
        "text": text,
        "finish": "length",
        "input_tokens": 2016,
        "output_tokens": 32,
        "response": sha256_digest(raw),
        "completion_id": digest("example-1"),
    }


@pytest.mark.parametrize(
    ("part", "patch"),
    [
        ("reply", {"object": "chat.completion.chunk"}),
        ("reply", {"id": ""}),
        ("reply", {"id": "example\n"}),
        ("reply", {"provider": "unexpected"}),
        ("reply", {"model": None}),
        ("reply", {"choices": None}),
        ("reply", {"error": {"message": "invalid"}}),
        ("reply", {"output": ["other"]}),
        ("reply", {"message": {"content": "other"}}),
        ("reply", {"output_audio": "other"}),
        ("choice", {"index": False}),
        ("choice", {"index": 1}),
        ("choice", {"finish_reason": "content_filter"}),
        ("choice", {"native_finish_reason": "length"}),
        ("choice", {"message": None}),
        ("choice", {"delta": {}}),
        ("choice", {"text": "other"}),
        ("choice", {"output_text": "other"}),
        ("choice", {"content": "other"}),
        ("message", {"role": "tool"}),
        ("message", {"content": None}),
        ("message", {"content": [{"type": "text", "text": "other"}]}),
        ("message", {"content": " \n"}),
        ("message", {"text": "other"}),
        ("message", {"output_text": "other"}),
        ("message", {"output_audio": "other"}),
        ("message", {"choices": [{}]}),
        ("message", {"tool_calls": [{"id": "call"}]}),
        ("message", {"function_call": {}}),
        ("message", {"refusal": "declined"}),
        ("message", {"audio": {}}),
        ("message", {"images": [{}]}),
    ],
)
def test_rejects_unsupported_or_ambiguous_observations(part, patch):
    reply = _response()
    choice = reply["choices"][0]
    {"reply": reply, "choice": choice, "message": choice["message"]}[part].update(patch)
    with pytest.raises(ValueError):
        hosted_wire.parse_response(_model(), encode(reply))


def test_one_choice_and_reported_usage_required():
    reply = _response()
    reply["choices"] *= 2
    with pytest.raises(ValueError):
        hosted_wire.parse_response(_model(), encode(reply))
    reply["choices"].pop()
    del reply["usage"]
    with pytest.raises(ValueError):
        hosted_wire.parse_response(_model(), encode(reply))


@pytest.mark.parametrize(
    ("prompt", "completion", "total"),
    [
        (True, 2, 3),
        (2, 1.0, 3),
        (2, 1, 3.0),
        (0, 2, 2),
        (2, 0, 2),
        (1, 2, None),
        (1, 2, 4),
        (1, 33, 34),
        (2017, 1, 2018),
    ],
)
def test_service_usage_requires_exact_counts_and_full_reserve(
    prompt, completion, total
):
    reply = _response()
    reply["usage"] = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }
    with pytest.raises(ValueError):
        hosted_wire.parse_response(_model(), encode(reply))


def test_strict_json_failure_does_not_repeat_service_text():
    for raw in (b'{"opaque":0,"opaque":1}', b'{"opaque":NaN}', b"\xff", b"{}{}"):
        with pytest.raises(
            ValueError, match="^invalid hosted response JSON$"
        ) as caught:
            hosted_wire.parse_response(_model(), raw)
        assert caught.value.__context__ is caught.value.__cause__ is None
    with pytest.raises(ValueError):
        hosted_wire.parse_response(
            _model(), encode(_response()).replace(b"caf", b"\\ud800")
        )
