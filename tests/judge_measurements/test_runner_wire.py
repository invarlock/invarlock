"""Check the SDK inputs and outputs accepted for retained Inspect events."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from invarlock.judge_measurements import InspectJudgeError, render_request
from invarlock.judge_measurements._inspect_events import _project_event, _request_id
from invarlock.judge_measurements.contracts import canonical_payload
from tests.judge_measurements._support_runner import _set_attribute
from tests.judge_measurements._support_runner import inputs as inputs
from tests.judge_measurements._support_runner import sdk_event as sdk_event


def _project(inputs, event):
    record = inputs["baseline_run"]["records"][0]
    request = render_request(
        inputs["plan"], input_text=record["input"], answer=record["output"]
    )
    return _project_event(
        event,
        expected_request=request,
        options=inputs["options"],
        failure_status=None,
    )


def _provider_wire(inputs, event, provider):
    """Start from a consistent completed call before corrupting provider evidence."""
    grader = f"{provider}/approved-model"
    inputs["plan"]["judge"]["requested_model"] = grader
    inputs["options"] = replace(inputs["options"], grader=grader)
    event.model = grader
    identity = {
        "model": event.output.model,
        "id": event.output.metadata["request_id"],
    }
    if provider == "anthropic":
        response = {
            **identity,
            "role": "assistant",
            "content": [{"type": "text", "text": event.output.completion}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": event.output.usage.input_tokens,
                "output_tokens": event.output.usage.output_tokens,
            },
        }
    elif provider == "google":
        response = {
            "modelVersion": identity["model"],
            "responseId": identity["id"],
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": event.output.completion}],
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": event.output.usage.input_tokens,
                "candidatesTokenCount": event.output.usage.output_tokens,
            },
        }
    else:
        response = {
            **identity,
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": event.output.completion,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": event.output.usage.input_tokens,
                "completion_tokens": event.output.usage.output_tokens,
            },
        }
    record = inputs["baseline_run"]["records"][0]
    expected = render_request(
        inputs["plan"], input_text=record["input"], answer=record["output"]
    )
    messages = expected["messages"]
    config = expected["config"]
    if provider == "openai":
        event.call.request = {
            "model": "approved-model",
            "messages": [vars(message).copy() for message in event.input],
            "temperature": event.config.temperature,
            "top_p": event.config.top_p,
            "max_tokens": event.config.max_tokens,
        }
    elif provider == "anthropic":
        event.call.request = {
            "model": "approved-model",
            "messages": [
                message.copy() for message in messages if message["role"] != "system"
            ],
            "system": [
                {
                    "type": "text",
                    "text": message["content"],
                    "cache_control": {"type": "ephemeral"},
                }
                for message in messages
                if message["role"] == "system"
            ],
            "max_tokens": config["max_output_tokens"],
            "tools": [],
            "cache_control": {"type": "ephemeral"},
            "extra_headers": {"x-irid": "trace123"},
            "extra_body": {"temperature": float(config["temperature"])},
        }
    elif provider == "google":
        event.call.request = {
            "contents": [
                {"role": "user", "parts": [{"text": message["content"]}]}
                for message in messages
                if message["role"] != "system"
            ],
            "generation_config": {
                "candidateCount": 1,
                "httpOptions": {"headers": {"x-irid": "trace123"}},
                "maxOutputTokens": config["max_output_tokens"],
                "temperature": float(config["temperature"]),
                "thinkingConfig": {"includeThoughts": True},
                "topP": float(config["top_p"]),
            },
            "safety_settings": [
                {"category": category, "threshold": "BLOCK_NONE"}
                for category in (
                    "HARM_CATEGORY_CIVIC_INTEGRITY",
                    "HARM_CATEGORY_DANGEROUS_CONTENT",
                    "HARM_CATEGORY_HARASSMENT",
                    "HARM_CATEGORY_HATE_SPEECH",
                    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                )
            ],
            "system_instruction": [
                message["content"]
                for message in messages
                if message["role"] == "system"
            ]
            or None,
            "tool_config": None,
            "tools": None,
        }
    else:
        event.call.request = {
            "model": "approved-model",
            "messages": [message.copy() for message in messages],
            "temperature": float(config["temperature"]),
            "top_p": float(config["top_p"]),
            "max_tokens": config["max_output_tokens"],
            "extra_headers": {"x-irid": "trace123"},
        }
    event.call.response = response
    assert _project(inputs, event)["output"]["completion"] == event.output.completion
    return response


def _replace_wire_field(document, path, value):
    for key in path[:-1]:
        document = document[key]
    document[path[-1]] = value


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("input", 0, "content"), [{"image": "unsupported"}], "plain text"),
        (("input", 0, "role"), "tool", "plain text"),
        (("input",), None, "missing its input"),
        (("input", 0, "content"), "Unapproved prompt", "approved request"),
        (("model",), "other-judge", "approved grader"),
        (("tools",), [{"name": "search"}], "used tools"),
        (("tool_choice",), "auto", "unsupported tool choice"),
        (("retries",), 1, "SDK retries"),
        (("cache",), "reused", "used a cache"),
        (("call", "request"), None, "retain the provider request"),
        (("call", "response"), [], "response must be a JSON object"),
        (("output", "usage", "total_cost"), 0.0002, "reserved per-call amount"),
        (("output", "usage", "total_cost"), 0.0001001, "reserved per-call amount"),
        (("output", "usage", "total_cost"), float("nan"), "finite nonnegative"),
        (("output", "usage", "total_cost"), -1, "finite nonnegative"),
        (("output", "usage", "input_tokens"), 1.9, "nonnegative integers"),
        (("output", "usage", "output_tokens"), True, "nonnegative integers"),
        (("output", "usage", "input_tokens_cache_read"), -1, "nonnegative integers"),
        (
            ("output", "choices"),
            [SimpleNamespace(), SimpleNamespace()],
            "one completion",
        ),
        (
            ("output", "choices", 0, "message"),
            SimpleNamespace(tool_calls=["unrequested"]),
            "contains tool calls",
        ),
        (("config", "temperature"), 0.5, "changed generation settings"),
        (("config", "reasoning_effort"), "high", "changed generation settings"),
        (("config", "top_k"), 10, "hidden generation settings"),
    ],
)
def test_sdk_projection_rejects_unapproved_calls(
    inputs, sdk_event, path, value, message
):
    _set_attribute(sdk_event, path, value)
    with pytest.raises(InspectJudgeError, match=message):
        _project(inputs, sdk_event)


@pytest.mark.parametrize(
    "changed", ["model", "temperature", "reasoning_effort", "service_tier"]
)
def test_openai_wire_controls_are_checked_before_normalization(
    inputs, sdk_event, changed
):
    _provider_wire(inputs, sdk_event, "openai")
    if changed == "service_tier":
        sdk_event.call.response["service_tier"] = "priority"
    else:
        sdk_event.call.request[changed] = {
            "model": "changed-model",
            "temperature": 0.5,
            "reasoning_effort": "high",
        }[changed]
    with pytest.raises(InspectJudgeError, match="differs|service tier"):
        _project(inputs, sdk_event)


def test_sdk_projection_counts_cached_input_tokens_in_the_reservation(
    inputs, sdk_event
):
    sdk_event.output.usage.input_tokens_cache_read = 7
    sdk_event.output.usage.input_tokens_cache_write = 3
    projected = _project(inputs, sdk_event)
    assert projected["output"]["usage"] == {
        "input_tokens": sdk_event.output.usage.input_tokens + 10,
        "output_tokens": sdk_event.output.usage.output_tokens,
    }
    assert projected["output"]["request_id"] == sdk_event.output.metadata["request_id"]
    assert projected["call"]["response"] == {
        "format": "invarlock/judge-provider-response-v1",
        "content": sdk_event.output.completion,
        "model": sdk_event.output.model,
        "id": sdk_event.output.metadata["request_id"],
        "finish_reason": sdk_event.output.choices[0].stop_reason,
        "usage": projected["output"]["usage"],
    }
    assert projected["error"] is None


def test_provider_request_id_wins_over_conflicting_sdk_metadata(inputs, sdk_event):
    response = _provider_wire(inputs, sdk_event, "openai")
    sdk_event.output.metadata["request_id"] = "other-request"
    projected = _project(inputs, sdk_event)
    assert projected["call"]["response"]["id"] == response["id"]
    assert projected["output"]["request_id"] == response["id"]


def test_native_response_requires_text_before_output_conversion(inputs, sdk_event):
    _provider_wire(inputs, sdk_event, "google")
    sdk_event.output.completion = {"rating": "correct"}
    with pytest.raises(InspectJudgeError, match="output completion must be text"):
        _project(inputs, sdk_event)


@pytest.mark.parametrize("failure", ["provider_refusal", "event_error"])
def test_failed_sdk_projection_drops_private_error_details(inputs, sdk_event, failure):
    secret = "private-provider-error"
    sdk_event.call.response = {"error": secret}
    sdk_event.output.usage = None
    sdk_event.output.choices = []
    if failure == "provider_refusal":
        sdk_event.output.error = secret
    else:
        sdk_event.error = secret
    projected = _project(inputs, sdk_event)
    assert projected["error"]["status"] == (
        "refusal" if failure == "provider_refusal" else "timeout_ambiguous"
    )
    assert projected["call"]["response"] is None
    assert projected["output"]["usage"] is None
    assert projected["output"]["completion"] == ""
    assert secret.encode() not in canonical_payload(projected)


@pytest.mark.parametrize(
    ("response", "metadata", "expected"),
    [
        ({"id": "native-id", "request_id": "fallback"}, None, "native-id"),
        ({"id": "", "request_id": "fallback"}, None, "fallback"),
        ({"response_id": "google-id"}, None, "google-id"),
        ({"responseId": "google-camel-id"}, None, "google-camel-id"),
        ({"id": "x" * 257}, "metadata-id", "metadata-id"),
        (None, {"request_id": "metadata-id"}, "metadata-id"),
        (None, {"request_id": ""}, None),
        (None, {"request_id": 17}, None),
        (None, {"request_id": "x" * 257}, None),
    ],
)
def test_request_id_uses_only_bounded_available_metadata(response, metadata, expected):
    assert _request_id(response, SimpleNamespace(metadata=metadata)) == expected


def test_unparseable_provider_cost_is_rejected_before_retention(inputs, sdk_event):
    sdk_event.output.usage.total_cost = "not-a-number"
    with pytest.raises(InspectJudgeError, match="finite nonnegative"):
        _project(inputs, sdk_event)


@pytest.mark.parametrize(
    "provider,path,value,message",
    [
        ("anthropic", ("role",), "user", "unsupported shape"),
        ("anthropic", ("content",), {}, "unsupported shape"),
        ("anthropic", ("usage", "iterations"), [{"input_tokens": 1}], "iterations"),
        ("anthropic", ("content", 0), {"type": "tool_use"}, "unsupported content"),
        ("anthropic", ("content", 0, "text"), 7, "text is invalid"),
        ("anthropic", ("stop_reason",), "pause_turn", "finish reason"),
        ("anthropic", ("usage", "input_tokens"), True, "nonnegative integers"),
        ("anthropic", ("usage", "output_tokens"), -1, "nonnegative integers"),
        ("google", ("candidates",), [], "unsupported shape"),
        ("google", ("candidates",), [{}, {}], "unsupported shape"),
        ("google", ("usageMetadata",), None, "unsupported shape"),
        ("google", ("candidates", 0, "content", "role"), "user", "content is invalid"),
        ("google", ("candidates", 0, "content", "parts"), "text", "content is invalid"),
        (
            "google",
            ("candidates", 0, "content", "parts", 0),
            {"functionCall": {}},
            "unsupported content",
        ),
        (
            "google",
            ("candidates", 0, "content", "parts", 0, "text"),
            7,
            "text is invalid",
        ),
        (
            "google",
            ("candidates", 0, "finishReason"),
            "MALFORMED_FUNCTION_CALL",
            "finish reason",
        ),
        ("google", ("usageMetadata", "promptTokenCount"), "10", "nonnegative integers"),
        ("openrouter", ("choices",), None, "missing its completion"),
        ("openrouter", ("usage",), None, "missing its completion"),
    ],
)
def test_completed_call_rejects_malformed_provider_evidence(
    inputs, sdk_event, provider, path, value, message
):
    response = _provider_wire(inputs, sdk_event, provider)
    _replace_wire_field(response, path, value)
    with pytest.raises(InspectJudgeError, match=message):
        _project(inputs, sdk_event)


@pytest.mark.parametrize("corruption", ["missing_trace", "prefixed_model"])
def test_openrouter_requires_native_wire_route(inputs, sdk_event, corruption):
    _provider_wire(inputs, sdk_event, "openrouter")
    if corruption == "missing_trace":
        del sdk_event.call.request["extra_headers"]
        message = "headers"
    else:
        sdk_event.call.request["model"] = "openrouter/approved-model"
        message = "model differs"
    with pytest.raises(InspectJudgeError, match=message):
        _project(inputs, sdk_event)


def test_direct_openai_live_event_requires_native_sdk_request(inputs, sdk_event):
    _provider_wire(inputs, sdk_event, "openai")
    record = inputs["baseline_run"]["records"][0]
    sdk_event.call.request = render_request(
        inputs["plan"], input_text=record["input"], answer=record["output"]
    )
    with pytest.raises(InspectJudgeError, match="native SDK shape"):
        _project(inputs, sdk_event)


@pytest.mark.parametrize("provider", ["anthropic", "google"])
def test_private_reasoning_is_excluded_from_retained_judgment(
    inputs, sdk_event, provider
):
    response = _provider_wire(inputs, sdk_event, provider)
    if provider == "anthropic":
        response["content"][:0] = [
            {"type": "thinking", "thinking": "private reasoning"},
            {"type": "redacted_thinking", "data": "private signature"},
        ]
    else:
        response["candidates"][0]["content"]["parts"][:0] = [
            {"text": "private reasoning", "thought": True},
            {"thoughtSignature": "private signature"},
        ]
    projected = _project(inputs, sdk_event)
    assert projected["output"]["completion"] == sdk_event.output.completion
    assert b"private" not in canonical_payload(projected)


@pytest.mark.parametrize("trace", ["", "x" * 129, "é", "route=other", 1])
def test_trace_header_requires_a_bounded_ascii_identifier(inputs, sdk_event, trace):
    _provider_wire(inputs, sdk_event, "anthropic")
    sdk_event.call.request["extra_headers"]["x-irid"] = trace
    with pytest.raises(InspectJudgeError, match="invalid trace ID"):
        _project(inputs, sdk_event)


def test_google_safety_settings_must_cover_each_category_once(inputs, sdk_event):
    _provider_wire(inputs, sdk_event, "google")
    safety = sdk_event.call.request["safety_settings"]
    safety[-1] = safety[0].copy()
    with pytest.raises(InspectJudgeError, match="unsupported safety settings"):
        _project(inputs, sdk_event)


@pytest.mark.parametrize("provider", ["anthropic", "google"])
def test_account_for_cached_inputs_and_reasoning_in_native_usage(
    inputs, sdk_event, provider
):
    response = _provider_wire(inputs, sdk_event, provider)
    usage = sdk_event.output.usage
    expected = {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
    }
    if provider == "anthropic":
        response["usage"].update(
            cache_read_input_tokens=2, cache_creation_input_tokens=1
        )
    else:
        response["usageMetadata"]["thoughtsTokenCount"] = 3

    with pytest.raises(InspectJudgeError, match="usage contradicts its output"):
        _project(inputs, sdk_event)

    if provider == "anthropic":
        usage.input_tokens_cache_read = 2
        usage.input_tokens_cache_write = 1
        expected["input_tokens"] += 3
    else:
        usage.output_tokens += 3
        expected["output_tokens"] += 3
    projected = _project(inputs, sdk_event)
    assert projected["call"]["response"]["usage"] == expected
    assert projected["output"]["usage"] == expected
