"""Validate native provider calls captured by the pinned Inspect SDK."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from ._inspect_contract import (
    _INSPECT_BRIDGED_REASONING_TOKENS,
    _check_inspect_provider_projection,
    _check_inspect_provider_response,
)
from .collector import INSPECT_VERSION, InspectJudgeError
from .contracts import JudgeMeasurementContractError


def _check_openai_wire_call(
    request: dict[str, Any], response: Any, expected_request: dict[str, Any]
) -> None:
    try:
        _check_inspect_provider_projection(
            call={"request": request, "response": response},
            output={},
            normalized_request=expected_request,
            completed=False,
            inspect_version=INSPECT_VERSION,
        )
    except JudgeMeasurementContractError as exc:
        raise InspectJudgeError(str(exc)) from None
    if isinstance(response, dict) and response.get("service_tier") not in (
        None,
        "default",
    ):
        raise InspectJudgeError(
            "provider response contains an unsupported service tier"
        )


def _check_trace_headers(headers: Any) -> None:
    # Inspect adds this opaque tracing ID to each pinned provider call. It is
    # transport metadata, not an authorization to add provider routing headers.
    if not isinstance(headers, dict) or set(headers) != {"x-irid"}:
        raise InspectJudgeError("provider request contains unsupported headers")
    trace_id = headers["x-irid"]
    if (
        not isinstance(trace_id, str)
        or not 1 <= len(trace_id) <= 128
        or not trace_id.isascii()
        or not trace_id.isalnum()
    ):
        raise InspectJudgeError("provider request contains an invalid trace ID")


def _same_wire_number(value: Any, expected: Any) -> bool:
    return type(value) in (int, float) and Decimal(str(value)) == Decimal(str(expected))


def _check_anthropic_wire_call(
    request: dict[str, Any], expected_request: dict[str, Any]
) -> None:
    config = expected_request["config"]
    messages = expected_request["messages"]
    system = [message for message in messages if message["role"] == "system"]
    expected_system = [
        {
            "type": "text",
            "text": message["content"],
            "cache_control": {"type": "ephemeral"},
        }
        for message in system
    ]
    expected_messages = [
        message.copy() for message in messages if message["role"] != "system"
    ]
    assistant_positions = [
        index
        for index, message in enumerate(expected_messages)
        if message["role"] == "assistant"
    ]
    for index in assistant_positions:
        block: dict[str, Any] = {
            "type": "text",
            "text": expected_messages[index]["content"],
        }
        if index == assistant_positions[-1]:
            block["cache_control"] = {"type": "ephemeral"}
        expected_messages[index]["content"] = [block]
    reasoning_budget = _INSPECT_BRIDGED_REASONING_TOKENS.get(config["reasoning_effort"])
    expected_fields = {
        "cache_control",
        "extra_headers",
        "max_tokens",
        "messages",
        "model",
        "tools",
        "thinking" if reasoning_budget is not None else "extra_body",
    }
    if system:
        expected_fields.add("system")
    if (
        set(request) != expected_fields
        or request["model"] != expected_request["model"].split("/", 1)[1]
        or request["messages"] != expected_messages
        or (system and request["system"] != expected_system)
        or request["max_tokens"] != config["max_output_tokens"]
        or type(request["max_tokens"]) is not int
        or request["tools"] != []
        or request["cache_control"] != {"type": "ephemeral"}
    ):
        raise InspectJudgeError(
            "Anthropic provider request differs from the approved request"
        )
    headers = request["extra_headers"]
    if reasoning_budget is None:
        if (
            not isinstance(request["extra_body"], dict)
            or set(request["extra_body"]) != {"temperature"}
            or not _same_wire_number(
                request["extra_body"]["temperature"], config["temperature"]
            )
        ):
            raise InspectJudgeError(
                "Anthropic provider sampling differs from the approved request"
            )
        _check_trace_headers(headers)
    else:
        expected_betas = (
            ["output-128k-2025-02-19"] if config["max_output_tokens"] > 8192 else []
        ) + ["interleaved-thinking-2025-05-14"]
        if (
            request["thinking"]
            != {
                "type": "enabled",
                "budget_tokens": reasoning_budget,
                "display": "summarized",
            }
            or not isinstance(headers, dict)
            or set(headers) != {"x-irid", "anthropic-version", "anthropic-beta"}
            or headers["anthropic-version"] != "2023-06-01"
            or headers["anthropic-beta"] != ",".join(expected_betas)
        ):
            raise InspectJudgeError(
                "Anthropic provider reasoning differs from the approved request"
            )
        _check_trace_headers({"x-irid": headers["x-irid"]})


_GOOGLE_SAFETY_CATEGORIES = frozenset(
    {
        "HARM_CATEGORY_CIVIC_INTEGRITY",
        "HARM_CATEGORY_DANGEROUS_CONTENT",
        "HARM_CATEGORY_HARASSMENT",
        "HARM_CATEGORY_HATE_SPEECH",
        "HARM_CATEGORY_SEXUALLY_EXPLICIT",
    }
)


def _check_google_wire_call(
    request: dict[str, Any], expected_request: dict[str, Any]
) -> None:
    config = expected_request["config"]
    messages = expected_request["messages"]
    generation = request.get("generation_config")
    expected_contents = [
        {
            "role": "model" if message["role"] == "assistant" else "user",
            "parts": [{"text": message["content"]}],
        }
        for message in messages
        if message["role"] != "system"
    ]
    effort = config["reasoning_effort"]
    if effort == "none":
        expected_thinking = {"includeThoughts": False, "thinkingBudget": 0}
    elif effort in _INSPECT_BRIDGED_REASONING_TOKENS:
        expected_thinking = {
            "includeThoughts": True,
            "thinkingBudget": _INSPECT_BRIDGED_REASONING_TOKENS[effort],
        }
    else:
        expected_thinking = {"includeThoughts": True}
    if (
        set(request)
        != {
            "contents",
            "generation_config",
            "safety_settings",
            "system_instruction",
            "tool_config",
            "tools",
        }
        or request["contents"] != expected_contents
        or request["system_instruction"]
        != (
            [message["content"] for message in messages if message["role"] == "system"]
            or None
        )
        or request["tool_config"] is not None
        or request["tools"] is not None
        or not isinstance(generation, dict)
        or set(generation)
        != {
            "candidateCount",
            "httpOptions",
            "maxOutputTokens",
            "temperature",
            "thinkingConfig",
            "topP",
        }
        or type(generation["candidateCount"]) is not int
        or generation["candidateCount"] != 1
        or type(generation["maxOutputTokens"]) is not int
        or generation["maxOutputTokens"] != config["max_output_tokens"]
        or not _same_wire_number(generation["temperature"], config["temperature"])
        or not _same_wire_number(generation["topP"], config["top_p"])
        or generation["thinkingConfig"] != expected_thinking
        or not isinstance(generation["httpOptions"], dict)
        or set(generation["httpOptions"]) != {"headers"}
    ):
        raise InspectJudgeError(
            "Google provider request differs from the approved request"
        )
    _check_trace_headers(generation["httpOptions"]["headers"])
    safety = request["safety_settings"]
    if (
        not isinstance(safety, list)
        or len(safety) != len(_GOOGLE_SAFETY_CATEGORIES)
        or any(
            not isinstance(setting, dict)
            or set(setting) != {"category", "threshold"}
            or setting["threshold"] != "BLOCK_NONE"
            or not isinstance(setting["category"], str)
            for setting in safety
        )
        or {setting["category"] for setting in safety} != _GOOGLE_SAFETY_CATEGORIES
    ):
        raise InspectJudgeError(
            "Google provider request contains unsupported safety settings"
        )


def _check_provider_wire_call(
    request: dict[str, Any],
    response: Any,
    expected_request: dict[str, Any],
) -> None:
    provider = expected_request["model"].partition("/")[0]
    if (
        provider in {"openai", "anthropic", "google", "openrouter"}
        and request.get("format") == "invarlock/judge-request-v1"
    ):
        raise InspectJudgeError(
            f"{provider} live provider request must retain its native SDK shape"
        )
    if provider == "anthropic":
        _check_anthropic_wire_call(request, expected_request)
        return
    if provider == "google":
        _check_google_wire_call(request, expected_request)
        return

    _check_openai_wire_call(request, response, expected_request)
    if provider == "openrouter":
        if request.get("model") != expected_request["model"].split("/", 1)[1]:
            raise InspectJudgeError(
                "OpenRouter provider model differs from the approved request"
            )
        _check_trace_headers(request.get("extra_headers"))
    elif provider == "openai" and "extra_headers" in request:
        _check_trace_headers(request.get("extra_headers"))


def _token_count(
    value: object, *, optional: bool = False, source: str = "provider"
) -> int:
    if value is None and optional:
        return 0
    if type(value) is not int or value < 0:
        raise InspectJudgeError(f"{source} token usage must use nonnegative integers")
    return value


def _wire_tokens(usage: dict[str, Any], name: str, *, optional: bool = False) -> int:
    return _token_count(usage.get(name), optional=optional, source="provider response")


def _anthropic_wire_response(response: dict[str, Any]) -> dict[str, Any]:
    content = response.get("content")
    usage = response.get("usage")
    if (
        response.get("role") != "assistant"
        or not isinstance(content, list)
        or not isinstance(usage, dict)
    ):
        raise InspectJudgeError("Anthropic provider response has an unsupported shape")
    if usage.get("iterations"):
        raise InspectJudgeError(
            "Anthropic provider response contains unsupported iterations"
        )
    texts = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") not in {
            "text",
            "thinking",
            "redacted_thinking",
        }:
            raise InspectJudgeError(
                "Anthropic provider response contains unsupported content"
            )
        if part["type"] == "text":
            if not isinstance(part.get("text"), str):
                raise InspectJudgeError("Anthropic provider response text is invalid")
            texts.append(part["text"])
    reasons = {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "max_tokens",
        "refusal": "content_filter",
    }
    if response.get("stop_reason") not in reasons:
        raise InspectJudgeError(
            "Anthropic provider response finish reason is unsupported"
        )
    return {
        "format": "invarlock/judge-provider-response-v1",
        "content": "\n".join(texts),
        "model": response.get("model"),
        "id": response.get("id"),
        "finish_reason": reasons[response["stop_reason"]],
        "usage": {
            "input_tokens": _wire_tokens(usage, "input_tokens")
            + _wire_tokens(usage, "cache_read_input_tokens", optional=True)
            + _wire_tokens(usage, "cache_creation_input_tokens", optional=True),
            "output_tokens": _wire_tokens(usage, "output_tokens"),
        },
    }


def _google_wire_response(response: dict[str, Any]) -> dict[str, Any]:
    candidates = response.get("candidates")
    usage = response.get("usageMetadata")
    if (
        not isinstance(candidates, list)
        or len(candidates) != 1
        or not isinstance(candidates[0], dict)
        or not isinstance(usage, dict)
    ):
        raise InspectJudgeError("Google provider response has an unsupported shape")
    candidate = candidates[0]
    content = candidate.get("content") or {}
    if not isinstance(content, dict) or content.get("role") not in (None, "model"):
        raise InspectJudgeError("Google provider response content is invalid")
    parts = content.get("parts") or []
    if not isinstance(parts, list):
        raise InspectJudgeError("Google provider response content is invalid")
    texts = []
    for part in parts:
        if not isinstance(part, dict) or any(
            value is not None
            for key, value in part.items()
            if key not in {"text", "thought", "thoughtSignature"}
        ):
            raise InspectJudgeError(
                "Google provider response contains unsupported content"
            )
        if part.get("text") is not None:
            if not isinstance(part["text"], str):
                raise InspectJudgeError("Google provider response text is invalid")
            if part.get("thought") is not True:
                texts.append(part["text"])
    reasons = {
        "STOP": "stop",
        "MAX_TOKENS": "max_tokens",
        "SAFETY": "content_filter",
        "RECITATION": "content_filter",
        "BLOCKLIST": "content_filter",
        "PROHIBITED_CONTENT": "content_filter",
        "SPII": "content_filter",
    }
    reason = candidate.get("finishReason") or "STOP"
    if reason not in reasons:
        raise InspectJudgeError("Google provider response finish reason is unsupported")
    return {
        "format": "invarlock/judge-provider-response-v1",
        "content": "\n".join(texts),
        "model": response.get("modelVersion"),
        "id": response.get("responseId"),
        "finish_reason": reasons[reason],
        "usage": {
            "input_tokens": _wire_tokens(usage, "promptTokenCount"),
            "output_tokens": _wire_tokens(usage, "candidatesTokenCount", optional=True)
            + _wire_tokens(usage, "thoughtsTokenCount", optional=True),
        },
    }


def _check_wire_response(
    response: dict[str, Any],
    output: dict[str, Any],
    request: dict[str, Any],
    grader: str,
) -> None:
    provider = grader.partition("/")[0]
    if provider == "anthropic":
        response = _anthropic_wire_response(response)
        request = {}
    elif provider == "google":
        response = _google_wire_response(response)
        request = {}
    elif provider in {"openai", "openrouter"}:
        if not isinstance(response.get("choices"), list) or not isinstance(
            response.get("usage"), dict
        ):
            raise InspectJudgeError(
                "provider response is missing its completion or usage"
            )
        _wire_tokens(response["usage"], "prompt_tokens")
        _wire_tokens(response["usage"], "completion_tokens")
    try:
        _check_inspect_provider_response(
            response=response, output=output, request=request
        )
    except JudgeMeasurementContractError as exc:
        raise InspectJudgeError(str(exc)) from None
