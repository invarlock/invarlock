"""Bind Inspect provider requests and responses to the recorded model event."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from invarlock.evidence_pack_json import StrictJsonError, parse_json_bytes

from ._contract_support import JudgeMeasurementContractError, _fail, canonical_payload

_INSPECT_0_3_263_REASONING_EFFORTS = {
    "openai/gpt-5.6-sol": {"none", "low", "medium", "high", "xhigh", "max"},
    "openai/gpt-5.6-luna": {"none", "low", "medium", "high", "xhigh", "max"},
}


def _check_retained_provider_secrets(value: object) -> None:
    blocked = {
        "authorization",
        "api-key",
        "api_key",
        "apikey",
        "access_token",
        "secret",
    }
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            for key, child in current.items():
                folded = key.casefold() if isinstance(key, str) else ""
                if folded in blocked:
                    _fail("retained Inspect provider call contains a credential field")
                if folded in {"headers", "extra_headers", "http_headers"} and (
                    not isinstance(child, dict)
                    or not {item.casefold() for item in child} <= {"x-irid"}
                    or not all(
                        isinstance(item, str) and 0 < len(item) <= 128
                        for item in child.values()
                    )
                ):
                    _fail("retained Inspect provider call contains unsupported headers")
                stack.append(child)
        elif isinstance(current, list):
            stack.extend(current)


def _decode_inspect_completion(content: str, *, label: str) -> object:
    """Preserve malformed completions as text for deterministic replay."""
    try:
        return parse_json_bytes(content.encode("utf-8"), label=label)
    except StrictJsonError:
        return content


def _provider_completion(response: dict[str, Any]) -> object:
    if response.get("format") == "invarlock/judge-provider-response-v1":
        if set(response) != {
            "format",
            "content",
            "model",
            "id",
            "finish_reason",
            "usage",
        } or not isinstance(response.get("content"), str):
            _fail("retained normalized provider response has an unsupported shape")
        return _decode_inspect_completion(
            response["content"], label="provider completion"
        )
    if set(response) == {"rating"}:
        return response
    choices = response.get("choices")
    if (
        isinstance(choices, list)
        and len(choices) == 1
        and isinstance(choices[0], dict)
        and isinstance(choices[0].get("message"), dict)
        and isinstance(choices[0]["message"].get("content"), str)
    ):
        message = choices[0]["message"]
        if (
            message.get("role", "assistant") != "assistant"
            or message.get("refusal") not in (None, "")
            or message.get("tool_calls") not in (None, [])
            or message.get("function_call") is not None
        ):
            _fail(
                "retained Inspect provider response must be a tool-free assistant message without refusal"
            )
        return _decode_inspect_completion(
            message["content"], label="provider completion"
        )
    raise JudgeMeasurementContractError(
        "retained Inspect provider response uses an unsupported shape"
    )


def _check_native_inspect_controls(
    request: dict[str, Any],
    expected: dict[str, Any],
    *,
    gpt56_projection: bool = False,
) -> None:
    if gpt56_projection and (
        "temperature" in request
        or Decimal(str(expected["temperature"])) != Decimal(1)
        or "max_completion_tokens" not in request
    ):
        _fail("retained Inspect GPT-5.6 controls differ from its approved projection")
    for provider_key in ("temperature", "top_p"):
        if gpt56_projection and provider_key == "temperature":
            continue
        try:
            if type(request[provider_key]) not in (int, float):
                _fail("retained Inspect provider controls must be numeric")
            observed = Decimal(str(request[provider_key]))
            required = Decimal(str(expected[provider_key]))
        except (KeyError, TypeError, ValueError) as exc:
            raise JudgeMeasurementContractError(
                "retained Inspect provider config is incomplete"
            ) from exc
        if observed != required:
            _fail("retained Inspect provider config differs from the request")
    seed = request.get("seed")
    if seed != expected["seed"] or (seed is not None and type(seed) is not int):
        _fail("retained Inspect provider seed differs from the request")
    if len({"max_tokens", "max_completion_tokens"} & request.keys()) != 1:
        _fail("retained Inspect provider request must use one token limit")
    token_limit = request.get("max_tokens", request.get("max_completion_tokens"))
    if type(token_limit) is not int or token_limit != expected["max_output_tokens"]:
        _fail("retained Inspect provider token limit differs from the request")
    if type(request.get("n", 1)) is not int or request.get("n", 1) != 1:
        _fail("retained Inspect provider request must select one completion")
    reasoning_effort = expected["reasoning_effort"]
    if reasoning_effort is None:
        if request.get("reasoning_effort") is not None:
            _fail("retained Inspect provider reasoning effort differs from the request")
    elif request.get("reasoning_effort") != reasoning_effort:
        _fail("retained Inspect provider reasoning effort differs from the request")


def _check_response_identity(
    response: dict[str, Any], output: dict[str, Any], *, normalized: bool
) -> None:
    # A contradictory string identity takes precedence over a missing one.
    # Normalized responses must also match nullable model and request IDs.
    model = response.get("model")
    request_id = response.get("id")
    if isinstance(model, str) and model != output.get("model"):
        _fail("retained Inspect provider response contradicts its resolved model")
    if isinstance(request_id, str) and request_id != output.get("request_id"):
        _fail("retained Inspect provider response contradicts its request ID")
    if normalized:
        if model != output.get("model"):
            _fail("retained Inspect provider response contradicts its resolved model")
        if request_id != output.get("request_id"):
            _fail("retained Inspect provider response contradicts its request ID")


def _check_response_finish_reason(
    response: dict[str, Any], output: dict[str, Any], *, normalized: bool
) -> None:
    if normalized:
        if response.get("finish_reason") != output.get("finish_reason"):
            _fail("retained Inspect provider response contradicts its finish reason")
        return
    choices = response.get("choices")
    if isinstance(choices, list) and choices:
        # Chat Completions and Inspect use different names for token exhaustion.
        # Preserve the native value while checking the pinned interpretation;
        # tool-call endings remain unsupported by this tool-free profile.
        stop_reasons = {
            "stop": "stop",
            "length": "max_tokens",
            "content_filter": "content_filter",
        }
        finish_reason = choices[0].get("finish_reason")
        if (
            not isinstance(finish_reason, str)
            or finish_reason not in stop_reasons
            or stop_reasons[finish_reason] != output.get("finish_reason")
        ):
            _fail("retained Inspect provider response contradicts its finish reason")


def _check_response_usage(
    usage: object, projected_usage: object, *, normalized: bool
) -> None:
    if normalized and usage != projected_usage:
        _fail("retained Inspect provider usage contradicts its output")
    if isinstance(usage, dict) and isinstance(projected_usage, dict):
        input_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
        output_tokens = usage.get("completion_tokens", usage.get("output_tokens"))
        if input_tokens != projected_usage.get(
            "input_tokens"
        ) or output_tokens != projected_usage.get("output_tokens"):
            _fail("retained Inspect provider usage contradicts its output")


def _check_inspect_provider_response(
    *, response: object, output: dict[str, Any], request: dict[str, Any]
) -> None:
    if not isinstance(response, dict):
        _fail("completed retained Inspect provider response must be an object")
    normalized_response = (
        response.get("format") == "invarlock/judge-provider-response-v1"
    )
    if "service_tier" in request and response.get("service_tier") != "default":
        _fail("retained Inspect provider response contradicts its service tier")
    provider_completion = _provider_completion(response)
    completion = output.get("completion")
    if not isinstance(completion, str):
        _fail("retained Inspect output completion must be text")
    projected_completion = _decode_inspect_completion(
        completion, label="Inspect output completion"
    )
    if canonical_payload(provider_completion) != canonical_payload(
        projected_completion
    ):
        _fail("retained Inspect provider response contradicts its completion")
    _check_response_identity(response, output, normalized=normalized_response)
    _check_response_finish_reason(response, output, normalized=normalized_response)
    _check_response_usage(
        response.get("usage"), output.get("usage"), normalized=normalized_response
    )


def _check_inspect_provider_projection(
    *,
    call: dict[str, Any],
    output: dict[str, Any],
    normalized_request: dict[str, Any],
    completed: bool,
    inspect_version: object,
) -> None:
    request = call["request"]
    normalized = request.get("format") == "invarlock/judge-request-v1"
    # This is the qualified, version-bound SDK projection, not permission for
    # arbitrary role changes or missing sampling controls on other models.
    gpt56_projection = (
        not normalized
        and inspect_version == "0.3.263"
        and normalized_request["model"] in _INSPECT_0_3_263_REASONING_EFFORTS
    )
    if normalized:
        if canonical_payload(request) != canonical_payload(normalized_request):
            _fail(
                "retained Inspect normalized provider request differs from the request"
            )
    else:
        allowed_controls = {
            "model",
            "messages",
            "temperature",
            "top_p",
            "max_tokens",
            "max_completion_tokens",
            "seed",
            "reasoning_effort",
            "n",
            "tools",
            "tool_choice",
            "extra_headers",
            "service_tier",
        }
        if set(request) - allowed_controls:
            _fail("retained Inspect provider request contains unsupported controls")
        # Historical requests omitted this field. Preserve their exact bytes and
        # meaning; explicit new requests may select only standard processing.
        if "service_tier" in request and request["service_tier"] != "default":
            _fail("retained Inspect provider request has an unsupported service tier")
    messages = request.get("messages")
    if not isinstance(messages, list):
        _fail("retained Inspect provider request must contain chat messages")
    provider_messages: list[dict[str, str]] = []
    for message in messages:
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or not isinstance(message.get("role"), str)
            or not isinstance(message.get("content"), str)
        ):
            _fail("retained Inspect provider messages must be plain text")
        provider_messages.append(
            {"role": message["role"], "content": message["content"]}
        )
    expected_messages = normalized_request["messages"]
    if gpt56_projection:
        expected_messages = [
            {**message, "role": "developer"} if message["role"] == "system" else message
            for message in expected_messages
        ]
    if provider_messages != expected_messages:
        _fail("retained Inspect provider messages differ from the approved request")
    requested_model = normalized_request["model"]
    provider_model = request.get("model")
    if not isinstance(provider_model, str) or provider_model not in {
        requested_model,
        requested_model.split("/", 1)[-1],
    }:
        _fail("retained Inspect provider model differs from the approved request")
    expected = normalized_request["config"]
    if not normalized:
        _check_native_inspect_controls(
            request, expected, gpt56_projection=gpt56_projection
        )
    # Inspect 0.3.254 retains OpenAI's NOT_GIVEN values as JSON null. Both
    # absent/null and an empty list describe the same tool-free request.
    if request.get("tools") not in (None, []):
        _fail("retained Inspect provider request contains tools")
    if request.get("tool_choice") not in (None, "none"):
        _fail("retained Inspect provider request contains an unsupported tool choice")
    if not completed:
        return
    _check_inspect_provider_response(
        response=call["response"], output=output, request=request
    )
