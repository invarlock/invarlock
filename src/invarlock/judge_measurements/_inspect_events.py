"""Project live Inspect admissions and SDK events into retained records."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

from ._inspect_wire import _check_provider_wire_call, _check_wire_response, _token_count
from .collector import CollectionOptions, InspectJudgeError


def _expected_event_config(
    config: dict[str, Any], options: CollectionOptions
) -> dict[str, Any]:
    """Translate approved request settings into Inspect event fields."""
    return {
        "temperature": float(config["temperature"]),
        "top_p": float(config["top_p"]),
        "max_tokens": config["max_output_tokens"],
        "seed": config["seed"],
        "reasoning_effort": config["reasoning_effort"],
        "max_retries": 0,
        "timeout": options.request_timeout_seconds,
        "attempt_timeout": options.request_timeout_seconds,
        "max_connections": options.concurrency,
        "adaptive_connections": False,
        "num_choices": 1,
        "internal_tools": False,
        "parallel_tool_calls": False,
        "reasoning_summary": "none",
        "reasoning_history": "none",
        "cache": False,
        "batch": False,
    }


def _admission_event(
    *,
    trial_id: str,
    attempt: int,
    request: dict[str, Any],
    options: CollectionOptions,
) -> dict[str, Any]:
    config = request["config"]
    return {
        "event": "model",
        "uuid": f"admission-{trial_id}-{attempt}",
        "role": "grader",
        "model": options.grader,
        "input": request["messages"],
        "tools": [],
        "tool_choice": "none",
        "config": _expected_event_config(config, options),
        "retries": 0,
        "cache": None,
        "call": {"request": request, "response": None, "error": True},
        "output": {
            "model": None,
            "request_id": None,
            "finish_reason": None,
            "usage": None,
            "completion": "",
        },
        "error": {
            "status": "timeout_ambiguous",
            "code": "call-admitted",
            "message": "Call was admitted but no completed checkpoint was retained.",
        },
    }


def _request_id(response: Any, output: Any) -> str | None:
    for value in (
        response.get("id") if isinstance(response, dict) else None,
        response.get("request_id") if isinstance(response, dict) else None,
        response.get("response_id") if isinstance(response, dict) else None,
        response.get("responseId") if isinstance(response, dict) else None,
        getattr(output, "metadata", None),
    ):
        if isinstance(value, str) and 0 < len(value) <= 256:
            return value
        if isinstance(value, dict):
            candidate = value.get("request_id")
            if isinstance(candidate, str) and 0 < len(candidate) <= 256:
                return candidate
    return None


def _project_usage(usage: Any, options: CollectionOptions) -> dict[str, int] | None:
    if usage is None:
        return None
    input_tokens = _token_count(getattr(usage, "input_tokens", None))
    for name in ("input_tokens_cache_read", "input_tokens_cache_write"):
        input_tokens += _token_count(getattr(usage, name, None), optional=True)
    output_tokens = _token_count(getattr(usage, "output_tokens", None))

    total_cost = getattr(usage, "total_cost", None)
    if total_cost is not None:
        invalid_cost = "provider cost must be a finite nonnegative amount"
        try:
            cost = Decimal(str(total_cost)) * 1_000_000
        except InvalidOperation:
            raise InspectJudgeError(invalid_cost) from None
        if not cost.is_finite() or cost < 0:
            raise InspectJudgeError(invalid_cost)
        if cost > options.cost_microusd_per_call:
            raise InspectJudgeError(
                "provider cost exceeded the reserved per-call amount"
            )
    return {"input_tokens": input_tokens, "output_tokens": output_tokens}


def _project_event_config(
    event: Any, config: dict[str, Any], options: CollectionOptions
) -> dict[str, Any]:
    event_config = getattr(event, "config", None)
    projected_config = {
        name: getattr(event_config, name, None)
        for name in (
            "temperature",
            "top_p",
            "max_tokens",
            "seed",
            "reasoning_effort",
            "max_retries",
            "timeout",
            "attempt_timeout",
            "max_connections",
            "adaptive_connections",
            "num_choices",
            "internal_tools",
            "parallel_tool_calls",
            "reasoning_summary",
            "reasoning_history",
            "cache",
            "batch",
        )
    }
    expected_config = _expected_event_config(config, options)
    if projected_config != expected_config:
        raise InspectJudgeError("Inspect model event has changed generation settings")
    dump_config = getattr(event_config, "model_dump", None)
    retained_config = {
        key: value for key, value in expected_config.items() if value is not None
    }
    if dump_config is not None and dump_config(exclude_none=True) != retained_config:
        raise InspectJudgeError(
            "Inspect model event contains hidden generation settings"
        )
    return projected_config


def _project_event(
    event: Any,
    *,
    expected_request: dict[str, Any],
    options: CollectionOptions,
    failure_status: str | None,
    failure_error: dict[str, str] | None = None,
) -> dict[str, Any]:
    def public_message(message: Any) -> dict[str, str]:
        role = getattr(message, "role", None)
        content = getattr(message, "content", None)
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            raise InspectJudgeError("Inspect model input must use plain text messages")
        return {"role": role, "content": content}

    event_input = getattr(event, "input", None)
    if not isinstance(event_input, list):
        raise InspectJudgeError("Inspect model event is missing its input")
    projected_input = [public_message(message) for message in event_input]
    if projected_input != expected_request["messages"]:
        raise InspectJudgeError("Inspect model input differs from the approved request")
    event_model = getattr(event, "model", None)
    if event_model != options.grader:
        raise InspectJudgeError("Inspect model event differs from the approved grader")
    if getattr(event, "tools", None) != []:
        raise InspectJudgeError("Inspect model event used tools")
    tool_choice = getattr(event, "tool_choice", None)
    if tool_choice != "none":
        raise InspectJudgeError("Inspect model event used an unsupported tool choice")
    retries = getattr(event, "retries", 0)
    if retries not in (None, 0):
        raise InspectJudgeError("Inspect model event contains SDK retries")
    if getattr(event, "cache", None) is not None:
        raise InspectJudgeError("Inspect model event used a cache")
    output = getattr(event, "output", None)
    call = getattr(event, "call", None)
    call_request = getattr(call, "request", None)
    call_response = getattr(call, "response", None)
    call_error = getattr(call, "error", None)
    if not isinstance(call_request, dict):
        raise InspectJudgeError("Inspect did not retain the provider request")
    if call_response is not None and not isinstance(call_response, dict):
        raise InspectJudgeError("Inspect provider response must be a JSON object")
    _check_provider_wire_call(call_request, call_response, expected_request)
    projected_usage = _project_usage(getattr(output, "usage", None), options)
    resolved_model = getattr(output, "model", None)
    completion = getattr(output, "completion", "")
    stop_reason = None
    choices = getattr(output, "choices", None)
    if choices:
        if len(choices) != 1:
            raise InspectJudgeError("Inspect model output must contain one completion")
        message = getattr(choices[0], "message", None)
        if getattr(message, "tool_calls", None):
            raise InspectJudgeError("Inspect model output contains tool calls")
        stop_reason = getattr(choices[0], "stop_reason", None)
    event_error = getattr(event, "error", None)
    if failure_status is None and (
        event_error is not None or getattr(output, "error", None)
    ):
        failure_status = "timeout_ambiguous" if event_error is not None else "refusal"
    error = None
    if failure_status is not None:
        error = {
            "status": failure_status,
            **(
                failure_error
                or {
                    "code": "inspect-call-failed",
                    "message": "Inspect judge call did not complete",
                }
            ),
        }
        resolved_model = None
        projected_usage = None
        stop_reason = None
        call_response = None
        completion = ""
    config = expected_request["config"]
    projected_config = _project_event_config(event, config, options)
    retained_response = None
    if call_response is not None:
        _check_wire_response(
            call_response,
            {
                "completion": completion,
                "model": resolved_model,
                "request_id": _request_id(call_response, output),
                "finish_reason": stop_reason,
                "usage": projected_usage,
            },
            call_request,
            options.grader,
        )
        retained_response = {
            "format": "invarlock/judge-provider-response-v1",
            "content": completion if isinstance(completion, str) else str(completion),
            "model": resolved_model,
            "id": _request_id(call_response, output),
            "finish_reason": stop_reason,
            "usage": projected_usage,
        }
    return {
        "event": "model",
        "uuid": str(getattr(event, "uuid", None) or "missing-event-id"),
        "role": "grader",
        "model": event_model,
        "input": projected_input,
        "tools": [],
        "tool_choice": "none",
        "config": projected_config,
        "retries": 0,
        "cache": getattr(event, "cache", None),
        "call": {
            # Provider SDK wire shapes differ. The authenticated Inspect input,
            # config, and output are retained in one provider-neutral envelope;
            # raw transport objects are validated above but never become the
            # long-lived judge contract.
            "request": expected_request,
            "response": retained_response,
            "error": True if error is not None else call_error,
        },
        "output": {
            "model": resolved_model,
            "request_id": _request_id(call_response, output) if error is None else None,
            "finish_reason": stop_reason,
            "usage": projected_usage,
            "completion": completion
            if isinstance(completion, str)
            else str(completion),
        },
        "error": error,
    }
