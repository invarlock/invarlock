"""Check retained Inspect calls, provider responses and collection budgets."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, cast

from invarlock.evidence_pack_json import StrictJsonError, parse_json_bytes
from invarlock.judge_measurement_types import JudgeMeasurementPlan

from ._contract_support import (
    JUDGE_REQUEST_MAX_BYTES,
    JudgeMeasurementContractError,
    _bounded_canonical,
    _fail,
    canonical_payload,
)

INSPECT_SOURCE_PROFILE = "retained-inspect-model-events-v1"
INSPECT_SOURCE_FORMAT = "invarlock/retained-inspect-model-events-v1"
_INSPECT_0_3_263_REASONING_EFFORTS = {
    "openai/gpt-5.6-sol": {"none", "low", "medium", "high", "xhigh", "max"},
    "openai/gpt-5.6-luna": {"none", "low", "medium", "high", "xhigh", "max"},
}
_INSPECT_BRIDGED_REASONING_TOKENS = {
    "minimal": 2048,
    "low": 4096,
    "medium": 10000,
    "high": 16000,
    "xhigh": 32000,
    "max": 32000,
}


def _validate_inspect_grader(value: object) -> None:
    if (
        not isinstance(value, str)
        or not 0 < len(value) <= 256
        or any(part in value for part in (":", "@", "?", "#", "\\"))
        or any(ord(char) < 33 for char in value)
    ):
        _fail("grader must be an explicit model identity without URL credentials")


def _validate_inspect_plan_collection_identity(
    plan: JudgeMeasurementPlan, *, grader: object, inspect_version: object
) -> None:
    _validate_inspect_grader(grader)
    if grader != plan["judge"]["requested_model"]:
        _fail("grader differs from approved plan")
    if plan["judge"]["model_identity"]["kind"] != "hosted_api":
        _fail("local weight execution is not qualified by this adapter")
    provider = str(grader).partition("/")[0]
    config = plan["judge"]["config"]
    if provider in {"anthropic", "google"} and config["seed"] is not None:
        _fail(f"the pinned Inspect {provider} adapter does not support seed")
    if provider == "anthropic" and Decimal(config["top_p"]) != Decimal(1):
        _fail("the configured Anthropic profile requires top_p=1")
    effort = config["reasoning_effort"]
    if provider in {"anthropic", "google"} and effort not in (None, "none"):
        model_name = str(grader).split("/", 1)[1]
        supported = (
            model_name.startswith(
                ("claude-sonnet-4-5", "claude-opus-4-5", "claude-haiku-4-5")
            )
            if provider == "anthropic"
            else model_name.startswith("gemini-2.5-")
        )
        budget = _INSPECT_BRIDGED_REASONING_TOKENS.get(effort)
        if not supported or budget is None:
            _fail(
                f"the pinned Inspect {provider} reasoning effort is not qualified for this model"
            )
        if config["max_output_tokens"] <= budget:
            _fail(
                f"the pinned Inspect {provider} output limit must exceed its reasoning budget"
            )
    supported_efforts = _INSPECT_0_3_263_REASONING_EFFORTS.get(grader)
    if supported_efforts is not None:
        if (
            inspect_version != "0.3.263"
            or Decimal(config["temperature"]) != Decimal(1)
            or config["reasoning_effort"] not in supported_efforts
        ):
            _fail(
                f"{grader} requires Inspect 0.3.263, approved temperature 1, "
                "and a supported explicit reasoning_effort"
            )


def _check_retained_inspect_usage(
    usage: object,
    attempt_usage: object,
    *,
    completed: bool,
    maximum_input_tokens: int,
    maximum_output_tokens: int,
) -> None:
    if usage != attempt_usage:
        _fail("retained Inspect token usage does not match its attempt")
    if completed and usage is None:
        _fail("completed retained Inspect call requires token usage")
    if usage is None:
        return
    if not isinstance(usage, dict) or set(usage) != {
        "input_tokens",
        "output_tokens",
    }:
        _fail("retained Inspect token usage is invalid")
    for name, maximum in (
        ("input_tokens", maximum_input_tokens),
        ("output_tokens", maximum_output_tokens),
    ):
        count = usage[name]
        if type(count) is not int or not 0 <= count <= maximum:
            _fail(
                f"retained Inspect {name.replace('_', ' ')} exceeds its per-call reservation"
            )


def _check_retained_inspect_request(
    request: dict[str, Any], event: dict[str, Any], collection: dict[str, Any]
) -> dict[str, Any]:
    try:
        normalized_request = parse_json_bytes(
            request["text"].encode("utf-8"),
            label="retained Inspect normalized request",
        )
    except (KeyError, AttributeError, StrictJsonError) as exc:
        raise JudgeMeasurementContractError(
            "retained Inspect normalized request is invalid"
        ) from exc
    if (
        not isinstance(normalized_request, dict)
        or event.get("model") != normalized_request.get("model")
        or event.get("input") != normalized_request.get("messages")
    ):
        _fail("retained Inspect input differs from its normalized request")
    expected_config = normalized_request.get("config")
    observed_config = event.get("config")
    if not isinstance(expected_config, dict) or set(expected_config) != {
        "temperature",
        "top_p",
        "max_output_tokens",
        "seed",
        "reasoning_effort",
    }:
        _fail("retained Inspect normalized config must be an object")
    temperature_value = expected_config["temperature"]
    top_p_value = expected_config["top_p"]
    for value in (temperature_value, top_p_value):
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            _fail("retained Inspect normalized config is invalid")
    try:
        temperature = float(temperature_value)
        top_p = float(top_p_value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise JudgeMeasurementContractError(
            "retained Inspect normalized config is invalid"
        ) from exc
    timeout = collection.get("request_timeout_seconds")
    if observed_config != {
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": expected_config["max_output_tokens"],
        "seed": expected_config["seed"],
        "reasoning_effort": expected_config["reasoning_effort"],
        "max_retries": 0,
        "timeout": timeout,
        "attempt_timeout": timeout,
        "max_connections": collection.get("concurrency"),
        "adaptive_connections": False,
        "num_choices": 1,
        "internal_tools": False,
        "parallel_tool_calls": False,
        "reasoning_summary": "none",
        "reasoning_history": "none",
        "cache": False,
        "batch": False,
    }:
        _fail("retained Inspect generation config differs from its request")
    return normalized_request


def _check_retained_inspect_outcome(
    attempt: dict[str, Any],
    call: dict[str, Any],
    *,
    event_error: object,
    completed: bool,
) -> None:
    if completed:
        if (
            event_error is not None
            or call.get("error") not in (None, False)
            or not isinstance(call.get("response"), dict)
        ):
            _fail("completed retained Inspect call has an inconsistent outcome")
        return

    if (
        event_error is None
        or call.get("error") is not True
        or (
            call.get("response") is not None
            and not isinstance(call.get("response"), dict)
        )
    ):
        _fail("failed retained Inspect call has an inconsistent outcome")
    attempt_error = attempt.get("error")
    if (
        not isinstance(event_error, dict)
        or set(event_error) != {"status", "code", "message"}
        or event_error.get("status") != attempt.get("status")
        or not isinstance(attempt_error, dict)
        or {
            "code": event_error.get("code"),
            "message": event_error.get("message"),
        }
        != attempt_error
    ):
        _fail("retained Inspect error differs from its attempt")


def _check_retained_inspect_event(
    attempt: object, event: object, collection: dict[str, Any]
) -> None:
    if not isinstance(attempt, dict) or not isinstance(event, dict):
        _fail("retained Inspect attempts and events must be objects")
    required = {
        "event",
        "uuid",
        "role",
        "model",
        "input",
        "tools",
        "tool_choice",
        "config",
        "retries",
        "cache",
        "call",
        "output",
        "error",
    }
    if set(event) != required:
        _fail("retained Inspect model event has unsupported fields")
    mapping = attempt.get("source")
    output = event.get("output")
    call = event.get("call")
    request = attempt.get("request")
    if (
        not isinstance(mapping, dict)
        or event.get("event") != "model"
        or event.get("uuid") != mapping.get("model_event_id")
        or event.get("role") != "grader"
        or not isinstance(output, dict)
        or not isinstance(call, dict)
        or not isinstance(request, dict)
        or event.get("model") is None
    ):
        _fail("retained Inspect model event does not match its attempt")
    if set(output) != {
        "model",
        "request_id",
        "finish_reason",
        "usage",
        "completion",
    }:
        _fail("retained Inspect model output has unsupported fields")
    if (
        event.get("cache") is not None
        or type(event.get("retries")) is not int
        or event.get("retries") != 0
    ):
        _fail("retained Inspect model events cannot use cache or SDK retries")
    if event.get("tools") != [] or event.get("tool_choice") != "none":
        _fail("retained Inspect model events cannot use tools")

    normalized_request = _check_retained_inspect_request(request, event, collection)
    if set(call) != {"request", "response", "error"} or not isinstance(
        call.get("request"), dict
    ):
        _fail("retained Inspect provider call is incomplete")
    _bounded_canonical(call, JUDGE_REQUEST_MAX_BYTES, "retained Inspect provider call")
    _check_retained_provider_secrets(call)
    completed = attempt.get("status") == "completed"
    _check_inspect_provider_projection(
        call=call,
        output=output,
        normalized_request=normalized_request,
        completed=completed,
        inspect_version=collection.get("inspect_version"),
    )
    if output.get("model") != attempt.get("resolved_model"):
        _fail("retained Inspect resolved model does not match its attempt")
    response = attempt.get("response")
    _check_retained_inspect_usage(
        output.get("usage"),
        attempt.get("usage"),
        completed=completed,
        maximum_input_tokens=collection["input_tokens_per_call"],
        maximum_output_tokens=event["config"]["max_tokens"],
    )

    _check_retained_inspect_outcome(
        attempt, call, event_error=event.get("error"), completed=completed
    )

    if response is not None:
        completion = output.get("completion")
        decoded_completion = (
            _decode_inspect_completion(completion, label="Inspect model completion")
            if isinstance(completion, str)
            else completion
        )
        if canonical_payload(decoded_completion).decode("utf-8") != response.get(
            "text"
        ):
            _fail("retained Inspect completion does not match its attempt")
    if output.get("request_id") != attempt.get("request_id") or output.get(
        "finish_reason"
    ) != attempt.get("finish_reason"):
        _fail("retained Inspect output metadata does not match its attempt")


def _inspect_source_trials(decoded: dict[str, Any]) -> list[dict[str, Any]]:
    if set(decoded) != {"format", "inspect_version", "collection", "records"}:
        _fail("retained Inspect source has an unsupported shape")
    if (
        decoded["format"] != INSPECT_SOURCE_FORMAT
        or not isinstance(decoded["inspect_version"], str)
        or decoded["inspect_version"] not in {"0.3.254", "0.3.263"}
        or not isinstance(decoded["records"], list)
    ):
        _fail("retained Inspect source has an unsupported profile")
    trials: list[dict[str, Any]] = []
    collection = decoded["collection"]
    required_collection = {
        "grader",
        "inspect_version",
        "profile",
        "epochs",
        "log_model_api",
        "log_samples",
        "sdk_max_retries",
        "tools",
        "concurrency",
        "requests_per_minute",
        "request_timeout_seconds",
        "max_calls",
        "max_input_tokens",
        "max_output_tokens",
        "max_cost_microusd",
        "input_tokens_per_call",
        "cost_microusd_per_call",
    }
    if not isinstance(collection, dict) or set(collection) != required_collection:
        _fail("retained Inspect collection options must be an object")
    grader = collection["grader"]
    if (
        not isinstance(grader, str)
        or not 0 < len(grader) <= 256
        or any(part in grader for part in (":", "@", "?", "#", "\\"))
        or any(ord(char) < 33 for char in grader)
        or collection["inspect_version"] != decoded["inspect_version"]
        or collection["profile"] != "inspect-text-frozen-answer-v1"
        or collection["epochs"] != 1
        or type(collection["epochs"]) is not int
        or collection["log_model_api"] is not True
        or collection["log_samples"] is not True
        or collection["sdk_max_retries"] != 0
        or type(collection["sdk_max_retries"]) is not int
        or collection["tools"] is not False
    ):
        _fail("retained Inspect collection configuration is unsupported")
    for name, maximum in (
        ("concurrency", 32),
        ("requests_per_minute", 10000),
        ("request_timeout_seconds", 3600),
        ("max_calls", 600000),
        ("max_input_tokens", 10**12),
        ("max_output_tokens", 10**12),
        ("max_cost_microusd", 10**12),
        ("input_tokens_per_call", 1048576),
        ("cost_microusd_per_call", 10**9),
    ):
        value = collection[name]
        if type(value) is not int or not 1 <= value <= maximum:
            _fail(f"retained Inspect {name} is outside its supported range")
    spent_calls = 0
    reserved_output_tokens = 0
    for record in decoded["records"]:
        if not isinstance(record, dict) or set(record) != {"trial", "events"}:
            _fail("retained Inspect records must contain one trial and its events")
        trial = record["trial"]
        events = record["events"]
        if (
            not isinstance(trial, dict)
            or not isinstance(trial.get("attempts"), list)
            or not isinstance(events, list)
            or len(events) != len(trial["attempts"])
        ):
            _fail("retained Inspect event count must match the trial attempts")
        for attempt, event in zip(trial["attempts"], events, strict=True):
            _check_retained_inspect_event(attempt, event, collection)
            spent_calls += 1
            reserved_output_tokens += event["config"]["max_tokens"]
        trials.append(trial)
    if (
        spent_calls > collection["max_calls"]
        or spent_calls * collection["input_tokens_per_call"]
        > collection["max_input_tokens"]
        or reserved_output_tokens > collection["max_output_tokens"]
        or spent_calls * collection["cost_microusd_per_call"]
        > collection["max_cost_microusd"]
    ):
        _fail("retained Inspect calls exceed their declared resource reservations")
    return trials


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
    if isinstance(response.get("model"), str) and response["model"] != output.get(
        "model"
    ):
        _fail("retained Inspect provider response contradicts its resolved model")
    if isinstance(response.get("id"), str) and response["id"] != output.get(
        "request_id"
    ):
        _fail("retained Inspect provider response contradicts its request ID")
    if normalized_response:
        if response.get("model") != output.get("model"):
            _fail("retained Inspect provider response contradicts its resolved model")
        if response.get("id") != output.get("request_id"):
            _fail("retained Inspect provider response contradicts its request ID")
        if response.get("finish_reason") != output.get("finish_reason"):
            _fail("retained Inspect provider response contradicts its finish reason")
        if response.get("usage") != output.get("usage"):
            _fail("retained Inspect provider usage contradicts its output")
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
    usage = response.get("usage")
    projected_usage = output.get("usage")
    if isinstance(usage, dict) and isinstance(projected_usage, dict):
        input_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
        output_tokens = usage.get("completion_tokens", usage.get("output_tokens"))
        if input_tokens != projected_usage.get(
            "input_tokens"
        ) or output_tokens != projected_usage.get("output_tokens"):
            _fail("retained Inspect provider usage contradicts its output")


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


def _check_inspect_shard_budgets(
    inspect_collections: list[dict[str, Any]],
    replayed: dict[str, dict[str, Any]],
    plan_raw: dict[str, Any],
) -> None:
    if not inspect_collections:
        return
    collection = inspect_collections[0]
    if any(item != collection for item in inspect_collections[1:]):
        _fail("retained Inspect shards must bind the same collection options")
    _validate_inspect_plan_collection_identity(
        cast(JudgeMeasurementPlan, plan_raw),
        grader=collection["grader"],
        inspect_version=collection["inspect_version"],
    )
    spent_calls = sum(len(trial["attempts"]) for trial in replayed.values())
    if (
        spent_calls > collection["max_calls"]
        or spent_calls * collection["input_tokens_per_call"]
        > collection["max_input_tokens"]
        or spent_calls * plan_raw["judge"]["config"]["max_output_tokens"]
        > collection["max_output_tokens"]
        or spent_calls * collection["cost_microusd_per_call"]
        > collection["max_cost_microusd"]
    ):
        _fail("retained Inspect shards exceed their aggregate resource reservations")
