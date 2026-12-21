"""Check retained Inspect events, trial bindings and collection budgets."""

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
from ._inspect_provider import (
    _INSPECT_0_3_263_REASONING_EFFORTS,
    _check_inspect_provider_projection,
    _check_retained_provider_secrets,
    _decode_inspect_completion,
)
from ._inspect_provider import (
    _check_inspect_provider_response as _check_inspect_provider_response,
)

INSPECT_SOURCE_PROFILE = "retained-inspect-model-events-v1"
INSPECT_SOURCE_FORMAT = "invarlock/retained-inspect-model-events-v1"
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
