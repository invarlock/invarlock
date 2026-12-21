"""Exercise offline Inspect replay without importing the optional collector SDK."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from invarlock.judge_measurements import contracts as c
from invarlock.judge_measurements._inspect_contract import (
    _check_retained_inspect_event,
    _check_retained_inspect_usage,
)
from tests.judge_measurements.support import (
    _bundle,
    _measurements,
    _plan,
    _retain,
    _run,
    _runs,
)


@pytest.fixture
def retained():
    exported = json.loads(
        (
            Path(__file__).parents[2]
            / "examples/judge-measurements/inspect-export.json"
        ).read_text()
    )
    measurements = _measurements()
    measurements["source_profile"] = "retained-inspect-model-events-v1"
    measurements["sources"][0]["profile"] = measurements["source_profile"]
    records = []
    for trial, sample in zip(measurements["trials"], exported["samples"], strict=True):
        event = copy.deepcopy(sample["events"][0])
        attempt = trial["attempts"][0]
        event["uuid"] = attempt["source"]["model_event_id"]
        event["output"].update(
            model=attempt["resolved_model"],
            request_id=attempt["request_id"],
            usage=copy.deepcopy(attempt["usage"]),
        )
        records.append({"trial": trial, "events": [event]})
    source = {
        "format": c.INSPECT_SOURCE_FORMAT,
        "inspect_version": exported["inspect_version"],
        "collection": exported["collection"],
        "records": records,
    }
    return measurements, source


def source_content(source):
    payload = c.canonical_payload(source)
    return {
        "content": payload.decode(),
        "byte_size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def replay(retained):
    measurements, source = retained
    measurements["sources"][0].update(source_content(source))
    c.validate_measurements(
        measurements,
        _plan(),
        baseline_run=_run("baseline"),
        subject_run=_run("subject"),
    )


def event_parts(retained):
    source = retained[1]
    record = source["records"][0]
    return record["trial"]["attempts"][0], record["events"][0], source["collection"]


def set_path(value, path, replacement):
    keys = path.split(".")
    for key in keys[:-1]:
        value = value[int(key)] if isinstance(value, list) else value[key]
    key = int(keys[-1]) if isinstance(value, list) else keys[-1]
    value[key] = replacement


def native(event):
    normalized = event["call"]["request"]
    config = normalized["config"]
    event["call"]["request"] = {
        "model": normalized["model"],
        "messages": copy.deepcopy(normalized["messages"]),
        "temperature": float(config["temperature"]),
        "top_p": float(config["top_p"]),
        "max_tokens": config["max_output_tokens"],
        "seed": config["seed"],
        "reasoning_effort": config["reasoning_effort"],
        "n": 1,
    }
    output = event["output"]
    event["call"]["response"] = {
        "model": output["model"],
        "id": output["request_id"],
        "choices": [
            {"message": {"content": output["completion"]}, "finish_reason": "stop"}
        ],
        "usage": {
            "prompt_tokens": output["usage"]["input_tokens"],
            "completion_tokens": output["usage"]["output_tokens"],
        },
    }
    return event["call"]


def normalized_response(event):
    output = event["output"]
    event["call"]["response"] = {
        "format": "invarlock/judge-provider-response-v1",
        "content": output["completion"],
        "model": output["model"],
        "id": output["request_id"],
        "finish_reason": output["finish_reason"],
        "usage": copy.deepcopy(output["usage"]),
    }
    return event["call"]["response"]


def test_retained_inspect_normalized_and_native_events_replay_in_core(retained):
    replay(retained)
    for record in retained[1]["records"]:
        call = native(record["events"][0])
        call["request"].update(
            tools=None, tool_choice=None, extra_headers={"x-irid": "correlation"}
        )
    replay(retained)


def test_provider_neutral_responses_replay_and_bind_output_metadata(retained):
    for record in retained[1]["records"]:
        normalized_response(record["events"][0])
    replay(retained)

    response = retained[1]["records"][0]["events"][0]["call"]["response"]
    response["model"] = "different-model"
    with pytest.raises(c.JudgeMeasurementContractError, match="resolved model"):
        replay(retained)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("unknown", None, "unsupported shape"),
        ("model", None, "resolved model"),
        ("id", None, "request ID"),
        ("usage.input_tokens", 36, "usage contradicts"),
        ("usage.output_tokens", 6, "usage contradicts"),
    ],
)
def test_normalized_response_must_preserve_provider_identity_and_usage(
    retained, field, value, message
):
    _, event, _ = event_parts(retained)
    response = normalized_response(event)
    set_path(response, field, value)
    with pytest.raises(c.JudgeMeasurementContractError, match=message):
        replay(retained)


@pytest.mark.parametrize(
    "field,value",
    [
        ("role", "tool"),
        ("role", None),
        ("refusal", "Cannot judge this answer"),
        ("refusal", False),
        ("tool_calls", [{"type": "function", "function": {"name": "lookup"}}]),
        ("tool_calls", {}),
        ("function_call", {"name": "lookup", "arguments": "{}"}),
    ],
)
def test_rating_content_cannot_hide_unsupported_provider_outcomes(
    retained, field, value
):
    _, event, _ = event_parts(retained)
    call = native(event)
    call["response"]["choices"][0]["message"][field] = value
    with pytest.raises(c.JudgeMeasurementContractError, match="provider response"):
        replay(retained)


def test_explicit_empty_provider_fields_preserve_completed_ratings(retained):
    for record in retained[1]["records"]:
        call = native(record["events"][0])
        call["response"]["choices"][0]["message"].update(
            role="assistant", refusal=None, tool_calls=[], function_call=None
        )
    replay(retained)


def test_explicit_standard_tier_replays_without_rewriting_historical_events(retained):
    for record in retained[1]["records"]:
        native(record["events"][0])
    historical = c.canonical_payload(retained[1])
    replay(retained)
    assert c.canonical_payload(retained[1]) == historical
    call = retained[1]["records"][0]["events"][0]["call"]
    call["request"]["service_tier"] = "default"
    call["response"]["service_tier"] = "default"
    replay(retained)


@pytest.mark.parametrize("tier", [None, "auto", "priority", "flex", "ultrafast"])
@pytest.mark.parametrize("side", ["request", "response"])
def test_core_rejects_nonstandard_service_tiers(retained, tier, side):
    _, event, _ = event_parts(retained)
    call = native(event)
    call["request"]["service_tier"] = "default"
    call["response"]["service_tier"] = "default"
    call[side]["service_tier"] = tier
    with pytest.raises(c.JudgeMeasurementContractError, match="service tier"):
        replay(retained)


@pytest.mark.parametrize(
    "path,value,message",
    [
        ("extra", True, "unsupported fields"),
        ("uuid", "other-event", "does not match"),
        ("role", "solver", "does not match"),
        ("output", {}, "unsupported fields"),
        ("cache", "cache-key", "cache or SDK retries"),
        ("retries", 1, "cache or SDK retries"),
        ("tools", ["tool"], "cannot use tools"),
        ("tool_choice", "auto", "cannot use tools"),
        ("input", [], "input differs"),
        ("model", "other-model", "input differs"),
        ("config.temperature", 1, "generation config differs"),
        ("call", {"request": {}}, "call is incomplete"),
        ("call.request", [], "call is incomplete"),
        ("output.model", "different", "resolved model does not match"),
        ("output.usage.input_tokens", 34, "usage does not match"),
        ("call.error", True, "inconsistent outcome"),
        ("error", {"status": "cancelled"}, "inconsistent outcome"),
        ("output.request_id", "different", "metadata does not match"),
        ("output.finish_reason", "max_tokens", "metadata does not match"),
        ("call.request.config.top_p", "0.5", "normalized provider request differs"),
        ("call.response", {"rating": "incorrect"}, "contradicts its completion"),
        ("call.response", {"unsupported": True}, "unsupported shape"),
        ("call.response", None, "response must be an object"),
        ("output.completion", None, "completion must be text"),
        ("call.response.Authorization", "credential", "credential field"),
        ("call.request.extra_headers", {"cookie": "secret"}, "unsupported headers"),
    ],
)
def test_retained_event_contradictions_fail_before_analysis(
    retained, path, value, message
):
    attempt, event, collection = event_parts(retained)
    set_path(event, path, value)
    with pytest.raises(c.JudgeMeasurementContractError, match=message):
        _check_retained_inspect_event(attempt, event, collection)


@pytest.mark.parametrize(
    "normalized_request,message",
    [
        ({}, "normalized request is invalid"),
        ({"text": "{"}, "normalized request is invalid"),
        ({"text": "[]"}, "input differs"),
    ],
)
def test_retained_event_requires_a_decodable_normalized_request(
    retained, normalized_request, message
):
    attempt, event, collection = event_parts(retained)
    attempt["request"] = normalized_request
    with pytest.raises(c.JudgeMeasurementContractError, match=message):
        _check_retained_inspect_event(attempt, event, collection)


@pytest.mark.parametrize(
    "configuration",
    [
        None,
        {"temperature": True, "top_p": "1"},
        {"temperature": "invalid", "top_p": "1"},
    ],
)
def test_retained_normalized_config_cannot_hide_invalid_numbers(
    retained, configuration
):
    attempt, event, collection = event_parts(retained)
    request = json.loads(attempt["request"]["text"])
    request["config"] = configuration
    attempt["request"]["text"] = c.canonical_payload(request).decode()
    with pytest.raises(c.JudgeMeasurementContractError, match="normalized config"):
        _check_retained_inspect_event(attempt, event, collection)


@pytest.mark.parametrize("field", ["temperature", "top_p"])
@pytest.mark.parametrize(
    "value,message",
    [
        pytest.param(True, "normalized config is invalid", id="boolean"),
        pytest.param(10**399, "normalized config is invalid", id="overflow"),
        pytest.param(10**300, "generation config differs", id="finite-mismatch"),
        pytest.param("invalid", "normalized config is invalid", id="invalid-text"),
    ],
)
def test_inspect_replay_rejects_invalid_sampling_controls(
    retained, field, value, message
):
    measurements, source = retained
    # Change the retained request independently of the published trial.
    source = copy.deepcopy(source)
    attempt, _, _ = event_parts((measurements, source))
    request = json.loads(attempt["request"]["text"])
    request["config"][field] = value
    payload = c.canonical_payload(request)
    attempt["request"].update(
        text=payload.decode(), sha256=hashlib.sha256(payload).hexdigest()
    )
    with pytest.raises(c.JudgeMeasurementContractError, match=message):
        replay((measurements, source))


@pytest.mark.parametrize("attempt,event", [(None, {}), ({}, None)])
def test_retained_event_requires_object_inputs(attempt, event):
    with pytest.raises(c.JudgeMeasurementContractError, match="must be objects"):
        _check_retained_inspect_event(attempt, event, {})


@pytest.mark.parametrize(
    "usage,completed,message",
    [
        (None, True, "requires token usage"),
        ({"tokens": 1}, False, "usage is invalid"),
        ({"input_tokens": 101, "output_tokens": 5}, True, "per-call reservation"),
        ({"input_tokens": 35, "output_tokens": True}, True, "per-call reservation"),
    ],
)
def test_usage_is_complete_strict_and_within_its_reservation(usage, completed, message):
    with pytest.raises(c.JudgeMeasurementContractError, match=message):
        _check_retained_inspect_usage(
            usage,
            copy.deepcopy(usage),
            completed=completed,
            maximum_input_tokens=100,
            maximum_output_tokens=128,
        )


def failed_event(retained, status="timeout_ambiguous"):
    attempt, event, collection = event_parts(retained)
    error = {"code": "interrupted", "message": "No complete response retained"}
    attempt.update(
        status=status,
        response=None,
        resolved_model=None,
        usage=None,
        error=error,
        request_id=None,
        finish_reason=None,
    )
    event["call"].update(response=None, error=True)
    event["output"].update(
        model=None, usage=None, request_id=None, finish_reason=None, completion=""
    )
    event["error"] = {"status": status, **error}
    trial = retained[1]["records"][0]["trial"]
    trial.update(
        status="incomplete",
        selected_attempt=None,
        parse={
            "status": "refusal" if status == "refusal" else "unavailable",
            "rating": None,
            "value": None,
        },
    )
    retained[0]["completeness"].update(status="incomplete", completed_trials=1)
    return attempt, event, collection


@pytest.mark.parametrize(
    "status", ["timeout_ambiguous", "cancelled", "refusal", "transport_error"]
)
def test_failed_calls_remain_replayable_incomplete_evidence(retained, status):
    failed_event(retained, status)
    replay(retained)


@pytest.mark.parametrize(
    "path,value,message",
    [
        ("error", None, "inconsistent outcome"),
        ("call.error", False, "inconsistent outcome"),
        ("call.response", [], "inconsistent outcome"),
        ("error.status", "cancelled", "error differs"),
        ("error.message", "different", "error differs"),
    ],
)
def test_failure_projection_cannot_discard_or_relabel_an_error(
    retained, path, value, message
):
    attempt, event, collection = failed_event(retained)
    set_path(event, path, value)
    with pytest.raises(c.JudgeMeasurementContractError, match=message):
        _check_retained_inspect_event(attempt, event, collection)


@pytest.mark.parametrize(
    "path,value,message",
    [
        ("extra", True, "unsupported shape"),
        ("inspect_version", "future", "unsupported profile"),
        ("inspect_version", [], "unsupported profile"),
        ("inspect_version", {}, "unsupported profile"),
        ("collection", {}, "options must be an object"),
        ("collection.grader", "https://grader", "configuration is unsupported"),
        ("collection.epochs", True, "configuration is unsupported"),
        ("collection.max_calls", 0, "supported range"),
        ("records.0", {}, "one trial and its events"),
        ("records.0.events", [], "event count"),
    ],
)
def test_source_envelope_and_record_structure_are_closed(
    retained, path, value, message
):
    set_path(retained[1], path, value)
    with pytest.raises(c.JudgeMeasurementContractError, match=message):
        replay(retained)


@pytest.mark.parametrize(
    "budget,value",
    [
        ("max_calls", 1),
        ("max_input_tokens", 100),
        ("max_output_tokens", 128),
        ("max_cost_microusd", 100),
    ],
)
def test_retained_source_respects_each_aggregate_reservation(retained, budget, value):
    retained[1]["collection"][budget] = value
    with pytest.raises(c.JudgeMeasurementContractError, match="resource reservations"):
        replay(retained)


@pytest.mark.parametrize(
    "path,value,message",
    [
        ("request.extra", 1, "unsupported controls"),
        ("request.messages", None, "chat messages"),
        ("request.messages.0", {"role": "user", "content": 1}, "plain text"),
        ("request.messages.0.role", "assistant", "messages differ"),
        ("request.model", "different", "model differs"),
        ("request.temperature", True, "config is incomplete"),
        ("request.temperature", 1, "config differs"),
        ("request.seed", False, "seed differs"),
        ("request.reasoning_effort", "high", "reasoning effort differs"),
        ("request.max_tokens", True, "token limit differs"),
        ("request.n", 2, "one completion"),
        ("request.tools", ["tool"], "contains tools"),
        ("request.tool_choice", "auto", "tool choice"),
        ("response.model", "wrong", "resolved model"),
        ("response.id", "wrong", "request ID"),
        ("response.choices.0.finish_reason", "tool_calls", "finish reason"),
        ("response.usage.prompt_tokens", 34, "usage contradicts"),
    ],
)
def test_native_provider_projection_binds_controls_and_response_metadata(
    retained, path, value, message
):
    attempt, event, collection = event_parts(retained)
    set_path(native(event), path, value)
    with pytest.raises(c.JudgeMeasurementContractError, match=message):
        _check_retained_inspect_event(attempt, event, collection)


@pytest.mark.parametrize(
    "field,message",
    [("temperature", "config is incomplete"), ("max_tokens", "one token limit")],
)
def test_native_provider_required_controls_cannot_be_omitted(retained, field, message):
    attempt, event, collection = event_parts(retained)
    native(event)["request"].pop(field)
    with pytest.raises(c.JudgeMeasurementContractError, match=message):
        _check_retained_inspect_event(attempt, event, collection)


@pytest.mark.parametrize("completion", ["not JSON", '{"rating":'])
def test_malformed_native_completion_is_retained_as_invalid_not_repaired(
    retained, completion
):
    attempt, event, _ = event_parts(retained)
    event["output"]["completion"] = completion
    native(event)
    raw = c.canonical_payload(completion)
    attempt["response"].update(
        text=raw.decode(), sha256=hashlib.sha256(raw).hexdigest()
    )
    retained[1]["records"][0]["trial"].update(
        status="incomplete", parse={"status": "invalid", "rating": None, "value": None}
    )
    retained[0]["completeness"].update(status="incomplete", completed_trials=1)
    replay(retained)


def test_normalized_completion_must_match_selected_trial_response(retained):
    attempt, event, collection = event_parts(retained)
    attempt["response"]["text"] = '{"rating":"incorrect"}'
    with pytest.raises(
        c.JudgeMeasurementContractError, match="completion does not match"
    ):
        _check_retained_inspect_event(attempt, event, collection)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("role", "messages differ"),
        ("temperature", "projection"),
        ("token_limit", "projection"),
        ("reasoning_effort", "reasoning effort differs"),
    ],
)
@pytest.mark.parametrize(
    ("judge_model", "reasoning_effort", "max_output_tokens"),
    [
        ("gpt-5.6-sol", "none", 128),
        ("gpt-5.6-luna", "xhigh", 25000),
    ],
)
def test_gpt56_projection_is_version_bound_and_preserves_approved_semantics(
    retained, mutation, message, judge_model, reasoning_effort, max_output_tokens
):
    attempt, event, collection = event_parts(retained)
    normalized = json.loads(attempt["request"]["text"])
    normalized["model"] = f"openai/{judge_model}"
    normalized["config"]["temperature"] = "1"
    normalized["config"]["reasoning_effort"] = reasoning_effort
    normalized["config"]["max_output_tokens"] = max_output_tokens
    event["model"] = normalized["model"]
    event["config"]["temperature"] = 1.0
    event["config"]["reasoning_effort"] = reasoning_effort
    event["config"]["max_tokens"] = max_output_tokens
    event["call"]["request"] = normalized
    attempt["request"]["text"] = c.canonical_payload(normalized).decode()
    call = native(event)
    call["request"]["messages"][0]["role"] = "developer"
    call["request"].pop("temperature")
    call["request"]["reasoning_effort"] = reasoning_effort
    call["request"]["max_completion_tokens"] = call["request"].pop("max_tokens")
    _check_retained_inspect_event(attempt, event, collection)
    if mutation == "role":
        call["request"]["messages"][0]["role"] = "system"
    elif mutation == "temperature":
        call["request"]["temperature"] = 1
    elif mutation == "reasoning_effort":
        call["request"].pop("reasoning_effort")
    else:
        call["request"]["max_tokens"] = call["request"].pop("max_completion_tokens")
    with pytest.raises(c.JudgeMeasurementContractError, match=message):
        _check_retained_inspect_event(attempt, event, collection)


def test_individually_valid_inspect_shards_must_share_their_reservations(retained):
    measurements, source = retained
    record = source["records"].pop()
    attempt = record["trial"]["attempts"][0]
    attempt["source"].update(source_id="second", record_index=0)
    second = {**source, "records": [record]}
    measurements["sources"].append(
        {
            **measurements["sources"][0],
            "source_id": "second",
            **source_content(second),
        }
    )
    replay(retained)

    source["collection"]["max_calls"] -= 1
    with pytest.raises(
        c.JudgeMeasurementContractError, match="same collection options"
    ):
        replay(retained)


@pytest.mark.parametrize("segments", [1, 3])
def test_provider_response_reuse_cannot_inflate_trials(retained, segments):
    plan, measurements = _bundle(repetitions=3)
    baseline, subject = _runs(plan)
    template = retained[1]
    source_template = measurements["sources"][0]
    measurements["source_profile"] = "retained-inspect-model-events-v1"
    measurements["sources"] = []
    for segment in range(segments):
        source_id = f"inspect-segment-{segment}"
        source = copy.deepcopy(template)
        source["records"] = []
        source["collection"].update(
            max_calls=96,
            max_input_tokens=96 * 2000,
            max_output_tokens=96 * 128,
            max_cost_microusd=96 * 10000,
        )
        for trial in measurements["trials"][segment::segments]:
            attempt = trial["attempts"][0]
            attempt["request_id"] = "reused-response-" + trial["side"]
            attempt["source"].update(
                source_id=source_id, record_index=len(source["records"])
            )
            event = copy.deepcopy(
                template["records"][0 if trial["side"] == "baseline" else 1]["events"][
                    0
                ]
            )
            event["uuid"] = attempt["source"]["model_event_id"]
            event["output"].update(
                model=attempt["resolved_model"],
                request_id=attempt["request_id"],
                usage=copy.deepcopy(attempt["usage"]),
                completion=attempt["response"]["text"],
            )
            native(event)
            source["records"].append({"trial": trial, "events": [event]})
        measurements["sources"].append(
            dict(
                source_template,
                source_id=source_id,
                profile=measurements["source_profile"],
                **source_content(source),
            )
        )
    assert len(measurements["trials"]) == 96
    with pytest.raises(c.JudgeMeasurementContractError, match="provider response ID"):
        c.validate_measurements(
            measurements, plan, baseline_run=baseline, subject_run=subject
        )


@pytest.mark.parametrize("request_id", [None, "repeated"])
def test_generic_source_does_not_impose_provider_response_identity(request_id):
    plan, measurements = _bundle(repetitions=3)
    for trial in measurements["trials"]:
        trial["attempts"][0]["request_id"] = request_id
    _retain(measurements)
    baseline, subject = _runs(plan)
    c.validate_measurements(
        measurements, plan, baseline_run=baseline, subject_run=subject
    )


def test_retained_inspect_unavailable_response_ids_are_not_duplicates(retained):
    for record in retained[1]["records"]:
        record["trial"]["attempts"][0]["request_id"] = None
        record["events"][0]["output"]["request_id"] = None
        native(record["events"][0])
    replay(retained)
