"""Check retained OpenAI-compatible calls against their service identity."""

from __future__ import annotations

from typing import Any, cast

from invarlock.evidence_pack_json import StrictJsonError, parse_json_bytes
from invarlock.judge_measurements.openai_compatible_contract import (
    OpenAICompatibleContractError,
    decode_http_blob,
    failure_details,
    has_credential_field,
    normalize_configuration,
    response_facts,
    service_identity,
    wire_request,
)

from ._contract_support import (
    MEASUREMENTS_MAX_BYTES,
    _fail,
    _text_sha256,
    canonical_payload,
)
from ._trial_contract import _single_provider_attempt


def _openai_compatible_source_errors(
    source: dict[str, Any], plan: dict[str, Any]
) -> list[str]:
    """Replay one compatible-service source without contacting its endpoint."""

    errors: list[str] = []
    collection = source.get("collection")
    http = source.get("http")
    identity = source.get("service_identity")
    trials = source.get("trials")
    if (
        not isinstance(collection, dict)
        or not isinstance(http, dict)
        or set(http)
        != {
            "outcome",
            "request",
            "response_status",
            "response_headers",
            "response_body",
        }
        or not isinstance(identity, dict)
        or set(identity)
        != {
            "service",
            "endpoint_sha256",
            "requested_model",
            "response_model",
            "request_id",
            "system_fingerprint",
        }
        or not isinstance(trials, list)
        or len(trials) != 1
        or not isinstance(trials[0], dict)
    ):
        return ["retained OpenAI-compatible source has an unsupported shape"]
    try:
        checked = normalize_configuration(
            collection, maximum_input_bytes=MEASUREMENTS_MAX_BYTES
        )
    except OpenAICompatibleContractError:
        return ["retained compatible endpoint configuration is invalid"]
    if checked != collection:
        errors.append("retained compatible endpoint is not canonical")
    judge = plan["judge"]
    config = judge["config"]
    schedule = plan["schedule"]
    expected_identity = service_identity(checked)
    if (
        identity["service"] != expected_identity["service"]
        or identity["endpoint_sha256"] != expected_identity["endpoint_sha256"]
        or identity["requested_model"] != collection["model"]
    ):
        errors.append("retained compatible endpoint identity is invalid")
    if (
        judge["provider"] != "openai_compatible"
        or judge["requested_model"] != collection["model"]
        or collection["model"] not in judge["approved_resolved_models"]
        or judge["model_identity"] != {"kind": "hosted_api", "weights_sha256": None}
        or judge.get("service_identity") != expected_identity
        or config["reasoning_effort"] is not None
        or config["seed"] is None
        or schedule["max_attempts"] != 1
        or schedule["retry_on"]
        or schedule["cache"] != "forbid"
    ):
        errors.append("retained compatible source differs from the strict plan")
    attempt = _single_provider_attempt(trials[0])
    if attempt is None:
        errors.append("retained compatible trial must contain one attempt")
        return errors
    request_blob = attempt.get("request")
    if not isinstance(request_blob, dict) or not isinstance(
        request_blob.get("text"), str
    ):
        errors.append("retained compatible request material is invalid")
        return errors
    try:
        normalized = parse_json_bytes(
            request_blob["text"].encode("utf-8"), label="retained compatible request"
        )
    except (StrictJsonError, UnicodeEncodeError) as exc:
        return [f"retained compatible request material is invalid: {str(exc)[:240]}"]
    if not isinstance(normalized, dict):
        return ["retained compatible normalized request must be an object"]
    expected_wire = wire_request(
        response_format_profile=collection.get("response_format", "json_object"),
        model=collection["model"],
        messages=normalized.get("messages"),
        temperature=config["temperature"],
        top_p=config["top_p"],
        max_tokens=config["max_output_tokens"],
        seed=config["seed"],
        rating_labels=[item["label"] for item in plan["scale"]["ratings"]],
    )
    try:
        wire_matches = canonical_payload(http["request"]) == canonical_payload(
            expected_wire
        )
    except (TypeError, ValueError):
        wire_matches = False
    if not wire_matches or has_credential_field(http["request"]):
        errors.append(
            "retained compatible wire request differs from the approved request"
        )

    errors.extend(
        _compatible_response_errors(
            http, attempt=attempt, identity=identity, judge=judge
        )
    )
    return errors


def _compatible_response_errors(
    http: dict[str, Any],
    *,
    attempt: dict[str, Any],
    identity: dict[str, Any],
    judge: dict[str, Any],
) -> list[str]:
    """Check the retained HTTP response against its attempt and service identity."""

    errors: list[str] = []
    headers = http.get("response_headers")
    if not isinstance(headers, dict) or any(
        name not in {"content-type", "server", "x-request-id"}
        or not isinstance(value, str)
        or len(value) > 512
        or any(
            ord(character) < 32 or 127 <= ord(character) <= 159 for character in value
        )
        for name, value in headers.items()
    ):
        errors.append("retained compatible response headers are invalid")
    status = http.get("response_status")
    outcome = http.get("outcome")
    allowed_outcomes = {
        "success",
        "http_error",
        "transport_error",
        "malformed_response",
        "response_too_large",
        "credential_echo",
    }
    if not isinstance(outcome, str) or outcome not in allowed_outcomes:
        errors.append("retained compatible HTTP outcome is invalid")
        return errors
    if outcome == "transport_error":
        valid_status = status is None
    else:
        valid_status = type(status) is int and 100 <= status <= 599
    if not valid_status:
        errors.append("retained compatible HTTP status is invalid")
        return errors

    response_body = http.get("response_body")
    decoded_response: object = None
    if response_body is not None:
        try:
            raw_response = decode_http_blob(response_body)
        except OpenAICompatibleContractError:
            errors.append("retained compatible response body is invalid")
            return errors
        if len(raw_response) > 2 * 1024 * 1024:
            errors.append("retained compatible response body exceeds its byte limit")
            return errors
        try:
            decoded_response = parse_json_bytes(
                raw_response, label="retained compatible response"
            )
        except StrictJsonError:
            decoded_response = None
        if has_credential_field(decoded_response):
            errors.append("retained compatible response contains credential material")

    if outcome == "success":
        if status != 200 or response_body is None:
            errors.append("retained compatible success response is incomplete")
            return errors
        errors.extend(
            _compatible_completion_errors(
                decoded_response, attempt=attempt, identity=identity, judge=judge
            )
        )
    else:
        errors.extend(
            _compatible_failure_errors(http, attempt=attempt, identity=identity)
        )
    return errors


def _compatible_completion_errors(
    decoded_response: object,
    *,
    attempt: dict[str, Any],
    identity: dict[str, Any],
    judge: dict[str, Any],
) -> list[str]:
    try:
        facts = response_facts(
            decoded_response,
            approved_models=judge["approved_resolved_models"],
            max_output_tokens=judge["config"]["max_output_tokens"],
        )
    except OpenAICompatibleContractError:
        return ["retained compatible success response is invalid"]
    content = facts["content"]
    response = attempt.get("response")
    if (
        attempt.get("status") != "completed"
        or not isinstance(response, dict)
        or response.get("text") != content
        or response.get("sha256") != _text_sha256(content)
        or attempt.get("resolved_model") != facts["model"]
        or attempt.get("request_id") != facts["request_id"]
        or attempt.get("finish_reason") != facts["finish_reason"]
        or attempt.get("usage") != facts["usage"]
        or identity["response_model"] != facts["model"]
        or identity["request_id"] != facts["request_id"]
        or identity["system_fingerprint"] != facts["system_fingerprint"]
    ):
        return ["retained compatible completion identity is invalid"]
    return []


def _compatible_failure_errors(
    http: dict[str, Any], *, attempt: dict[str, Any], identity: dict[str, Any]
) -> list[str]:
    errors: list[str] = []
    outcome = http["outcome"]
    status = http.get("response_status")
    response_body = http.get("response_body")
    headers = http.get("response_headers")
    if outcome == "http_error" and (
        status == 200 or (response_body is None and not 300 <= cast(int, status) <= 399)
    ):
        errors.append("retained compatible HTTP error outcome is invalid")
    if outcome in {"transport_error", "response_too_large", "credential_echo"} and (
        response_body is not None
    ):
        errors.append("retained compatible unsafe failure retained a response body")
    if outcome in {"transport_error", "credential_echo"} and headers:
        errors.append("retained compatible unsafe failure retained response headers")
    expected_code, expected_message = failure_details(outcome, status)
    error = attempt.get("error")
    if (
        attempt.get("status") != "cancelled"
        or attempt.get("response") is not None
        or not isinstance(error, dict)
        or error.get("code") != expected_code
        or error.get("message") != expected_message
        or attempt.get("resolved_model") is not None
        or attempt.get("request_id") is not None
        or attempt.get("finish_reason") is not None
        or attempt.get("usage") is not None
        or identity["response_model"] is not None
        or identity["request_id"] is not None
        or identity["system_fingerprint"] is not None
    ):
        errors.append("retained compatible failed outcome is invalid")
    return errors


def _check_openai_compatible_sources(
    sources: list[dict[str, Any]], plan: dict[str, Any]
) -> None:
    if not sources:
        return
    collection = sources[0].get("collection")
    spent_input_bytes = 0
    for source in sources:
        if source.get("collection") != collection:
            _fail("retained compatible shards have inconsistent endpoint configuration")
        errors = _openai_compatible_source_errors(source, plan)
        if errors:
            _fail(errors[0])
        spent_input_bytes += len(canonical_payload(source["http"]["request"]))
    assert isinstance(collection, dict)
    spent_calls = len(sources)
    if (
        spent_calls > collection["max_calls"]
        or spent_input_bytes > collection["max_input_bytes"]
        or spent_calls * plan["judge"]["config"]["max_output_tokens"]
        > collection["max_output_tokens"]
    ):
        _fail("retained compatible shards exceed their aggregate resource reservations")
