"""Offline replay and tamper rejection for retained compatible judge responses."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import Any

import pytest

from invarlock.judge_measurements._openai_compatible_replay import (
    _check_openai_compatible_sources,
    _openai_compatible_source_errors,
)
from invarlock.judge_measurements.contracts import (
    JudgeMeasurementContractError,
    canonical_payload,
    validate_measurements,
)
from tests.judge_measurements._support_openai_compatible import (
    _collect,
    _success_payload,
)


def _rehash_source(
    measurements: dict[str, Any], source: dict[str, Any], index: int = 0
) -> None:
    payload = canonical_payload(source)
    retained = measurements["sources"][index]
    retained.update(
        content=payload.decode("utf-8"),
        byte_size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )


def _response_blob(payload: bytes) -> dict[str, Any]:
    return {
        "media_type": "application/json",
        "encoding": "utf-8",
        "text": payload.decode(),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _assert_http_replay_error(source, plan, expected, **changes):
    changed = deepcopy(source)
    changed["http"].update(changes)
    errors = _openai_compatible_source_errors(changed, plan)
    assert any(expected in error for error in errors), (expected, errors)


def test_pure_replay_rejects_closed_endpoint_source_failure_shapes(
    tmp_path, monkeypatch
):
    success_root = tmp_path / "success"
    success_root.mkdir()
    measurements, artifacts, _ = _collect(success_root, monkeypatch)
    plan = artifacts[0]
    success = json.loads(measurements["sources"][0]["content"])

    malformed = deepcopy(success)
    malformed.pop("http")
    assert "unsupported shape" in _openai_compatible_source_errors(malformed, plan)[0]

    invalid_configuration = deepcopy(success)
    invalid_configuration["collection"].pop("service")
    assert (
        "configuration is invalid"
        in _openai_compatible_source_errors(invalid_configuration, plan)[0]
    )

    noncanonical = deepcopy(success)
    noncanonical["collection"]["base_url"] = noncanonical["collection"][
        "base_url"
    ].rstrip("/")
    assert any(
        "endpoint is not canonical" in error
        for error in _openai_compatible_source_errors(noncanonical, plan)
    )

    no_attempt = deepcopy(success)
    no_attempt["trials"][0]["attempts"] = []
    assert any(
        "must contain one attempt" in error
        for error in _openai_compatible_source_errors(no_attempt, plan)
    )

    invalid_request = deepcopy(success)
    invalid_request["trials"][0]["attempts"][0]["request"] = None
    assert any(
        "request material is invalid" in error
        for error in _openai_compatible_source_errors(invalid_request, plan)
    )

    malformed_request = deepcopy(success)
    malformed_request["trials"][0]["attempts"][0]["request"]["text"] = "{"
    assert (
        "request material is invalid"
        in _openai_compatible_source_errors(malformed_request, plan)[0]
    )

    non_object_request = deepcopy(success)
    non_object_request["trials"][0]["attempts"][0]["request"]["text"] = "[]"
    assert (
        "must be an object"
        in _openai_compatible_source_errors(non_object_request, plan)[0]
    )

    _assert_http_replay_error(
        success, plan, "wire request differs", request={"nonfinite": float("nan")}
    )
    _assert_http_replay_error(
        success, plan, "response headers are invalid", response_headers=[]
    )
    _assert_http_replay_error(
        success, plan, "HTTP status is invalid", response_status=None
    )
    _assert_http_replay_error(
        success,
        plan,
        "exceeds its byte limit",
        response_body=_response_blob(b"x" * (2 * 1024 * 1024 + 1)),
    )
    _assert_http_replay_error(
        success,
        plan,
        "contains credential material",
        response_body=_response_blob(b'{"authorization":"secret"}'),
    )
    _assert_http_replay_error(
        success, plan, "success response is incomplete", response_body=None
    )
    _assert_http_replay_error(
        success,
        plan,
        "success response is invalid",
        response_body=_response_blob(b"{}"),
    )
    over_budget = _success_payload(
        usage={"prompt_tokens": 20, "completion_tokens": 129}
    )
    _assert_http_replay_error(
        success,
        plan,
        "success response is invalid",
        response_body=_response_blob(over_budget),
    )

    failure_root = tmp_path / "failure"
    failure_root.mkdir()
    failed_measurements, _, _ = _collect(
        failure_root, monkeypatch, status=400, body=b'{"error":"safe"}'
    )
    failure = json.loads(failed_measurements["sources"][0]["content"])

    _assert_http_replay_error(
        failure, plan, "HTTP error outcome is invalid", response_status=200
    )
    _assert_http_replay_error(
        failure,
        plan,
        "unsafe failure retained a response body",
        outcome="response_too_large",
    )
    _assert_http_replay_error(
        failure,
        plan,
        "unsafe failure retained response headers",
        outcome="transport_error",
        response_status=None,
        response_body=None,
    )

    invalid_failure = deepcopy(failure)
    invalid_failure["service_identity"]["response_model"] = "invented"
    assert any(
        "failed outcome is invalid" in error
        for error in _openai_compatible_source_errors(invalid_failure, plan)
    )


def test_pure_replay_rejects_inconsistent_endpoint_shards_and_budgets(
    tmp_path, monkeypatch
):
    measurements, artifacts, _ = _collect(tmp_path, monkeypatch)
    plan = artifacts[0]
    sources = [
        json.loads(measurements["sources"][index]["content"]) for index in range(2)
    ]
    inconsistent = deepcopy(sources)
    inconsistent[1]["collection"]["max_calls"] += 1
    with pytest.raises(
        JudgeMeasurementContractError, match="inconsistent endpoint configuration"
    ):
        _check_openai_compatible_sources(inconsistent, plan)

    exhausted = deepcopy(sources[:1])
    exhausted[0]["collection"]["max_input_bytes"] = 1
    with pytest.raises(
        JudgeMeasurementContractError, match="aggregate resource reservations"
    ):
        _check_openai_compatible_sources(exhausted, plan)


@pytest.mark.parametrize(
    "tamper",
    [
        "bool_n",
        "usage",
        "finish",
        "endpoint",
        "body",
        "outcome_shape",
        "encoding_shape",
    ],
)
def test_replay_rejects_forged_sources_after_hash_recomputation(
    tmp_path, monkeypatch, tamper
):
    measurements, artifacts, _ = _collect(tmp_path, monkeypatch)
    plan, _, baseline, subject = artifacts
    forged = deepcopy(measurements)
    source = json.loads(forged["sources"][0]["content"])
    if tamper == "bool_n":
        source["http"]["request"]["n"] = True
    elif tamper == "usage":
        source["trials"][0]["attempts"][0]["usage"]["input_tokens"] += 1
        forged["trials"][0] = deepcopy(source["trials"][0])
    elif tamper == "finish":
        source["trials"][0]["attempts"][0]["finish_reason"] = "length"
        forged["trials"][0] = deepcopy(source["trials"][0])
    elif tamper == "endpoint":
        source["collection"]["base_url"] = "http://127.0.0.1:9000/v1/"
    elif tamper == "body":
        source["http"]["response_body"]["sha256"] = "0" * 64
    elif tamper == "outcome_shape":
        source["http"]["outcome"] = []
    else:
        source["http"]["response_body"]["encoding"] = []
    _rehash_source(forged, source)
    with pytest.raises(JudgeMeasurementContractError):
        validate_measurements(
            forged,
            plan,
            baseline_run=baseline,
            subject_run=subject,
        )


def test_replay_rejects_repeated_non_null_compatible_response_ids(
    tmp_path, monkeypatch
):
    measurements, artifacts, _ = _collect(tmp_path, monkeypatch)
    plan, _, baseline, subject = artifacts
    forged = deepcopy(measurements)
    first = json.loads(forged["sources"][0]["content"])
    second = json.loads(forged["sources"][1]["content"])
    repeated = first["service_identity"]["request_id"]
    response_body = second["http"]["response_body"]
    response = json.loads(response_body["text"])
    response["id"] = repeated
    raw = canonical_payload(response)
    response_body.update(text=raw.decode(), sha256=hashlib.sha256(raw).hexdigest())
    second["service_identity"]["request_id"] = repeated
    second["trials"][0]["attempts"][0]["request_id"] = repeated
    forged["trials"][1] = deepcopy(second["trials"][0])
    _rehash_source(forged, second, 1)
    with pytest.raises(
        JudgeMeasurementContractError, match="response IDs must be unique"
    ):
        validate_measurements(
            forged,
            plan,
            baseline_run=baseline,
            subject_run=subject,
        )
