"""Endpoint identity, configuration and response contracts for compatible judges."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy

import pytest

from invarlock.judge_measurements.contracts import (
    JudgeMeasurementContractError,
    validate_measurement_plan,
)
from invarlock.judge_measurements.openai_compatible import (
    OpenAICompatibleJudgeError,
    OpenAICompatibleJudgeOptions,
    openai_compatible_service_identity,
)
from invarlock.judge_measurements.openai_compatible_contract import (
    OpenAICompatibleContractError,
    contains_secret,
    decode_http_blob,
    failure_details,
    has_credential_field,
    normalize_configuration,
    normalized_base_url,
    response_facts,
)
from tests.judge_measurements._support_openai_compatible import (
    _inputs,
    _success_payload,
)
from tests.judge_measurements._support_workflow import configuration


@pytest.mark.parametrize(
    "base_url",
    [
        "http://user:pass@localhost:8000/v1",
        "http://localhost:8000/v1?key=value",
        "http://localhost:8000/v1#fragment",
        "http://localhost:bad/v1",
        "http://localhost:8000/a/../v1",
        "http://localhost:8000/a//v1",
        "http://localhost:8000/%76%31",
        "http://localhost:8000/v1\\x",
        "http://localhost:8000/v1\x00",
        "https://api.openai.com./v1",
    ],
)
def test_service_identity_rejects_unsafe_or_hosted_endpoints(base_url):
    value = configuration()
    value["base_url"] = base_url
    with pytest.raises(OpenAICompatibleJudgeError):
        openai_compatible_service_identity(value)


def test_service_identity_normalizes_default_port_and_dns_case():
    first = configuration()
    first["base_url"] = "HTTPS://LOCALHOST.:443/api/v1"
    second = configuration()
    second["base_url"] = "https://localhost/api/v1/"
    assert openai_compatible_service_identity(
        first
    ) == openai_compatible_service_identity(second)


def test_remote_plaintext_bearer_is_rejected_but_loopback_is_allowed():
    remote = configuration()
    remote.update(base_url="http://example.test/v1", authentication="bearer_env")
    with pytest.raises(OpenAICompatibleJudgeError, match="requires HTTPS"):
        openai_compatible_service_identity(remote)
    local = configuration()
    local["authentication"] = "bearer_env"
    assert openai_compatible_service_identity(local)["service"] == "vllm"


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "ftp://localhost/v1",
        "http://[fe80::1%25eth0]/v1",
        "http://./v1",
        "http://localhost/v1\x80",
        "http://localhost/v1 ",
        "http://localhost:65536/v1",
        "http://\ud800.test/v1",
    ],
)
def test_pure_url_contract_rejects_hostile_types_and_encodings(value):
    with pytest.raises(OpenAICompatibleContractError):
        normalized_base_url(value)


def test_pure_url_contract_canonicalizes_ipv6():
    assert normalized_base_url("HTTP://[0:0:0:0:0:0:0:1]:80/v1") == ("http://[::1]/v1/")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("profile", "other"),
        ("service", []),
        ("service", "other"),
        ("model", []),
        ("model", ""),
        ("model", "bad model"),
        ("authentication", []),
        ("authentication", "other"),
        ("response_format", []),
        ("response_format", "other"),
        ("request_timeout_seconds", True),
        ("request_timeout_seconds", 0),
        ("max_calls", 200_001),
        ("max_input_bytes", 0),
        ("max_output_tokens", 10**12 + 1),
    ],
)
def test_pure_configuration_contract_rejects_invalid_fields(field, value):
    config = configuration()
    config[field] = value
    with pytest.raises(OpenAICompatibleContractError):
        normalize_configuration(config, maximum_input_bytes=384 * 1024 * 1024)


def test_pure_configuration_contract_rejects_non_mapping_and_unknown_field():
    with pytest.raises(OpenAICompatibleContractError):
        normalize_configuration([], maximum_input_bytes=10)
    config = configuration()
    config["unknown"] = True
    with pytest.raises(OpenAICompatibleContractError):
        normalize_configuration(config, maximum_input_bytes=384 * 1024 * 1024)


def test_recursive_secret_and_credential_detection():
    assert has_credential_field({"nested": [{"API_KEY": "value"}]})
    assert not has_credential_field({"nested": ["value"]})
    assert contains_secret({"prefix-sk-test": None}, "sk-test")
    assert contains_secret({"nested": ["prefix-sk-test"]}, "sk-test")
    assert not contains_secret({"nested": [1]}, "sk-test")


@pytest.mark.parametrize(
    "mutation",
    [
        lambda value: [],
        lambda value: {**value, "authorization": "x"},
        lambda value: {**value, "choices": []},
        lambda value: {**value, "choices": [None]},
        lambda value: {
            **value,
            "choices": [{**value["choices"][0], "message": None}],
        },
        lambda value: {
            **value,
            "choices": [
                {
                    **value["choices"][0],
                    "message": {"role": "user", "content": "{}"},
                }
            ],
        },
        lambda value: {**value, "model": []},
        lambda value: {**value, "model": ""},
        lambda value: {**value, "model": "bad model"},
        lambda value: {
            **value,
            "choices": [{**value["choices"][0], "index": True}],
        },
        lambda value: {
            **value,
            "choices": [
                {
                    **value["choices"][0],
                    "message": {
                        **value["choices"][0]["message"],
                        "tool_calls": [{"id": "x"}],
                    },
                }
            ],
        },
        lambda value: {
            **value,
            "choices": [{**value["choices"][0], "finish_reason": "length"}],
        },
        lambda value: {**value, "id": []},
        lambda value: {**value, "system_fingerprint": "x" * 257},
        lambda value: {**value, "usage": []},
        lambda value: {
            **value,
            "usage": {"prompt_tokens": True, "completion_tokens": 1},
        },
    ],
)
def test_pure_response_projection_rejects_hostile_shapes(mutation):
    value = json.loads(_success_payload())
    with pytest.raises(OpenAICompatibleContractError):
        response_facts(
            mutation(value), approved_models=["test/judge"], max_output_tokens=128
        )


@pytest.mark.parametrize(
    "conflict",
    ["refusal", "native_refusal", "native_filter", "choice_error", "provider_error"],
)
def test_compatible_rating_cannot_override_provider_failure(conflict):
    value = json.loads(_success_payload())
    choice = value["choices"][0]
    if conflict == "refusal":
        choice["message"]["refusal"] = "declined"
    elif conflict == "native_refusal":
        choice["native_finish_reason"] = "refusal"
    elif conflict == "native_filter":
        choice["native_finish_reason"] = "content_filter"
    elif conflict == "choice_error":
        choice["error"] = {"code": 400}
    else:
        value["error"] = {"code": 400}
    with pytest.raises(OpenAICompatibleContractError, match="refusal, filter"):
        response_facts(value, approved_models=["test/judge"], max_output_tokens=128)


@pytest.mark.parametrize("refusal", [None, ""])
def test_compatible_rating_accepts_no_refusal(refusal):
    value = json.loads(_success_payload())
    choice = value["choices"][0]
    choice["message"]["refusal"] = refusal
    facts = response_facts(value, approved_models=["test/judge"], max_output_tokens=128)
    assert facts["content"] == choice["message"]["content"]


def test_pure_response_projection_handles_optional_usage_and_model_approval():
    value = json.loads(_success_payload())
    value.pop("usage")
    assert (
        response_facts(value, approved_models=["test/judge"], max_output_tokens=128)[
            "usage"
        ]
        is None
    )
    with pytest.raises(OpenAICompatibleContractError, match="not approved"):
        response_facts(value, approved_models=["other"], max_output_tokens=128)


def test_pure_response_projection_rejects_usage_above_approved_output_limit():
    value = json.loads(_success_payload())
    value["usage"]["completion_tokens"] = 129
    with pytest.raises(OpenAICompatibleContractError, match="output-token limit"):
        response_facts(value, approved_models=["test/judge"], max_output_tokens=128)


@pytest.mark.parametrize(
    "blob",
    [
        None,
        {},
        {"media_type": [], "encoding": "utf-8", "text": "x", "sha256": "x"},
        {"media_type": "x", "encoding": [], "text": "x", "sha256": "x"},
        {"media_type": "x", "encoding": "other", "text": "x", "sha256": "x"},
        {"media_type": "x", "encoding": "base64", "text": "!", "sha256": "x"},
        {"media_type": "x", "encoding": "utf-8", "text": "x", "sha256": "0" * 64},
    ],
)
def test_http_blob_decoder_rejects_hostile_shapes(blob):
    with pytest.raises(OpenAICompatibleContractError):
        decode_http_blob(blob)


def test_http_blob_decoder_accepts_exact_base64():
    import base64

    payload = b"\xff"
    assert (
        decode_http_blob(
            {
                "media_type": "application/octet-stream",
                "encoding": "base64",
                "text": base64.b64encode(payload).decode(),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
        == payload
    )


@pytest.mark.parametrize(
    "options",
    [
        OpenAICompatibleJudgeOptions(scorer_id=""),
        OpenAICompatibleJudgeOptions(scorer_id="bad\x00id"),
        OpenAICompatibleJudgeOptions(checkpoint_directory="bad"),
    ],
)
def test_collection_options_reject_invalid_public_values(options):
    with pytest.raises(OpenAICompatibleJudgeError):
        options.validate()
    with pytest.raises(OpenAICompatibleContractError):
        failure_details("unknown", None)


def test_service_identity_is_required_only_for_endpoint_plans(tmp_path):
    plan, *_ = _inputs(tmp_path)
    missing = deepcopy(plan)
    missing["judge"].pop("service_identity")
    with pytest.raises(
        JudgeMeasurementContractError, match="require a service identity"
    ):
        validate_measurement_plan(missing)
    extra = deepcopy(plan)
    extra["judge"]["provider"] = "inspect"
    with pytest.raises(JudgeMeasurementContractError, match="only valid"):
        validate_measurement_plan(extra)
