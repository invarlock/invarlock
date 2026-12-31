"""Synthetic text replies through capture and offline export. No service access."""

import base64
import json

import pytest

from tests.examples._support_hosted_service import (
    collect_fixture,
    module,
    protocol,
    response,
)

URL = "https://service.invalid/v1/chat/completions"


def _policy():
    return {"profile": "complete-text-v1", "expected_provider": "first"}


def _capture(tmp_path, monkeypatch, bodies, policy):
    tmp_path.mkdir(exist_ok=True)
    helper = module()
    declaration = protocol(helper, URL, len(bodies))
    if policy is not None:
        declaration["services"]["baseline"]["response_policy"] = policy
    replies = iter(bodies)

    def next_response(payload):
        return {
            "status": 200,
            "body_base64": base64.b64encode(helper.encoded(next(replies))).decode(),
            "error": None,
        }

    monkeypatch.setattr(helper, "bounded_request", next_response)
    inputs = collect_fixture(tmp_path, helper, declaration)
    run = helper.export_run(*inputs, "baseline")
    saved = json.loads(inputs[2].read_bytes())["observations"]
    assert [r["context"]["http_observation"] for r in run["records"]] == saved
    return run


@pytest.mark.parametrize("policy", [None, _policy()])
@pytest.mark.parametrize(
    "kind,reason",
    [
        ("refusal", "refusal"),
        ("native_refusal", "refusal"),
        ("filtered", "content_filter"),
        ("choice_error", "provider_error"),
        ("body_error", "provider_error"),
    ],
)
def test_conflicting_text_cannot_be_graded(tmp_path, monkeypatch, policy, kind, reason):
    body = {**response(), "id": "one", "provider": "first"}
    choice = body["choices"][0]
    if kind == "refusal":
        choice["message"]["refusal"] = "declined"
    elif kind == "native_refusal":
        choice["native_finish_reason"] = "refusal"
    elif kind == "filtered":
        choice["finish_reason"] = "content_filter"
    elif kind == "choice_error":
        choice["error"] = {"code": 400}
    else:
        body["error"] = {"code": 400}
    run = _capture(tmp_path, monkeypatch, [body], policy)
    row = run["records"][0]
    assert row["error"] == reason and row["output"] is None
    assert run["service_identity"]["observed_model"] is None


@pytest.mark.parametrize(
    "change,reason",
    [
        ("ok", None),
        ("missing_id", "invalid_response_id"),
        ("blank_id", "invalid_response_id"),
        ("repeated_id", "duplicate_response_id"),
        ("length", "length"),
        ("empty", "empty_response"),
        ("other_provider", "provider_mismatch"),
        ("missing_provider", "provider_mismatch"),
        ("wrong_model", "invalid_response"),
    ],
)
def test_complete_text_requires_matching_metadata(
    tmp_path, monkeypatch, change, reason
):
    first = {**response(), "id": "one", "provider": "first"}
    body = {**response(), "id": "two", "provider": "first"}
    if change == "missing_id":
        del body["id"]
    elif change == "blank_id":
        body["id"] = " "
    elif change == "repeated_id":
        body["id"] = first["id"]
    elif change == "length":
        body["choices"][0]["finish_reason"] = "length"
    elif change == "empty":
        body["choices"][0]["message"]["content"] = " "
    elif change == "other_provider":
        body["provider"] = "second"
    elif change == "missing_provider":
        del body["provider"]
    elif change == "wrong_model":
        body["model"] = "fallback"
    run = _capture(tmp_path, monkeypatch, [first, body], _policy())
    assert run["service_identity"]["configuration"]["response_policy"] == _policy()
    left, right = run["records"]
    assert left["output"] == "yes" and left["error"] is None
    assert right["output"] == ("yes" if reason is None else None)
    assert right["error"] == reason


@pytest.mark.parametrize("reason", ["length", "refusal", "invalid_response"])
def test_ungraded_response_still_reserves_its_id(tmp_path, monkeypatch, reason):
    first = {**response(), "id": "one", "provider": "first"}
    if reason == "length":
        first["choices"][0]["finish_reason"] = "length"
    elif reason == "refusal":
        first["choices"][0]["message"]["refusal"] = "declined"
    else:
        first["model"] = "fallback"
    repeated = {**response(), "id": "one", "provider": "first"}
    fresh = {**repeated, "id": "two"}
    run = _capture(tmp_path, monkeypatch, [first, repeated, fresh], _policy())
    assert [(row["output"], row["error"]) for row in run["records"]] == [
        (None, reason),
        (None, "duplicate_response_id"),
        ("yes", None),
    ]


def test_legacy_window_does_not_require_unique_ids(tmp_path, monkeypatch):
    body = {**response(), "id": "one"}
    run = _capture(tmp_path, monkeypatch, [body, body], None)
    assert [row["output"] for row in run["records"]] == ["yes", "yes"]


def test_unrouted_service_and_legacy_projection(tmp_path, monkeypatch):
    strict = {**_policy(), "expected_provider": None}
    body = {**response(), "id": "opaque"}
    body["choices"][0]["message"]["refusal"] = None
    run = _capture(tmp_path / "direct", monkeypatch, [body], strict)
    assert run["records"][0]["output"] == "yes"
    legacy = response()
    legacy["choices"][0]["finish_reason"] = "length"
    previous = _capture(tmp_path / "legacy", monkeypatch, [legacy], None)
    assert previous["records"][0]["output"] == "yes"
    assert "response_policy" not in previous["service_identity"]["configuration"]


@pytest.mark.parametrize(
    "policy",
    [
        None,
        {"profile": "complete-text-v1"},
        {**_policy(), "expected_provider": ""},
        {**_policy(), "profile": "unknown"},
        {**_policy(), "extra": False},
    ],
)
def test_response_policy_is_closed(policy):
    helper = module()
    declaration = protocol(helper, URL, 1)
    declaration["services"]["subject"]["response_policy"] = policy
    with pytest.raises(ValueError, match="response policy"):
        helper.validate_protocol(declaration)
