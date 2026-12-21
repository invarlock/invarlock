"""HTTP requests, redaction and timeouts for compatible judge services."""

from __future__ import annotations

import asyncio
import gzip
import json
import time
from types import SimpleNamespace

import pytest

from invarlock.judge_measurements._retained import parse_rating
from invarlock.judge_measurements.contracts import (
    canonical_payload,
    render_judge_request,
)
from invarlock.judge_measurements.openai_compatible import (
    OpenAICompatibleJudgeError,
    _bounded_exchange,
    _client,
    _exchange_once,
    _request_body,
    _safe_headers,
    openai_compatible_service_identity,
    validate_openai_compatible_collection,
)
from invarlock.security import temporarily_allow_network
from tests.judge_measurements._support_openai_compatible import (
    _checkpoint_options,
    _collect,
    _collect_runs,
    _inputs,
    _install_transport,
    _success_payload,
    loopback_endpoint,
)


def test_explicit_json_schema_transport_is_plan_bound_and_replayed(
    tmp_path, monkeypatch
):
    inputs = _inputs(tmp_path)
    plan, collection, *_ = inputs
    collection.update(service="lm_studio", response_format="json_schema")
    identity = openai_compatible_service_identity(collection)
    assert identity["response_format"] == "json_schema"
    plan["judge"]["service_identity"] = identity
    calls = _install_transport(monkeypatch)
    measurements = _collect_runs(
        *inputs, options=_checkpoint_options(tmp_path / "checkpoint")
    )
    expected_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "rating": {
                "type": "string",
                "enum": [item["label"] for item in plan["scale"]["ratings"]],
            }
        },
        "required": ["rating"],
    }
    assert len(calls) == 4
    assert all(
        json.loads(body)["response_format"]
        == {
            "type": "json_schema",
            "json_schema": {
                "name": "invarlock_judge_rating",
                "strict": True,
                "schema": expected_schema,
            },
        }
        for body in calls
    )
    assert measurements["completeness"]["completed_trials"] == 4

    unapproved = {**collection, "response_format": "json_object"}
    with pytest.raises(OpenAICompatibleJudgeError, match="identity differs"):
        validate_openai_compatible_collection(unapproved, plan)


def test_absent_response_format_preserves_json_object_wire_contract(
    tmp_path, monkeypatch
):
    measurements, _, calls = _collect(tmp_path, monkeypatch)
    assert all(
        json.loads(body)["response_format"] == {"type": "json_object"} for body in calls
    )
    assert all(
        "response_format" not in json.loads(source["content"])["collection"]
        for source in measurements["sources"]
    )


def test_header_and_rating_helpers_cover_closed_failure_shapes(tmp_path):
    class Headers:
        def __init__(self, value):
            self.value = value

        def get(self, name):
            return self.value if name == "server" else None

    assert _safe_headers(SimpleNamespace(headers=Headers(7)), None) == {"server": "7"}
    with pytest.raises(OpenAICompatibleJudgeError, match="bearer credential"):
        _safe_headers(SimpleNamespace(headers=Headers("echo-secret")), "secret")
    with pytest.raises(OpenAICompatibleJudgeError, match="invalid retained header"):
        _safe_headers(SimpleNamespace(headers=Headers("x" * 513)), None)
    plan, *_ = _inputs(tmp_path)
    assert parse_rating("not-json", plan)["status"] == "invalid"
    assert parse_rating('{"rating":"unknown"}', plan)["status"] == "invalid"
    plan["judge"]["config"]["seed"] = None
    request = render_judge_request(
        plan, input_text="input", answer_text="answer", reference_text=None
    )
    with pytest.raises(OpenAICompatibleJudgeError, match="explicit seed"):
        _request_body(plan, request, "test/judge", "json_object")


@pytest.mark.parametrize(
    ("transport", "outcome", "body_retained"),
    [
        ({"error": OSError("private details")}, "transport_error", False),
        ({"status": 503, "body": b"temporarily unavailable"}, "http_error", True),
        ({"body": b"not json"}, "malformed_response", True),
        ({"body": b"\xff\xfe"}, "malformed_response", True),
        (
            {"body": _success_payload(model="unapproved/model")},
            "malformed_response",
            True,
        ),
        (
            {
                "body": _success_payload(
                    usage={"prompt_tokens": 20, "completion_tokens": 129}
                )
            },
            "malformed_response",
            True,
        ),
        (
            {"headers": {"content-encoding": "gzip"}, "body": gzip.compress(b"{}")},
            "malformed_response",
            False,
        ),
        (
            {"headers": {"server": "x" * 513}},
            "malformed_response",
            False,
        ),
        ({"body": b"x" * (2 * 1024 * 1024 + 1)}, "response_too_large", False),
        ({"status": 307, "headers": {"server": "judge"}}, "http_error", False),
    ],
)
def test_failures_are_durable_redacted_and_replayable(
    tmp_path, monkeypatch, transport, outcome, body_retained
):
    measurements, _, calls = _collect(tmp_path, monkeypatch, **transport)
    assert len(calls) == 4
    assert measurements["completeness"] == {
        "status": "incomplete",
        "expected_trials": 4,
        "recorded_trials": 4,
        "completed_trials": 0,
    }
    for retained in measurements["sources"]:
        source = json.loads(retained["content"])
        assert source["http"]["outcome"] == outcome
        assert (source["http"]["response_body"] is not None) is body_retained
        if not body_retained:
            assert source["http"]["response_headers"] == {
                "http_error": {"content-type": "application/json", "server": "judge"},
                "response_too_large": {"content-type": "application/json"},
            }.get(outcome, {})
        assert source["trials"][0]["attempts"][0]["status"] == "cancelled"


@pytest.mark.parametrize("location", ["body", "header", "json_escaped", "json_error"])
def test_bearer_echo_is_never_retained(tmp_path, monkeypatch, location):
    secret = "sk-test"
    inputs = _inputs(tmp_path)
    _, collection, *_ = inputs
    collection["authentication"] = "bearer_env"
    monkeypatch.setenv("INVARLOCK_OPENAI_COMPATIBLE_API_KEY", secret)
    if location == "header":
        transport = {"headers": {"x-request-id": f"echo-{secret}"}}
    elif location in {"json_escaped", "json_error"}:
        source = (
            canonical_payload({"error": secret})
            if location == "json_error"
            else _success_payload(id=secret)
        )
        transport = {
            "body": source.replace(secret.encode(), b"sk\\u002dtest"),
            **({"status": 400} if location == "json_error" else {}),
        }
    else:
        transport = {"body": _success_payload(extra=secret)}
    _install_transport(monkeypatch, **transport)
    measurements = _collect_runs(
        *inputs, options=_checkpoint_options(tmp_path / "checkpoint")
    )
    encoded = canonical_payload(measurements)
    assert secret.encode() not in encoded
    for item in measurements["sources"]:
        http = json.loads(item["content"])["http"]
        assert http["outcome"] == "credential_echo"
        assert http["response_headers"] == {}
        assert http["response_body"] is None


@pytest.mark.parametrize(
    "body",
    [b'{"error":"sk\\u002dtest"', b"\xff\xfe"],
)
def test_bearer_malformed_bodies_are_redacted_without_overclaiming_echo(
    tmp_path, monkeypatch, body
):
    secret = "sk-test"
    inputs = _inputs(tmp_path)
    _, collection, *_ = inputs
    collection["authentication"] = "bearer_env"
    monkeypatch.setenv("INVARLOCK_OPENAI_COMPATIBLE_API_KEY", secret)
    _install_transport(monkeypatch, status=400, body=body)
    measurements = _collect_runs(
        *inputs, options=_checkpoint_options(tmp_path / "checkpoint")
    )
    assert secret.encode() not in canonical_payload(measurements)
    for retained in measurements["sources"]:
        source = json.loads(retained["content"])
        assert source["http"]["outcome"] == "malformed_response"
        assert source["http"]["response_headers"] == {
            "content-type": "application/json"
        }
        assert source["http"]["response_body"] is None


@pytest.mark.parametrize(
    "content",
    [
        "not-json-rating",
        "x" * (1024 * 1024 + 1),
    ],
)
def test_valid_service_envelope_preserves_invalid_completion_outcome(
    tmp_path, monkeypatch, content
):
    body = _success_payload(
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ]
    )
    measurements, _, _ = _collect(tmp_path, monkeypatch, body=body)
    if len(content.encode()) > 1024 * 1024:
        assert all(
            json.loads(source["content"])["http"]["outcome"] == "malformed_response"
            for source in measurements["sources"]
        )
    else:
        assert all(
            trial["parse"]["status"] == "invalid" for trial in measurements["trials"]
        )


def test_whole_call_timeout_cancels_a_hanging_stream():
    class Stream:
        async def __aenter__(self):
            async def chunks(chunk_size: int):
                await asyncio.sleep(10)
                yield b"{}"

            return SimpleNamespace(status_code=200, headers={}, aiter_raw=chunks)

        async def __aexit__(self, *_: object) -> bool:
            return False

    client = SimpleNamespace(stream=lambda *_args, **_kwargs: Stream())
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        asyncio.run(
            _bounded_exchange(
                client,
                body=b"{}",
                timeout_seconds=0.02,
                credential=None,
            )
        )
    assert time.monotonic() - started < 0.5


def test_whole_call_timeout_survives_connection_task_group_cancellation(monkeypatch):
    import anyio

    class Stream:
        async def __aenter__(self):
            async with anyio.create_task_group() as group:

                async def connect():
                    # The connection wins AnyIO's race in the same loop turn
                    # that the whole-call deadline expires.
                    loop = asyncio.get_running_loop()
                    now = loop.time()
                    monkeypatch.setattr(loop, "time", lambda: now + 2)
                    await asyncio.sleep(0)
                    group.cancel_scope.cancel()

                group.start_soon(connect)
                await asyncio.Event().wait()

            async def chunks(chunk_size: int):
                await asyncio.sleep(0)
                yield b"{}"

            return SimpleNamespace(status_code=200, headers={}, aiter_raw=chunks)

        async def __aexit__(self, *_: object) -> bool:
            return False

    client = SimpleNamespace(stream=lambda *_args, **_kwargs: Stream())
    with pytest.raises(TimeoutError):
        asyncio.run(
            _bounded_exchange(client, body=b"{}", timeout_seconds=1, credential=None)
        )


@pytest.mark.parametrize("mode", ["return", "error"])
def test_whole_call_deadline_includes_stream_cleanup(monkeypatch, mode):
    class Stream:
        async def __aenter__(self):
            return SimpleNamespace(status_code=307, headers={})

        async def __aexit__(self, *_):
            # Simulate synchronous cleanup that delays the timer callback.
            loop = asyncio.get_running_loop()
            now = loop.time()
            monkeypatch.setattr(loop, "time", lambda: now + 2)
            if mode == "error":
                raise RuntimeError("late transport error")

    client = SimpleNamespace(stream=lambda *_args, **_kwargs: Stream())
    with pytest.raises(TimeoutError):
        asyncio.run(
            _bounded_exchange(client, body=b"{}", timeout_seconds=1, credential=None)
        )


@pytest.mark.parametrize(
    ("mode", "timeout", "outcome"),
    [
        ("valid", 1.0, "success"),
        ("redirect", 1.0, "http_error"),
        ("compressed", 1.0, "malformed_response"),
        ("hang", 0.02, "timeout"),
    ],
)
def test_real_httpx_loopback_transport_boundaries(mode, timeout, outcome):
    headers = {"accept-encoding": "identity", "content-type": "application/json"}

    def exchange(config):
        return asyncio.run(
            _exchange_once(
                _client(config, headers),
                body=b"{}",
                credential=None,
                timeout_seconds=timeout,
            )
        )

    with loopback_endpoint(mode) as config, temporarily_allow_network():
        if outcome == "timeout":
            with pytest.raises(TimeoutError):
                exchange(config)
        else:
            assert exchange(config)["outcome"] == outcome
