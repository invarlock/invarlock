"""Exercise the pinned SDK's real request/event conversions without network access."""

from __future__ import annotations

import asyncio
import copy
import importlib.metadata
import json
import os
import socket
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from invarlock.judge_measurements import (
    CollectionOptions,
    RunnerOptions,
    bind_requests,
    collect,
    collect_configured,
    import_export,
)
from invarlock.judge_measurements.contracts import (
    JudgeMeasurementContractError,
    canonical_payload,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _collection_inputs(provider, model_name, *, prompt_variant=None):
    """Load fresh documents so prompt and model edits stay local to one case."""

    def read(name):
        return json.loads((FIXTURES / f"{name}.json").read_text())

    plan = read("plan")
    exported = read("export")
    frozen = read("frozen")
    runs = {name: read(name) for name in ("baseline_run", "subject_run")}
    plan["judge"].update(
        provider=provider,
        requested_model=f"{provider}/{model_name}",
        approved_resolved_models=[model_name],
    )
    if prompt_variant == "no_system":
        plan["prompt"]["system"] = ""
    elif prompt_variant is not None:
        plan["prompt"]["demonstrations"] = [
            {"input": f"Example {index}", "answer": "Answer", "rating": "correct"}
            for index in range(1 if prompt_variant == "one_demo" else 2)
        ]
    return plan, exported, frozen, runs


def _isolate_sdk_calls(monkeypatch):
    from inspect_ai.util import _concurrency

    # An interrupted mock call can leave a slot occupied in Inspect's process-wide
    # pool. Give each test a real pool shared by its calls and any resume.
    monkeypatch.setattr(
        _concurrency, "_concurrency_registry", _concurrency._AnyIOSemaphoreRegistry()
    )

    def forbid_socket(*args, **kwargs):
        pytest.fail("SDK qualification attempted a real socket request")

    for name in ("connect", "connect_ex", "sendto", "sendmsg"):
        if hasattr(socket.socket, name):
            monkeypatch.setattr(socket.socket, name, forbid_socket)
    monkeypatch.setattr(socket, "create_connection", forbid_socket)
    monkeypatch.setattr(socket, "getaddrinfo", forbid_socket)


def _chat_completion(
    request_id, model_name, completion, finish_reason, *, cached_tokens=None
):
    usage: dict[str, object] = {
        "prompt_tokens": 30,
        "completion_tokens": 5,
        "total_tokens": 35,
    }
    if cached_tokens is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": 0,
        "model": model_name,
        "service_tier": "default",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": completion},
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
    }


def _provider_response(provider, model_name, number, outcome):
    if provider == "google":
        return {
            "responseId": f"google-{number}",
            "modelVersion": model_name,
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": '{"rating":"correct"}'}],
                    },
                    "finishReason": "MALFORMED_FUNCTION_CALL"
                    if outcome == "malformed_function"
                    else "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 30,
                "cachedContentTokenCount": 10,
                "candidatesTokenCount": 3,
                "thoughtsTokenCount": 2,
                "totalTokenCount": 35,
            },
        }
    if provider == "anthropic":
        return {
            "id": f"anthropic-{number}",
            "type": "message",
            "role": "assistant",
            "model": model_name,
            "content": [{"type": "text", "text": '{"rating":"correct"}'}],
            "stop_reason": "pause_turn"
            if outcome == "malformed_function"
            else "end_turn",
            "stop_sequence": None,
            "usage": {
                "input_tokens": 20,
                "cache_read_input_tokens": 7,
                "cache_creation_input_tokens": 3,
                "output_tokens": 5,
            },
        }
    return _chat_completion(
        f"openrouter-{number}",
        model_name,
        '{"rating":"correct"}',
        "stop",
        cached_tokens=10,
    )


def _corrupt_wire_response(response, provider, outcome):
    if outcome == "response_model":
        response["modelVersion" if provider == "google" else "model"] = (
            "unapproved-model"
        )
    elif outcome == "response_usage":
        if provider == "google":
            response["usageMetadata"]["promptTokenCount"] = 999
        else:
            response["usage"][
                "input_tokens" if provider == "anthropic" else "prompt_tokens"
            ] = 999
    elif provider == "google":
        response["candidates"][0]["content"]["parts"][0]["text"] = (
            '{"rating":"incorrect"}'
        )
    elif provider == "anthropic":
        response["content"][0]["text"] = '{"rating":"incorrect"}'
    else:
        response["choices"][0]["message"]["content"] = '{"rating":"incorrect"}'


def _corrupt_wire_request(request, provider, outcome):
    if outcome == "request_messages":
        if provider == "google":
            request["contents"][-1]["parts"][0]["text"] = "different task"
        else:
            request["messages"][-1]["content"] = "different task"
    elif outcome == "request_controls":
        if provider == "google":
            request["generation_config"]["maxOutputTokens"] += 1
        else:
            request["max_tokens"] += 1
    elif outcome == "request_sampling":
        if provider == "google":
            request["generation_config"]["temperature"] = 0.5
        elif provider == "anthropic":
            if "extra_body" in request:
                request["extra_body"]["temperature"] = 0.5
            else:
                request["thinking"]["budget_tokens"] += 1
        else:
            request["temperature"] = 0.5
    elif outcome == "request_hidden":
        if provider == "google":
            request["generation_config"]["httpOptions"]["headers"]["x-route"] = "other"
        else:
            request["extra_headers"]["x-route"] = "other"
    elif outcome == "request_model":
        request["model"] = "different-model"
    else:
        if provider == "google":
            request["tools"] = [{"functionDeclarations": []}]
        elif provider == "anthropic":
            request["tools"] = [{"name": "call"}]
        else:
            request["tool_choice"] = "auto"


@pytest.mark.parametrize(
    ("provider", "model_name", "credential", "reasoning_effort"),
    [
        ("openai", "gpt-4o-2024-08-06", "OPENAI_API_KEY", None),
        ("anthropic", "claude-sonnet-4-5", "ANTHROPIC_API_KEY", None),
        ("anthropic", "claude-sonnet-4-5", "ANTHROPIC_API_KEY", "none"),
        ("anthropic", "claude-sonnet-4-5", "ANTHROPIC_API_KEY", "high"),
        ("google", "gemini-2.5-flash", "GOOGLE_API_KEY", None),
        ("google", "gemini-2.5-flash", "GOOGLE_API_KEY", "none"),
        ("google", "gemini-2.5-flash", "GOOGLE_API_KEY", "high"),
        ("openrouter", "openai/gpt-4o-mini", "OPENROUTER_API_KEY", None),
    ],
)
@pytest.mark.parametrize(
    "outcome",
    [
        "success",
        "rate_limit",
        "malformed_function",
        "response_model",
        "response_content",
        "response_usage",
        "request_messages",
        "request_controls",
        "request_sampling",
        "request_hidden",
        "request_model",
        "request_tools",
        "request_normalized",
    ],
)
def test_configured_provider_wire_collection_replays_without_network(
    tmp_path, monkeypatch, provider, model_name, credential, reasoning_effort, outcome
):
    _exercise_configured_provider(
        tmp_path,
        monkeypatch,
        provider,
        model_name,
        credential,
        reasoning_effort=reasoning_effort,
        outcome=outcome,
    )


@pytest.mark.parametrize(
    ("provider", "model_name", "credential"),
    [
        ("openai", "gpt-4o-2024-08-06", "OPENAI_API_KEY"),
        ("anthropic", "claude-sonnet-4-5", "ANTHROPIC_API_KEY"),
        ("google", "gemini-2.5-flash", "GOOGLE_API_KEY"),
        ("openrouter", "openai/gpt-4o-mini", "OPENROUTER_API_KEY"),
    ],
)
@pytest.mark.parametrize("prompt_variant", ["no_system", "one_demo", "two_demos"])
def test_configured_provider_binds_optional_prompt_shapes(
    tmp_path, monkeypatch, provider, model_name, credential, prompt_variant
):
    _exercise_configured_provider(
        tmp_path,
        monkeypatch,
        provider,
        model_name,
        credential,
        prompt_variant=prompt_variant,
    )


def _intercept_model_events(monkeypatch, provider, outcome):
    """Inject wire faults after SDK conversion and before independent projection."""
    from invarlock.judge_measurements import runner as live_runner

    original_project = live_runner._project_event

    def project(event, **kwargs):
        if outcome == "success":
            assert event.error is None
        elif outcome.startswith("response_"):
            assert event.error is None
            _corrupt_wire_response(event.call.response, provider, outcome)
        elif outcome == "request_normalized":
            assert event.error is None
            event.call.request = copy.deepcopy(kwargs["expected_request"])
        elif outcome.startswith("request_"):
            assert event.error is None
            _corrupt_wire_request(event.call.request, provider, outcome)
        return original_project(event, **kwargs)

    monkeypatch.setattr(live_runner, "_project_event", project)


def _assert_provider_requests(requests, provider, model_name, reasoning_effort):
    from invarlock.judge_measurements import configured

    for request in requests:
        assert str(request.url).startswith(
            configured._PROVIDERS[provider].base_url + "/"
        )
        wire = json.loads(request.content)
        assert wire.get("tools") in (None, [])
        if provider == "google":
            assert wire["generationConfig"]["maxOutputTokens"] == (
                20000 if reasoning_effort == "high" else 128
            )
            continue
        assert wire["model"] == model_name
        if provider != "anthropic":
            continue
        assert "top_p" not in wire
        if reasoning_effort == "high":
            assert wire["thinking"]["budget_tokens"] == 16000
            assert "temperature" not in wire
        else:
            assert wire["temperature"] == 0


def _isolate_configured_provider(monkeypatch):
    from invarlock.judge_measurements import configured

    required = os.environ.get("INVARLOCK_REQUIRE_INSPECT_SDK") == "1"
    for distribution, expected in configured._SDK_VERSIONS.items():
        try:
            installed = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        if installed != expected:
            if required:
                pytest.fail(f"required {distribution}=={expected} is not installed")
            pytest.skip("optional pinned collection SDK is not installed")
    import aiohttp
    import httpx
    import httpx2

    async def forbid_network(*args, **kwargs):
        raise AssertionError("SDK qualification attempted a real network request")

    # Exercise the real configured scope without granting actual connectivity.
    # These socket/transport blockers do not consult its ContextVar permission.
    _isolate_sdk_calls(monkeypatch)
    monkeypatch.setenv("INVARLOCK_ALLOW_JUDGE_NETWORK", "1")

    monkeypatch.setattr(
        httpx.AsyncHTTPTransport, "handle_async_request", forbid_network
    )
    monkeypatch.setattr(
        httpx2.AsyncHTTPTransport, "handle_async_request", forbid_network
    )
    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        lambda *a, **k: pytest.fail("real HTTP is forbidden"),
    )
    monkeypatch.setattr(aiohttp.ClientSession, "_request", forbid_network)
    for config in configured._PROVIDERS.values():
        for name in (*config.endpoint_variables, *config.forbidden_variables):
            monkeypatch.delenv(name, raising=False)


def _mock_provider_clients(monkeypatch, provider, model_name, outcome):
    """Capture wire requests and keep the replaced clients for async cleanup."""
    import httpx
    import httpx2
    import inspect_ai.model

    from invarlock.judge_measurements import configured

    requests = []
    transport_module = httpx2 if provider == "anthropic" else httpx

    def respond(request):
        requests.append(request)
        number = len(requests)
        if outcome == "rate_limit":
            return transport_module.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "type": "rate_limit_error",
                        "message": "offline quota",
                    }
                },
            )
        response = _provider_response(provider, model_name, number, outcome)
        return transport_module.Response(200, json=response)

    original_get_model = inspect_ai.model.get_model
    original_clients = []
    _intercept_model_events(monkeypatch, provider, outcome)

    def get_model(*args, **kwargs):
        model = original_get_model(*args, **kwargs)
        if provider == "google":
            original_client = model.api.model_client

            def model_client(http_options):
                assert http_options.retry_options.attempts == 1
                http_options.httpx_async_client = httpx.AsyncClient(
                    transport=httpx.MockTransport(respond)
                )
                return original_client(http_options)

            model.api.model_client = model_client
        else:
            client_type = (
                importlib.import_module("anthropic").AsyncAnthropic
                if provider == "anthropic"
                else importlib.import_module("openai").AsyncOpenAI
            )
            original_clients.append(model.api.client)
            model.api.client = client_type(
                api_key="offline-test-key",
                max_retries=0,
                base_url=configured._PROVIDERS[provider].base_url,
                http_client=transport_module.AsyncClient(
                    transport=transport_module.MockTransport(respond)
                ),
            )
        return model

    monkeypatch.setattr(inspect_ai.model, "get_model", get_model)
    return requests, original_clients


def _exercise_configured_provider(
    tmp_path,
    monkeypatch,
    provider,
    model_name,
    credential,
    *,
    reasoning_effort=None,
    outcome="success",
    prompt_variant=None,
):
    _isolate_configured_provider(monkeypatch)
    plan, exported, frozen, runs = _collection_inputs(
        provider, model_name, prompt_variant=prompt_variant
    )
    if reasoning_effort is not None:
        plan["judge"]["config"].update(
            reasoning_effort=reasoning_effort,
            temperature="1" if reasoning_effort == "high" else "0",
            **({"max_output_tokens": 20000} if reasoning_effort == "high" else {}),
        )
    plan = bind_requests(plan, frozen)
    options = replace(
        CollectionOptions.from_mapping(exported["collection"]),
        grader=f"{provider}/{model_name}",
        requests_per_minute=10000,
        max_calls=2,
        max_input_tokens=200,
        max_output_tokens=40000 if reasoning_effort == "high" else 256,
        max_cost_microusd=200,
    )
    requests, original_clients = _mock_provider_clients(
        monkeypatch, provider, model_name, outcome
    )
    runner = RunnerOptions(tmp_path / "checkpoint", "correctness", 30)

    async def run():
        args = {
            "plan": plan,
            "options": options,
            "runner": runner,
            **runs,
            "environment": {credential: "offline-test-key"},
        }
        try:
            measurements = await collect_configured(**args)
            assert await collect_configured(**args) == measurements
            return measurements
        finally:
            for client in original_clients:
                await client.close()

    rejects_wire = outcome.startswith(("response_", "request_"))
    if rejects_wire:
        from invarlock.judge_measurements import InspectJudgeError

        with pytest.raises(
            InspectJudgeError,
            match="contradicts|provider|approved|unsupported|headers",
        ):
            asyncio.run(run())
        assert 1 <= len(requests) <= 2
        assert not list(runner.checkpoint_directory.glob("result-*.json"))
        return
    measurements = asyncio.run(run())
    assert len(requests) == 2
    assert b"offline-test-key" not in canonical_payload(measurements)
    _assert_provider_requests(requests, provider, model_name, reasoning_effort)
    successful = outcome != "rate_limit" and not (
        provider in {"google", "anthropic"} and outcome == "malformed_function"
    )
    for trial in measurements["trials"]:
        assert len(trial["attempts"]) == 1
        assert trial["parse"]["status"] == ("ok" if successful else "unavailable")
        if successful:
            assert trial["attempts"][0]["usage"] == {
                "input_tokens": 30,
                "output_tokens": 5,
            }
            assert trial["attempts"][0]["request_id"]


def test_google_client_rejects_model_target_outside_approved_grader():
    from invarlock.judge_measurements import InspectJudgeError, configured, runner

    required = os.environ.get("INVARLOCK_REQUIRE_INSPECT_SDK") == "1"
    try:
        installed = importlib.metadata.version("inspect-ai")
    except importlib.metadata.PackageNotFoundError:
        installed = None
    if installed != configured._SDK_VERSIONS["inspect-ai"]:
        if required:
            pytest.fail("required pinned Inspect SDK is not installed")
        pytest.skip("pinned Inspect SDK is not installed")
    import inspect_ai.model

    model = inspect_ai.model.get_model(
        "google/gemini-2.5-flash",
        api_key="offline-test-key",
        base_url="https://generativelanguage.googleapis.com",
        memoize=False,
    )
    runner._require_clean_model_configuration(model)
    configured._bound_google_client(model, expected_model="gemini-2.5-flash")
    model.api.model_name = "different-model"
    client = model.api.model_client()
    try:

        async def run():
            await client.aio.models.generate_content(model="different-model")

        with pytest.raises(InspectJudgeError, match="outside the approved grader"):
            asyncio.run(run())
    finally:
        client.close()


@pytest.mark.parametrize("reference_mode", [None, "per_case"])
@pytest.mark.parametrize("service_tier", [None, "default"])
@pytest.mark.parametrize(
    "judge_model", ["gpt-4o-2024-08-06", "gpt-5.6-sol", "gpt-5.6-luna"]
)
@pytest.mark.parametrize(
    ("finish_reason", "completion", "parse_status"),
    [
        ("stop", '{"rating":"correct"}', "ok"),
        ("length", '{"rating":"correct"}', "ok"),
        ("length", '{"rating":', "invalid"),
    ],
)
def test_live_inspect_chat_completion_replays_offline(
    tmp_path,
    monkeypatch,
    finish_reason,
    completion,
    parse_status,
    judge_model,
    reference_mode,
    service_tier,
):
    _exercise_live_chat_completion(
        tmp_path,
        monkeypatch,
        finish_reason,
        completion,
        parse_status,
        judge_model,
        reference_mode,
        service_tier,
    )


def test_live_inspect_graceful_stop_retains_checkpoint_and_resumes_offline(
    tmp_path, monkeypatch
):
    _exercise_live_chat_completion(
        tmp_path,
        monkeypatch,
        "stop",
        '{"rating":"correct"}',
        "ok",
        "gpt-4o-2024-08-06",
        "per_case",
        "default",
        stop_after_batches=1,
    )


def _assert_chat_requests(requests, runs, *, judge_model, reference_mode, service_tier):
    for request in requests:
        if service_tier is None:
            assert "service_tier" not in request
        else:
            assert request["service_tier"] == "default"
        content = json.loads(request["messages"][-1]["content"])
        assert content["input"] == runs["baseline_run"]["records"][0]["input"]
        if reference_mode == "per_case":
            assert (
                content["reference"] == runs["baseline_run"]["records"][0]["expected"]
            )
        else:
            assert "reference" not in content
        if judge_model in {"gpt-5.6-sol", "gpt-5.6-luna"}:
            assert request["messages"][0]["role"] == "developer"
            assert "temperature" not in request
            assert request["max_completion_tokens"] == (
                25000 if judge_model == "gpt-5.6-luna" else 128
            )
            assert "max_tokens" not in request
            assert request["reasoning_effort"] == (
                "xhigh" if judge_model == "gpt-5.6-luna" else "none"
            )
        else:
            assert request["messages"][0]["role"] == "system"
            assert request["temperature"] == 0
            assert request["max_tokens"] == 128


def _chat_replay_samples(measurements, finish_reason, parse_status):
    """Check retained events and reconstruct the sample bindings for offline import."""
    source = json.loads(measurements["sources"][0]["content"])
    samples = []
    for record in source["records"]:
        trial = record["trial"]
        event = record["events"][0]
        assert event["call"]["request"]["format"] == "invarlock/judge-request-v1"
        assert event["call"]["request"]["tools"] == []
        assert event["call"]["response"]["format"] == (
            "invarlock/judge-provider-response-v1"
        )
        assert trial["attempts"][0]["finish_reason"] == (
            "max_tokens" if finish_reason == "length" else "stop"
        )
        assert (
            event["call"]["response"]["finish_reason"]
            == trial["attempts"][0]["finish_reason"]
        )
        assert trial["parse"]["status"] == parse_status
        samples.append(
            {
                "id": trial["trial_id"],
                "epoch": 1,
                "metadata": {
                    key: trial[key]
                    for key in (
                        "case_id",
                        "side",
                        "repetition",
                        "plan_sha256",
                        "answer_sha256",
                    )
                }
                | {"scorer_id": "correctness"},
                "events": record["events"],
            }
        )
    return samples


def _load_offline_chat_sdk(monkeypatch):
    required = os.environ.get("INVARLOCK_REQUIRE_INSPECT_SDK") == "1"
    try:
        version = importlib.metadata.version("inspect-ai")
    except importlib.metadata.PackageNotFoundError:
        if required:
            pytest.fail("required pinned Inspect SDK is not installed")
        pytest.skip("optional pinned Inspect SDK is not installed")
    if version != "0.3.263":
        if required:
            pytest.fail("required Inspect SDK version differs from qualification")
        pytest.skip("this conversion test requires Inspect 0.3.263")
    loader = importlib.import_module if required else pytest.importorskip
    model_module = loader("inspect_ai.model")
    openai = loader("openai")
    httpx = loader("httpx")
    assert importlib.metadata.version("openai") == "3.13.0"
    assert importlib.metadata.version("httpx") == "0.28.1"

    async def forbid_network(*args, **kwargs):
        raise AssertionError("live SDK test attempted a real HTTP request")

    _isolate_sdk_calls(monkeypatch)
    monkeypatch.setattr(
        httpx.AsyncHTTPTransport, "handle_async_request", forbid_network
    )
    return version, model_module, openai, httpx


async def _collect_chat_and_resume(runner, requests, stop_after_batches, **args):
    if stop_after_batches is not None:
        stops: list[str] = []
        first = await collect(runner=runner, on_stop=stops.append, **args)
        assert stops == ["requested"]
        assert len(requests) == 1
        assert sum(bool(trial["attempts"]) for trial in first["trials"]) == 1
        for prefix in ("admission", "result"):
            assert len(list(runner.checkpoint_directory.glob(f"{prefix}-*.json"))) == 1
        original = {
            path.name: path.read_bytes()
            for path in runner.checkpoint_directory.glob("*.json")
        }
        runner = replace(runner, stop_after_batches=None)
    measurements = await collect(runner=runner, **args)
    assert len(requests) == 2
    if stop_after_batches is not None:
        assert all(
            (runner.checkpoint_directory / name).read_bytes() == raw
            for name, raw in original.items()
        )
    resumed = await collect(runner=runner, **args)
    assert resumed == measurements
    assert len(requests) == 2
    return measurements


def _exercise_live_chat_completion(
    tmp_path,
    monkeypatch,
    finish_reason,
    completion,
    parse_status,
    judge_model,
    reference_mode,
    service_tier,
    *,
    stop_after_batches=None,
):
    version, model_module, openai, httpx = _load_offline_chat_sdk(monkeypatch)
    plan, exported, frozen, runs = _collection_inputs("openai", judge_model)
    if reference_mode is not None:
        plan["prompt"]["reference_mode"] = reference_mode
        for row in runs["baseline_run"]["records"]:
            frozen[row["id"]]["expected"] = row["expected"]
    if judge_model in {"gpt-5.6-sol", "gpt-5.6-luna"}:
        plan["judge"]["config"].update(
            temperature="1",
            reasoning_effort="none" if judge_model == "gpt-5.6-sol" else "xhigh",
            **({"max_output_tokens": 25000} if judge_model == "gpt-5.6-luna" else {}),
        )
    plan = bind_requests(plan, frozen)
    defaults = CollectionOptions.from_mapping(exported["collection"])
    options = replace(
        defaults,
        grader=plan["judge"]["requested_model"],
        requests_per_minute=10000,
        concurrency=1 if stop_after_batches is not None else defaults.concurrency,
        max_output_tokens=50000
        if judge_model == "gpt-5.6-luna"
        else defaults.max_output_tokens,
    )
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json=_chat_completion(
                f"chatcmpl-{len(requests)}", judge_model, completion, finish_reason
            ),
        )

    async def run():
        model = model_module.get_model(
            options.grader,
            api_key="fake-key-for-offline-test",
            responses_api=False,
            **({"service_tier": service_tier} if service_tier is not None else {}),
            max_retries=0,
            memoize=False,
        )
        original_client = model.api.client
        model.api.client = openai.AsyncOpenAI(
            api_key="fake-key-for-offline-test",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        )
        runner = RunnerOptions(
            tmp_path / "checkpoint",
            "correctness",
            30,
            stop_after_batches=stop_after_batches,
        )
        try:
            args = {"plan": plan, "options": options, "model": model, **runs}
            return await _collect_chat_and_resume(
                runner, requests, stop_after_batches, **args
            )
        finally:
            await model.api.client.close()
            await original_client.close()

    measurements = asyncio.run(run())
    _assert_chat_requests(
        requests,
        runs,
        judge_model=judge_model,
        reference_mode=reference_mode,
        service_tier=service_tier,
    )
    samples = _chat_replay_samples(measurements, finish_reason, parse_status)

    def replay(samples):
        return import_export(
            canonical_payload(
                {
                    "format": exported["format"],
                    "profile": exported["profile"],
                    "inspect_version": version,
                    "collection": asdict(options),
                    "samples": samples,
                }
            ),
            plan=plan,
            options=options,
            **runs,
        )

    imported = replay(samples)
    assert imported == measurements
    # Check the provider-neutral retained projection during offline import too.
    mutations: tuple[str, ...] = (
        "role",
        "temperature",
        "top_p",
        "token_limit",
        "response_model",
        "response_id",
        "response_finish",
        "response_usage",
    )
    if reference_mode == "per_case":
        mutations += ("reference",)
    for mutation in mutations:
        changed = copy.deepcopy(samples)
        _corrupt_projection(changed[0]["events"][0]["call"], mutation)
        with pytest.raises(JudgeMeasurementContractError, match="provider|projection"):
            replay(changed)


def _corrupt_projection(call, mutation):
    request = call["request"]
    response = call["response"]
    if mutation == "role":
        request["messages"][0]["role"] = "developer"
    elif mutation in {"temperature", "top_p"}:
        request["config"][mutation] = "0.5"
    elif mutation == "reference":
        message = request["messages"][-1]
        content = json.loads(message["content"])
        content["reference"] = "substituted gold"
        message["content"] = json.dumps(content)
    elif mutation == "response_model":
        response["model"] = "changed"
    elif mutation == "response_id":
        response["id"] = "changed"
    elif mutation == "response_finish":
        response["finish_reason"] = "changed"
    elif mutation == "response_usage":
        response["usage"]["input_tokens"] += 1
    else:
        request["config"]["max_output_tokens"] += 1
