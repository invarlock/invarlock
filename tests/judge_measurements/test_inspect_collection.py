"""Inspect collection settings, SDK setup and interrupted model calls."""

from __future__ import annotations

import asyncio
import copy
import importlib.metadata
import json
import sys
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from invarlock.judge_measurements import (
    CollectionOptions,
    InspectJudgeError,
    RunnerOptions,
    bind_requests,
    collect,
    prepare_collection,
    prepare_inspect_config,
)
from invarlock.judge_measurements.contracts import canonical_payload
from tests.judge_measurements._support_runner import data as data
from tests.judge_measurements._support_runner import (
    frozen_runs,
    install_inspect_model,
)


def test_missing_grader_is_rejected() -> None:
    with pytest.raises(ValueError, match="grader"):
        CollectionOptions.from_mapping({"grader": None})


@pytest.mark.parametrize("judge_model", ["gpt-5.6-sol", "gpt-5.6-luna"])
@pytest.mark.parametrize("temperature", ["0", "0.5", "2", "1.000000000000001"])
def test_gpt56_rejects_unavailable_temperature_before_admission(
    data, judge_model, temperature
):
    plan = copy.deepcopy(data[0])
    plan["judge"].update(
        provider="openai",
        requested_model=f"openai/{judge_model}",
        approved_resolved_models=[judge_model],
    )
    plan["judge"]["config"]["temperature"] = temperature
    plan["judge"]["config"]["reasoning_effort"] = (
        "none" if judge_model == "gpt-5.6-sol" else "xhigh"
    )
    plan = bind_requests(plan, data[2])
    options = replace(data[3], grader=f"openai/{judge_model}")
    with pytest.raises(InspectJudgeError, match="approved temperature 1"):
        prepare_collection(plan, options)


@pytest.mark.parametrize(
    ("judge_model", "reasoning_effort"),
    [
        ("gpt-5.6-sol", None),
        ("gpt-5.6-sol", "minimal"),
        ("gpt-5.6-luna", None),
        ("gpt-5.6-luna", "minimal"),
    ],
)
def test_gpt56_requires_supported_explicit_reasoning_effort_before_admission(
    data, judge_model, reasoning_effort
):
    plan = copy.deepcopy(data[0])
    plan["judge"].update(
        provider="openai",
        requested_model=f"openai/{judge_model}",
        approved_resolved_models=[judge_model],
    )
    plan["judge"]["config"].update(temperature="1", reasoning_effort=reasoning_effort)
    plan = bind_requests(plan, data[2])
    options = replace(data[3], grader=f"openai/{judge_model}")
    with pytest.raises(InspectJudgeError, match="supported explicit reasoning_effort"):
        prepare_collection(plan, options)


@pytest.mark.parametrize("judge_model", ["gpt-5.6-sol", "gpt-5.6-luna"])
def test_gpt56_requires_pinned_inspect_version_before_admission(data, judge_model):
    plan = copy.deepcopy(data[0])
    plan["judge"].update(
        provider="openai",
        requested_model=f"openai/{judge_model}",
        approved_resolved_models=[judge_model],
    )
    plan["judge"]["config"].update(
        temperature="1",
        reasoning_effort="none" if judge_model == "gpt-5.6-sol" else "xhigh",
    )
    plan = bind_requests(plan, data[2])
    options = replace(
        data[3],
        grader=f"openai/{judge_model}",
        inspect_version="0.3.254",
    )
    with pytest.raises(InspectJudgeError, match="requires Inspect 0.3.263"):
        prepare_collection(plan, options)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("grader", None),
        ("grader", "https://token@example.com/judge"),
        ("inspect_version", "0.3.255"),
        ("inspect_version", []),
        ("inspect_version", {}),
        ("profile", "pairwise"),
        ("epochs", 2),
        ("epochs", True),
        ("log_model_api", False),
        ("log_samples", False),
        ("sdk_max_retries", 1),
        ("sdk_max_retries", False),
        ("tools", True),
        ("concurrency", 33),
        ("max_calls", 0),
        ("requests_per_minute", 0),
        ("max_cost_microusd", float("nan")),
        ("extra_headers", {"Authorization": "placeholder"}),
        ("base_url", "https://example.com?key=placeholder"),
        ("extra_body", {}),
    ],
)
def test_collection_rejects_unapproved_configuration(data, key, value):
    options = asdict(data[3])
    options[key] = value
    with pytest.raises(InspectJudgeError):
        CollectionOptions.from_mapping(options)


def test_sdk_configuration_is_optional_and_uses_no_model_factory(data, monkeypatch):
    captured = {}

    def generate_config(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(importlib.metadata, "version", lambda _: "0.3.263")
    monkeypatch.setitem(
        sys.modules, "inspect_ai.model", SimpleNamespace(GenerateConfig=generate_config)
    )
    config = prepare_inspect_config(data[0], data[3])
    assert config.max_retries == 0
    assert config.adaptive_connections is False
    assert captured["max_connections"] == data[3].concurrency
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "0.3.999")
    with pytest.raises(InspectJudgeError, match="unsupported installed"):
        prepare_inspect_config(data[0], data[3])


def test_sdk_missing_fails_without_importing_provider(data, monkeypatch):
    def missing(_):
        raise importlib.metadata.PackageNotFoundError

    monkeypatch.setattr(importlib.metadata, "version", missing)
    with pytest.raises(InspectJudgeError, match=r"invarlock\[judge\]"):
        prepare_inspect_config(data[0], data[3])


@pytest.fixture
def live_collection(data, monkeypatch, tmp_path):
    """Bind a fresh plan, private checkpoint and fake Inspect model for each scenario."""
    plan = copy.deepcopy(data[0])
    plan["prompt"]["demonstrations"] = [
        {"input": "Two plus two?", "answer": "Four.", "rating": "correct"}
    ]
    data = (bind_requests(plan, data[2]), data[1], data[2], data[3])
    Model = install_inspect_model(monkeypatch)
    runner = RunnerOptions(
        checkpoint_directory=tmp_path / "checkpoint",
        scorer_id="correctness",
        invocation_timeout_seconds=30,
    )
    return data, runner, Model


def _collect_live(data, runner, model, *, options=None):
    return collect(
        plan=data[0],
        options=data[3] if options is None else options,
        runner=runner,
        model=model,
        **frozen_runs(data),
    )


def test_live_collection_checkpoints_and_resumes(live_collection):
    data, runner, Model = live_collection
    model = Model()
    result = asyncio.run(_collect_live(data, runner, model))
    assert result["completeness"]["status"] == "complete"
    assert result["source_profile"] == "retained-inspect-model-events-v1"
    assert model.calls == 2
    retained = json.loads(result["sources"][0]["content"])
    assert [
        message["role"] for message in retained["records"][0]["events"][0]["input"]
    ] == ["system", "user", "assistant", "user"]
    assert len(list(runner.checkpoint_directory.glob("admission-*.json"))) == 2
    assert len(list(runner.checkpoint_directory.glob("result-*.json"))) == 2
    resumed = asyncio.run(_collect_live(data, runner, model))
    assert resumed == result
    assert model.calls == 2


def test_live_collection_resumes_ambiguous_timeout_without_retry(live_collection):
    data, runner, Model = live_collection

    class SlowModel(Model):
        async def generate(self, *, input, tools, tool_choice, config, cache):
            self.calls += 1
            _, event = self.event(input, tools, tool_choice, config)
            current_sink = self.current_sink
            assert current_sink is not None
            current_sink.on_pending(event)
            await asyncio.sleep(10)

    slow = SlowModel()
    slow_runner = replace(runner, invocation_timeout_seconds=1)
    limited = replace(data[3], concurrency=1, max_calls=1)
    incomplete = asyncio.run(_collect_live(data, slow_runner, slow, options=limited))
    assert incomplete["trials"][0]["attempts"][0]["status"] == "timeout_ambiguous"
    assert slow.calls == 1
    resumed = asyncio.run(_collect_live(data, slow_runner, slow, options=limited))
    assert resumed == incomplete
    assert slow.calls == 1


@pytest.mark.parametrize("late_error", [False, True])
def test_live_collection_discards_completion_after_request_timeout(
    live_collection, late_error
):
    data, runner, Model = live_collection

    class LateModel(Model):
        async def generate(self, **kwargs):
            try:
                await asyncio.sleep(2)
            except asyncio.CancelledError:
                result = await super().generate(**kwargs)
                if late_error:
                    raise RuntimeError("late wrapper error") from None
                return result
            pytest.fail("the provider was never cancelled")

    model = LateModel()
    options = replace(data[3], concurrency=1, max_calls=1, request_timeout_seconds=1)
    result = asyncio.run(_collect_live(data, runner, model, options=options))
    attempt = result["trials"][0]["attempts"][0]
    assert attempt["status"] == "timeout_ambiguous"
    assert attempt["response"] is None
    assert result["completeness"]["completed_trials"] == 0
    assert asyncio.run(_collect_live(data, runner, model, options=options)) == result
    assert model.calls == 1


def test_live_collection_keeps_completion_when_model_raises(live_collection):
    data, runner, Model = live_collection

    class CompletedThenRaisedModel(Model):
        async def generate(self, *, input, tools, tool_choice, config, cache):
            self.calls += 1
            output, event = self.event(input, tools, tool_choice, config)
            current_sink = self.current_sink
            assert current_sink is not None
            current_sink.on_pending(event)
            current_sink.on_complete(event)
            raise RuntimeError("wrapper failed after recording completion")

    limited = replace(data[3], concurrency=1, max_calls=1)
    completed_result = asyncio.run(
        _collect_live(data, runner, CompletedThenRaisedModel(), options=limited)
    )
    assert completed_result["trials"][0]["attempts"][0]["status"] == "completed"


def test_live_collection_locks_checkpoint_and_resumes_after_cancellation(
    live_collection,
):
    data, runner, Model = live_collection
    limited = replace(data[3], concurrency=1, max_calls=1)

    class BlockingModel(Model):
        def __init__(self, started):
            super().__init__()
            self.started = started
            self.cancelled = False

        async def generate(self, *, input, tools, tool_choice, config, cache):
            self.calls += 1
            _, event = self.event(input, tools, tool_choice, config)
            current_sink = self.current_sink
            assert current_sink is not None
            current_sink.on_pending(event)
            self.started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                self.cancelled = True
                raise

    async def cancel_and_check_lock():
        started = asyncio.Event()
        blocking = BlockingModel(started)
        task = asyncio.create_task(
            _collect_live(data, runner, blocking, options=limited)
        )
        await asyncio.wait_for(started.wait(), timeout=2)
        with pytest.raises(InspectJudgeError, match="another collector"):
            await _collect_live(data, runner, Model(), options=limited)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert blocking.cancelled
        replayed = await _collect_live(data, runner, blocking, options=limited)
        assert replayed["trials"][0]["attempts"][0]["status"] == "timeout_ambiguous"
        assert blocking.calls == 1

    asyncio.run(cancel_and_check_lock())


def test_live_collection_redacts_provider_failure_from_checkpoints(live_collection):
    data, secret_runner, Model = live_collection

    class SecretFailureModel(Model):
        async def generate(self, *, input, tools, tool_choice, config, cache):
            self.calls += 1
            _, event = self.event(input, tools, tool_choice, config)
            event.call.response = {"error": "Bearer private-token-at-provider-url"}
            event.output.error = "Bearer private-token-at-provider-url"
            event.error = "Bearer private-token-at-provider-url"
            self.current_sink.on_pending(event)
            raise RuntimeError("Bearer private-token-at-provider-url")

    limited = replace(data[3], concurrency=1, max_calls=1)
    secret_result = asyncio.run(
        _collect_live(data, secret_runner, SecretFailureModel(), options=limited)
    )
    assert b"private-token" not in canonical_payload(secret_result)
    assert all(
        b"private-token" not in path.read_bytes()
        for path in secret_runner.checkpoint_directory.iterdir()
    )
    failed_attempt = secret_result["trials"][0]["attempts"][0]
    assert failed_attempt["status"] == "timeout_ambiguous"
    assert failed_attempt["error"]["code"] == "inspect-call-failed"


def test_live_collection_rejects_symlinked_checkpoint_parent(live_collection, tmp_path):
    from invarlock.filesystem.paths import UnsafePathError

    data, runner, Model = live_collection
    actual_parent = tmp_path / "actual-parent"
    actual_parent.mkdir()
    alias_parent = tmp_path / "alias-parent"
    alias_parent.symlink_to(actual_parent, target_is_directory=True)
    alias_model = Model()
    alias_runner = replace(runner, checkpoint_directory=alias_parent / "checkpoint")
    with pytest.raises(UnsafePathError):
        asyncio.run(_collect_live(data, alias_runner, alias_model))
    assert alias_model.calls == 0
    assert list(actual_parent.iterdir()) == []


def test_live_collection_rejects_nonprivate_checkpoint(live_collection):
    data, runner, Model = live_collection
    runner.checkpoint_directory.mkdir()
    runner.checkpoint_directory.chmod(0o755)
    shared_model = Model()
    with pytest.raises(InspectJudgeError, match="caller-owned and private"):
        asyncio.run(_collect_live(data, runner, shared_model))
    assert shared_model.calls == 0


def test_live_collection_rechecks_checkpoint_after_pacing(
    live_collection, monkeypatch, tmp_path
):
    import invarlock.judge_measurements.runner as runner_module
    from invarlock.filesystem.paths import UnsafePathError

    data, swapped_runner, Model = live_collection
    swapped_model = Model()
    options = replace(data[3], concurrency=1)

    # Replace the checkpoint while the pacer yields, after admission but before dispatch.
    async def swap_at_pacer(_self):
        swapped_runner.checkpoint_directory.rename(tmp_path / "original-checkpoint")
        swapped_runner.checkpoint_directory.mkdir()

    monkeypatch.setattr(runner_module._Pacer, "wait", swap_at_pacer)
    with pytest.raises(UnsafePathError):
        asyncio.run(_collect_live(data, swapped_runner, swapped_model, options=options))
    assert swapped_model.calls == 0
    assert list(swapped_runner.checkpoint_directory.iterdir()) == []
    assert len(list((tmp_path / "original-checkpoint").glob("admission-*"))) == 1


def test_live_collection_rejects_provider_retries(live_collection):
    data, runner, Model = live_collection
    unbounded_provider = Model()
    unbounded_provider.api.client.max_retries = 2
    with pytest.raises(InspectJudgeError, match="provider client"):
        asyncio.run(_collect_live(data, runner, unbounded_provider))
