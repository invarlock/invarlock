from __future__ import annotations

import asyncio
import copy
import json
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from invarlock.filesystem.paths import pinned_directory
from invarlock.judge_measurements import (
    InspectJudgeError,
    RunnerOptions,
    collect,
)
from invarlock.judge_measurements import runner as live
from invarlock.judge_measurements.contracts import canonical_payload
from tests.judge_measurements._support_runner import Config, _set_attribute
from tests.judge_measurements._support_runner import inputs as inputs


@pytest.fixture
def runner_options(tmp_path):
    return RunnerOptions(tmp_path / "checkpoint", "correctness", 30)


def test_batch_cancellation_retains_finished_calls_once_and_propagates():
    async def exercise():
        started = asyncio.Event()
        saved = asyncio.Event()
        writes = []

        async def first():
            await started.wait()
            return "first", {"rating": "yes"}

        async def pending():
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                # The provider returned a result as the caller stopped the batch.
                return "last", {"rating": "no"}

        def write(trial, event):
            writes.append((trial, event))
            saved.set()

        calls = [asyncio.create_task(first()), asyncio.create_task(pending())]
        batch = asyncio.create_task(
            live._retain_batch_results(
                calls,
                remaining=30,
                write_result=write,
                stopped=lambda reason: pytest.fail(f"unexpected stop: {reason}"),
            )
        )
        await asyncio.wait_for(saved.wait(), timeout=5)
        batch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await batch
        assert all(call.done() for call in calls)
        assert writes == [("first", {"rating": "yes"}), ("last", {"rating": "no"})]

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("provider", "model_name"),
    [
        ("anthropic", "claude-sonnet-4-7"),
        ("google", "gemini-3-flash"),
    ],
)
@pytest.mark.parametrize("reasoning_effort", [None, "none"])
def test_direct_collection_rejects_unqualified_provider_before_checkpoint(
    inputs, runner_options, provider, model_name, reasoning_effort
):
    grader = f"{provider}/{model_name}"
    inputs["plan"]["judge"].update(
        provider=provider,
        requested_model=grader,
        approved_resolved_models=[model_name],
    )
    inputs["plan"]["judge"]["config"].update(
        reasoning_effort=reasoning_effort, temperature="1"
    )
    options = replace(inputs["options"], grader=grader)
    with pytest.raises(InspectJudgeError, match="live wire shape is not qualified"):
        asyncio.run(
            collect(
                plan=inputs["plan"],
                options=options,
                runner=runner_options,
                model=object(),
                baseline_run=inputs["baseline_run"],
                subject_run=inputs["subject_run"],
            )
        )
    assert not runner_options.checkpoint_directory.exists()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("checkpoint_directory", "checkpoint", "must be a Path"),
        ("scorer_id", "", "bounded identifier"),
        ("scorer_id", "grader/other", "bounded identifier"),
        ("scorer_id", "x" * 129, "bounded identifier"),
        ("invocation_timeout_seconds", True, "between 1 and 604800"),
        ("invocation_timeout_seconds", 0, "between 1 and 604800"),
        ("invocation_timeout_seconds", 604801, "between 1 and 604800"),
    ],
)
def test_runner_options_reject_unsafe_identity_and_unbounded_deadlines(
    runner_options, field, value, message
):
    with pytest.raises(InspectJudgeError, match=message):
        replace(runner_options, **{field: value}).validate()
    assert not runner_options.checkpoint_directory.exists()


@pytest.mark.parametrize("phase", ["pending", "complete"])
def test_event_sink_preserves_first_event_when_a_second_is_emitted(phase):
    sink = live._EventSink()
    first, second = object(), object()
    emit = getattr(sink, f"on_{phase}")
    emit(first)
    with pytest.raises(InspectJudgeError, match="more than one model event"):
        emit(second)
    assert getattr(sink, phase) is first


def test_checkpoint_cannot_resume_with_a_different_scorer(inputs, runner_options):
    with pinned_directory(runner_options.checkpoint_directory, create=True) as fd:
        live._initialize_checkpoint(
            inputs["plan"], inputs["options"], runner_options, fd
        )
        header = runner_options.checkpoint_directory / "collection.json"
        original = header.read_bytes()
        with pytest.raises(InspectJudgeError, match="checkpoint identity differs"):
            live._initialize_checkpoint(
                inputs["plan"],
                inputs["options"],
                replace(runner_options, scorer_id="different-rubric"),
                fd,
            )
        assert header.read_bytes() == original


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("unknown_file", "unknown entry"),
        ("wrong_shape", "unsupported shape"),
        ("unknown_trial", "unknown identity"),
        ("boolean_attempt", "unknown identity"),
        ("duplicate_admission", "duplicate admissions"),
        ("duplicate_result", "duplicate results"),
        ("unadmitted_result", "no prior call admission"),
        ("missing_attempt", "missing, duplicated, or reordered"),
    ],
)
def test_checkpoint_replay_rejects_ambiguous_attempt_history(
    inputs, runner_options, corruption, message
):
    sample = inputs["export"]["samples"][0]
    record = {"trial_id": sample["id"], "attempt": 1, "event": sample["events"][0]}
    files = {"admission-one.json": record}
    if corruption == "unknown_file":
        files = {"unexpected.json": record}
    elif corruption == "wrong_shape":
        files["admission-one.json"] = {"trial_id": sample["id"]}
    elif corruption == "unknown_trial":
        record["trial_id"] = "unplanned-trial"
    elif corruption == "boolean_attempt":
        record["attempt"] = True
    elif corruption == "duplicate_admission":
        files["admission-two.json"] = record
    elif corruption == "duplicate_result":
        files.update({"result-one.json": record, "result-two.json": record})
    elif corruption == "unadmitted_result":
        files = {"result-one.json": record}
    elif corruption == "missing_attempt":
        record["attempt"] = 2

    with pinned_directory(runner_options.checkpoint_directory, create=True) as fd:
        for name, value in files.items():
            (runner_options.checkpoint_directory / name).write_bytes(
                canonical_payload(value)
            )
        before = {
            path.name: path.read_bytes()
            for path in runner_options.checkpoint_directory.iterdir()
        }
        with pytest.raises(InspectJudgeError, match=message):
            live._checkpoint_export(
                inputs["plan"], inputs["options"], runner_options, fd
            )
        assert {
            path.name: path.read_bytes()
            for path in runner_options.checkpoint_directory.iterdir()
        } == before


def test_collection_lock_rejects_shared_permissions_and_can_recover(runner_options):
    with pinned_directory(runner_options.checkpoint_directory, create=True) as fd:
        lock = runner_options.checkpoint_directory / ".collection.lock"
        lock.touch(mode=0o644)
        lock.chmod(0o644)
        with pytest.raises(InspectJudgeError, match="safe regular file"):
            with live._collection_lock(fd):
                pytest.fail("unsafe lock was accepted")
        lock.chmod(0o600)
        with live._collection_lock(fd) as descriptor:
            os.fstat(descriptor)
        with pytest.raises(OSError):
            os.fstat(descriptor)


class NoCallModel:
    def __init__(self):
        self.name = "example-judge"
        self.config = Config()
        self.api = SimpleNamespace(
            client=SimpleNamespace(max_retries=0),
            responses_api=False,
            model_args={},
        )
        self.model_args = {}
        self.calls = 0

    def __str__(self):
        return self.name

    async def generate(self, **kwargs):
        self.calls += 1
        pytest.fail("invalid collection configuration dispatched a provider call")


@pytest.mark.parametrize(
    ("stop", "expected"),
    [
        ("complete", "complete"),
        ("capacity", "capacity_exhausted"),
        ("before_deadline", "deadline"),
        ("during_deadline", "deadline"),
    ],
)
def test_live_stop_reason_reports_actual_admission_boundary(
    inputs, runner_options, monkeypatch, stop, expected
):
    monkeypatch.setattr(live.importlib.metadata, "version", lambda _: "0.3.263")
    monkeypatch.setattr(live, "prepare_inspect_config", lambda *_: None)
    calls = []

    async def call_one(*_args, request, **_kwargs):
        calls.append(request)
        if stop == "during_deadline":
            await asyncio.Future()
        event = copy.deepcopy(inputs["export"]["samples"][0]["events"][0])
        event["uuid"] = f"event-{len(calls)}"
        event["output"]["request_id"] = f"response-{len(calls)}"
        event["input"] = request["messages"]
        event["call"]["request"]["messages"] = request["messages"]
        return event

    monkeypatch.setattr(live, "_call_one", call_one)
    if stop == "capacity":
        from invarlock.judge_measurements import collector as planning

        # Actual live storage accounting can be stricter than the public batch
        # planner. The runner must report its own terminal admission boundary.
        monkeypatch.setattr(planning, "MAX_SOURCES", 2)
        assert not planning.prepare_collection(inputs["plan"], inputs["options"])[
            "budget_exhausted"
        ]
    elif stop == "before_deadline":
        times = iter((0, 2))
        monkeypatch.setattr(
            live, "time", SimpleNamespace(monotonic=lambda: next(times))
        )
    stops = []
    result = asyncio.run(
        collect(
            plan=inputs["plan"],
            options=inputs["options"],
            runner=replace(runner_options, invocation_timeout_seconds=1),
            model=NoCallModel(),
            baseline_run=inputs["baseline_run"],
            subject_run=inputs["subject_run"],
            on_stop=stops.append,
        )
    )
    assert stops == [expected]
    assert result["completeness"]["completed_trials"] == (
        2 if stop == "complete" else 0
    )
    if stop in {"capacity", "before_deadline"}:
        assert calls == []
        assert all(not trial["attempts"] for trial in result["trials"])


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("config",), None, "configuration is unavailable"),
        (("config", "temperature"), 0, "inherited settings"),
        (("api", "responses_api"), True, "chat-completion API"),
        (("api", "service_tier"), "priority", "service tier"),
        (("api", "service_tier"), "auto", "service tier"),
        (("model_args",), {"service_tier": "flex"}, "model_args"),
        (("model_args",), {"base_url": "https://example.com"}, "model_args"),
        (("api", "model_args"), {"max_retries": 2}, "model_args"),
        (("api", "model_args"), [], "model_args"),
        (("name",), "unapproved-judge", "model identity differs"),
    ],
)
def test_collection_rejects_inherited_model_settings_before_admission(
    inputs, runner_options, monkeypatch, path, value, message
):
    monkeypatch.setattr(live.importlib.metadata, "version", lambda _: "0.3.263")
    model = NoCallModel()
    _set_attribute(model, path, value)
    with pytest.raises(InspectJudgeError, match=message):
        asyncio.run(
            collect(
                plan=inputs["plan"],
                options=inputs["options"],
                runner=runner_options,
                model=model,
                baseline_run=inputs["baseline_run"],
                subject_run=inputs["subject_run"],
            )
        )
    assert model.calls == 0
    assert list(runner_options.checkpoint_directory.iterdir()) == []


@pytest.mark.parametrize(
    ("profile", "message"),
    [
        ("historical", "requires current Inspect version"),
        ("installed_version", "unsupported installed Inspect version"),
        ("retries", "requires max_attempts=1"),
    ],
)
def test_live_collection_rejects_unsupported_execution_profile(
    inputs, runner_options, monkeypatch, profile, message
):
    monkeypatch.setattr(
        live.importlib.metadata,
        "version",
        lambda _: "0.3.999" if profile == "installed_version" else "0.3.263",
    )
    options = inputs["options"]
    if profile == "historical":
        options = replace(options, inspect_version="0.3.254")
    elif profile == "retries":
        inputs["plan"]["schedule"].update(max_attempts=2, retry_on=["transport_error"])
    model = NoCallModel()
    with pytest.raises(InspectJudgeError, match=message):
        asyncio.run(
            collect(
                plan=inputs["plan"],
                options=options,
                runner=runner_options,
                model=model,
                baseline_run=inputs["baseline_run"],
                subject_run=inputs["subject_run"],
            )
        )
    assert model.calls == 0
    assert not list(runner_options.checkpoint_directory.glob("*.json"))


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("record_type", "invalid record"),
        ("record_id", "invalid record"),
        ("paired_input", "paired inputs differ"),
        ("input_type", "require text inputs and outputs"),
        ("output_type", "require text inputs and outputs"),
    ],
)
def test_frozen_rows_reject_ungradeable_pairs(inputs, corruption, message):
    baseline = inputs["baseline_run"]
    subject = inputs["subject_run"]
    if corruption == "record_type":
        baseline["records"][0] = "not a record"
    elif corruption == "record_id":
        baseline["records"][0]["id"] = None
    elif corruption == "paired_input":
        subject["records"][0]["input"] = "Different task"
    elif corruption == "input_type":
        baseline["records"][0]["input"] = ["not text"]
    else:
        subject["records"][0]["output"] = None
    with pytest.raises(InspectJudgeError, match=message):
        live._frozen_rows(baseline, subject)


@pytest.mark.parametrize("failure", ["body", "unlock"])
def test_collection_lock_closes_on_body_and_unlock_failures(
    runner_options, monkeypatch, failure
):
    original_flock = live.fcntl.flock

    def flock(descriptor, operation):
        if failure == "unlock" and operation == live.fcntl.LOCK_UN:
            raise OSError("unlock failed")
        return original_flock(descriptor, operation)

    monkeypatch.setattr(live.fcntl, "flock", flock)
    with pinned_directory(runner_options.checkpoint_directory, create=True) as fd:
        with pytest.raises(OSError, match=failure):
            with live._collection_lock(fd) as descriptor:
                if failure == "body":
                    raise OSError("body failed")
        with pytest.raises(OSError):
            os.fstat(descriptor)


def test_anthropic_caller_cannot_bypass_continuation_reservation_guard():
    class Model(NoCallModel):
        def __str__(self):
            return "anthropic/claude-sonnet-4-5"

    model = Model()
    with pytest.raises(InspectJudgeError, match="configured single-attempt"):
        live._require_provider_retries_disabled(model)
    assert model.calls == 0


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, "1", 1_000_001])
def test_graceful_batch_limit_rejects_invalid_values(runner_options, value):
    with pytest.raises(InspectJudgeError, match="stop_after_batches"):
        replace(runner_options, stop_after_batches=value).validate()
    assert not runner_options.checkpoint_directory.exists()


@pytest.mark.parametrize(
    ("budget", "resume_limit", "expected_calls", "expected_stop"),
    [
        ({}, None, 4, "complete"),
        ({}, 1, 4, "complete"),
        ({"max_calls": 3}, None, 3, "capacity_exhausted"),
        ({"max_cost_microusd": 300}, None, 3, "capacity_exhausted"),
        ({"max_input_tokens": 300}, None, 3, "capacity_exhausted"),
        ({"max_output_tokens": 384}, None, 3, "capacity_exhausted"),
    ],
)
def test_graceful_stop_retains_entire_batch_and_resumes_original_budget(
    inputs,
    runner_options,
    monkeypatch,
    budget,
    resume_limit,
    expected_calls,
    expected_stop,
):
    monkeypatch.setattr(live.importlib.metadata, "version", lambda _: "0.3.263")
    monkeypatch.setattr(live, "prepare_inspect_config", lambda *_: None)
    plan = copy.deepcopy(inputs["plan"])
    plan["schedule"].update(repetitions=2, expected_trials=4)
    options = replace(inputs["options"], concurrency=2, **budget)
    calls = []

    async def completed_call(*_args, request, **_kwargs):
        identity = len(calls)
        calls.append(request)
        await asyncio.sleep(0)
        event = copy.deepcopy(inputs["export"]["samples"][0]["events"][0])
        event["uuid"] = f"event-graceful-{identity}"
        event["output"]["request_id"] = f"response-graceful-{identity}"
        event["input"] = request["messages"]
        event["call"]["request"]["messages"] = request["messages"]
        return event

    monkeypatch.setattr(live, "_call_one", completed_call)
    runner = replace(runner_options, stop_after_batches=1)
    arguments = {
        "plan": plan,
        "options": options,
        "model": NoCallModel(),
        "baseline_run": inputs["baseline_run"],
        "subject_run": inputs["subject_run"],
    }
    stops = []

    def stopped(reason):
        # The callback observes both durably finished attempts and no next
        # admission, even though two eligible trials remain in the frozen plan.
        assert len(list(runner.checkpoint_directory.glob("result-*.json"))) == 2
        assert len(list(runner.checkpoint_directory.glob("admission-*.json"))) == 2
        stops.append(reason)

    status = {"stale": True}
    first = asyncio.run(
        collect(**arguments, runner=runner, on_stop=stopped, status=status)
    )
    assert status == {"stop_reason": "requested"}
    assert stops == ["requested"]
    assert len(calls) == 2
    assert first["completeness"]["completed_trials"] == 2
    assert sum(not trial["attempts"] for trial in first["trials"]) == 2
    original = {
        path.name: path.read_bytes()
        for path in runner.checkpoint_directory.glob("*.json")
    }
    assert "stop_after_batches" not in json.loads(original["collection.json"])
    resumed_stops = []
    resumed = asyncio.run(
        collect(
            **arguments,
            runner=replace(runner, stop_after_batches=resume_limit),
            on_stop=resumed_stops.append,
            status=status,
        )
    )
    assert len(calls) == expected_calls
    assert resumed_stops == [expected_stop]
    assert status["stop_reason"] == expected_stop
    if expected_stop == "capacity_exhausted":
        resource = {
            "max_calls": "calls",
            "max_cost_microusd": "cost_reservation",
            "max_input_tokens": "input_token_reservation",
            "max_output_tokens": "output_token_reservation",
        }[next(iter(budget))]
        assert status["capacity"]["capacity"] == 0
        assert status["capacity"]["exhausted_resources"] == [resource]
        assert status["capacity"]["remaining_admissions"][resource] == 0
    else:
        assert "capacity" not in status
    assert resumed["completeness"]["completed_trials"] == expected_calls
    assert all(
        (runner.checkpoint_directory / name).read_bytes() == raw
        for name, raw in original.items()
    )
    assert all(len(trial["attempts"]) <= 1 for trial in resumed["trials"])
    # Diagnostics are external to measurements and do not change resumed evidence.
    replayed = asyncio.run(collect(**arguments, runner=runner))
    assert replayed == resumed
    assert len(calls) == expected_calls


@pytest.mark.parametrize(
    "max_calls,reason", [(1, "capacity_exhausted"), (10, "complete")]
)
def test_terminal_collection_reason_precedes_graceful_request(
    inputs, runner_options, monkeypatch, max_calls, reason
):
    monkeypatch.setattr(live.importlib.metadata, "version", lambda _: "0.3.263")
    monkeypatch.setattr(live, "prepare_inspect_config", lambda *_: None)
    calls = []

    async def completed_call(*_args, request, **_kwargs):
        calls.append(request)
        event = copy.deepcopy(inputs["export"]["samples"][0]["events"][0])
        event["uuid"] = f"event-terminal-{len(calls)}"
        event["output"]["request_id"] = f"response-terminal-{len(calls)}"
        event["input"] = request["messages"]
        event["call"]["request"]["messages"] = request["messages"]
        return event

    monkeypatch.setattr(live, "_call_one", completed_call)
    stops = []
    asyncio.run(
        collect(
            plan=inputs["plan"],
            options=replace(inputs["options"], max_calls=max_calls),
            runner=replace(runner_options, stop_after_batches=1),
            model=NoCallModel(),
            baseline_run=inputs["baseline_run"],
            subject_run=inputs["subject_run"],
            on_stop=stops.append,
        )
    )
    assert stops == [reason]


def test_failed_invocation_clears_stale_collection_diagnostics(inputs, runner_options):
    status = {"stop_reason": "capacity_exhausted", "capacity": {"capacity": 0}}
    with pytest.raises(InspectJudgeError):
        asyncio.run(
            collect(
                plan=inputs["plan"],
                options=replace(inputs["options"], max_calls=0),
                runner=runner_options,
                model=NoCallModel(),
                baseline_run=inputs["baseline_run"],
                subject_run=inputs["subject_run"],
                status=status,
            )
        )
    assert status == {}
