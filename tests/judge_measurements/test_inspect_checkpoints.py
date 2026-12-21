"""Checkpoint resume, retry eligibility and ownership of Inspect events."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import pytest

from invarlock.judge_measurements import (
    InspectJudgeError,
    RunnerOptions,
    prepare_collection,
    render_request,
)
from invarlock.judge_measurements.contracts import (
    JudgeMeasurementContractError,
    canonical_payload,
)
from tests.judge_measurements._support_runner import (
    _failure,
    frozen_runs,
    ingest,
)
from tests.judge_measurements._support_runner import data as data


def test_parse_failure_is_terminal_on_resume(data):
    exported = copy.deepcopy(data[1])
    exported["samples"][0]["events"][0]["output"]["completion"] = '{"rating":"unknown"}'
    exported["samples"][0]["events"][0]["call"]["response"] = {"rating": "unknown"}
    result = ingest(data, exported)
    assert result["trials"][0]["parse"]["status"] == "invalid"
    prepared = prepare_collection(
        data[0], data[3], checkpoint=result, **frozen_runs(data)
    )
    assert prepared["next_batch"] == []
    assert prepared["terminal_trials"] == 2


def _allow_two_attempts(data):
    from invarlock.judge_measurements.contracts import (
        expected_trial_id,
        measurement_plan_digest,
    )

    plan, exported, _, _ = data
    plan["schedule"]["max_attempts"] = 2
    digest = measurement_plan_digest(plan)
    for sample in exported["samples"]:
        metadata = sample["metadata"]
        metadata["plan_sha256"] = digest
        sample["id"] = expected_trial_id(
            digest, metadata["case_id"], metadata["side"], metadata["repetition"]
        )


def test_transport_retry_retains_failure_and_selects_first_completed(data):
    _allow_two_attempts(data)
    events = data[1]["samples"][0]["events"]
    success = copy.deepcopy(events[0])
    success["uuid"] = "event-transport-retry"
    _failure(events[0], "transport_error")
    events.append(success)
    result = ingest(data)
    trial = result["trials"][0]
    assert trial["selected_attempt"] == 2
    assert [attempt["status"] for attempt in trial["attempts"]] == [
        "transport_error",
        "completed",
    ]
    assert trial["attempts"][1]["source"]["attempt_index"] == 1


def test_resume_only_retries_explicit_transport_failure(data):
    _allow_two_attempts(data)
    event = data[1]["samples"][0]["events"][0]
    _failure(event, "transport_error")
    result = ingest(data)
    prepared = prepare_collection(
        data[0], data[3], checkpoint=result, **frozen_runs(data)
    )
    assert len(prepared["next_batch"]) == 1
    assert prepared["next_batch"][0]["attempt"] == 2
    _failure(event, "timeout_ambiguous")
    result = ingest(data)
    assert (
        prepare_collection(data[0], data[3], checkpoint=result, **frozen_runs(data))[
            "next_batch"
        ]
        == []
    )


def test_refusal_is_retained_and_cannot_be_retried(data):
    _allow_two_attempts(data)
    events = data[1]["samples"][0]["events"]
    success = copy.deepcopy(events[0])
    success["uuid"] = "event-after-refusal"
    _failure(events[0], "refusal")
    result = ingest(data)
    assert result["trials"][0]["parse"]["status"] == "refusal"
    events.append(success)
    with pytest.raises(InspectJudgeError, match="retry a terminal"):
        ingest(data)


def test_resume_requires_authenticated_frozen_runs(data):
    checkpoint = ingest(data)
    with pytest.raises(InspectJudgeError, match="both frozen runs"):
        prepare_collection(data[0], data[3], checkpoint=checkpoint)
    runs = frozen_runs(data)
    runs["baseline_run"]["run_id"] = "changed-identity"
    with pytest.raises(JudgeMeasurementContractError, match="approved plan digest"):
        prepare_collection(data[0], data[3], checkpoint=checkpoint, **runs)


def _resume_checkpoint(data):
    from invarlock.judge_measurements.collector import _LiveCheckpoint

    checkpoint = ingest(data)
    state = _LiveCheckpoint(
        plan=data[0],
        options=data[3],
        exported=copy.deepcopy(data[1]),
        checkpoint=checkpoint,
        frozen_inputs=data[2],
    )
    return state, checkpoint


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda event: event["call"]["request"].update(api_key="secret"), "credential"),
        (lambda event: event["output"].update(request_id=[]), "trial contract"),
        (
            lambda event: event["call"]["response"].update(rating="incorrect"),
            "contradicts its completion",
        ),
        (
            lambda event: event["output"]["usage"].update(input_tokens=10**9),
            "token usage",
        ),
    ],
)
def test_live_incremental_validation_rejects_before_persistence(data, mutate, message):
    state, checkpoint = _resume_checkpoint(data)
    sample = copy.deepcopy(data[1]["samples"][0])
    event = sample["events"][0]
    mutate(event)
    with pytest.raises(
        (InspectJudgeError, JudgeMeasurementContractError), match=message
    ):
        state.replace_event(sample["id"], event)
    assert state.trials[sample["id"]] == checkpoint["trials"][0]


def test_live_incremental_validation_rejects_duplicate_event(data):
    state, _ = _resume_checkpoint(data)
    event = copy.deepcopy(data[1]["samples"][0]["events"][0])
    event["uuid"] = data[1]["samples"][1]["events"][0]["uuid"]
    with pytest.raises(InspectJudgeError, match="duplicate model event"):
        state.replace_event(data[1]["samples"][0]["id"], event)


def test_live_incremental_storage_reservation_bounds_replayed_bytes(data, monkeypatch):
    import invarlock.judge_measurements.collector as collector

    state, _ = _resume_checkpoint(data)
    # Storage must reserve the maximum next event before dispatch even when
    # resource budgets still allow calls. Large quoted text exercises both
    # source-string escaping and the duplicated normalized trial.
    sample = data[1]["samples"][0]
    event = copy.deepcopy(sample["events"][0])
    content = '"\\\n' * 5000
    event["output"]["completion"] = content
    event["call"]["response"] = {
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}]
    }
    state.replace_event(sample["id"], event)
    export = copy.deepcopy(data[1])
    export["samples"][0]["events"] = [event]
    replayed = ingest(data, export)
    assert state._storage_bounds()[0] > len(canonical_payload(replayed))
    assert state.capacity() > 0
    monkeypatch.setattr(collector, "MEASUREMENTS_MAX_BYTES", state.retained_bytes)
    assert state.capacity() == 0
    assert state.capacity_details()["exhausted_resources"] == ["retained_bytes"]


def test_live_incremental_reservations_charge_admissions_once(data):
    from invarlock.judge_measurements.collector import _LiveCheckpoint
    from invarlock.judge_measurements.runner import (
        _admission_event,
        _empty_export,
        _frozen_rows,
    )

    plan, _, _, options = data
    runner = RunnerOptions(Path("unused"), "correctness", 10)
    exported = _empty_export(plan, options, runner)
    checkpoint = ingest(data, exported)
    rows = _frozen_rows(**frozen_runs(data))
    state = _LiveCheckpoint(
        plan=plan,
        options=options,
        exported=exported,
        checkpoint=checkpoint,
        frozen_inputs=rows,
    )
    sample = data[1]["samples"][0]
    event = sample["events"][0]
    request = render_request(
        plan, input_text=rows["case-1"]["input"], answer=rows["case-1"]["baseline"]
    )
    admission = _admission_event(
        trial_id=sample["id"], attempt=1, request=request, options=options
    )
    state.replace_event(sample["id"], admission)
    assert state.spent_calls == 1
    state.replace_event(sample["id"], event)
    assert state.spent_calls == 1
    assert admission["uuid"] not in state.event_ids
    assert event["uuid"] in state.event_ids


@pytest.mark.parametrize("sharded", [False, True])
def test_import_rejects_duplicate_provider_response_ids(data, monkeypatch, sharded):
    import invarlock.judge_measurements.collector as collector

    if sharded:
        monkeypatch.setattr(collector, "MAX_SOURCE_BYTES", 5000)
    exported = copy.deepcopy(data[1])
    exported["samples"][1]["events"][0]["output"]["request_id"] = exported["samples"][
        0
    ]["events"][0]["output"]["request_id"]
    with pytest.raises(JudgeMeasurementContractError, match="provider response ID"):
        ingest(data, exported)


def test_live_checkpoint_preserves_response_ownership_across_resume(data):
    state, checkpoint = _resume_checkpoint(data)
    first, second = copy.deepcopy(data[1]["samples"])
    # Replay of this call retains its ownership; a new event UUID cannot borrow
    # a different call's provider response identity after checkpoint resume.
    state.replace_event(first["id"], first["events"][0])
    event = second["events"][0]
    event["uuid"] = "new-event-with-reused-response"
    event["output"]["request_id"] = first["events"][0]["output"]["request_id"]
    with pytest.raises(InspectJudgeError, match="provider response ID"):
        state.replace_event(second["id"], event)
    assert state.trials[second["id"]] == checkpoint["trials"][1]


def test_retry_cannot_reuse_a_prior_attempt_provider_response_id(data):
    _allow_two_attempts(data)
    events = data[1]["samples"][0]["events"]
    success = copy.deepcopy(events[0])
    success["uuid"] = "event-transport-retry"
    _failure(events[0], "transport_error")
    events[0]["output"]["request_id"] = success["output"]["request_id"]
    events.append(success)
    with pytest.raises(JudgeMeasurementContractError, match="provider response ID"):
        ingest(data)


def test_live_checkpoint_allows_unavailable_response_ids(data):
    state, _ = _resume_checkpoint(data)
    for sample in copy.deepcopy(data[1]["samples"]):
        event = sample["events"][0]
        event["output"]["request_id"] = None
        state.replace_event(sample["id"], event)
    assert state.response_owners == {}


def test_admission_explanations_match_integer_resource_feasibility(data, monkeypatch):
    import random

    import invarlock.judge_measurements.collector as collector

    state, _ = _resume_checkpoint(data)
    retained, sources = state._storage_bounds()
    rng = random.Random(907)
    original = data[3]
    output_per_call = data[0]["judge"]["config"]["max_output_tokens"]
    # Includes ties, residual reservations below one complete call, and all six limits.
    cases = [
        [0] * 6,
        [3] * 6,
        *[[0 if j == i else 4 for j in range(6)] for i in range(6)],
    ]
    cases += [[rng.randrange(-1, 8) for _ in range(6)] for _ in range(80)]
    for allowance in cases:
        state.options = replace(
            original,
            max_calls=state.spent_calls + allowance[0],
            max_input_tokens=(state.spent_calls + allowance[1])
            * original.input_tokens_per_call,
            max_output_tokens=(state.spent_calls + allowance[2]) * output_per_call,
            max_cost_microusd=(state.spent_calls + allowance[3])
            * original.cost_microusd_per_call,
        )
        monkeypatch.setattr(collector, "MAX_SOURCES", sources + 2 * allowance[4] + 1)
        monkeypatch.setattr(
            collector,
            "MEASUREMENTS_MAX_BYTES",
            retained
            + collector.MAX_ADMISSION_GROWTH_BYTES * allowance[5]
            + collector.MAX_ADMISSION_GROWTH_BYTES
            - 1,
        )
        feasible = [
            n
            for n in range(10)
            if state.spent_calls + n <= state.options.max_calls
            and (state.spent_calls + n) * original.input_tokens_per_call
            <= state.options.max_input_tokens
            and (state.spent_calls + n) * output_per_call
            <= state.options.max_output_tokens
            and (state.spent_calls + n) * original.cost_microusd_per_call
            <= state.options.max_cost_microusd
            and sources + 2 * n <= collector.MAX_SOURCES
            and retained + n * collector.MAX_ADMISSION_GROWTH_BYTES
            <= collector.MEASUREMENTS_MAX_BYTES
        ]
        details = state.capacity_details()
        assert details["capacity"] == state.capacity() == max(feasible, default=0)
        assert list(details["remaining_admissions"].values()) == allowance
        assert details["exhausted_resources"] == [
            key for key, n in details["remaining_admissions"].items() if n <= 0
        ]
        assert details["limiting_resources"] == [
            key
            for key, n in details["remaining_admissions"].items()
            if n == min(allowance)
        ]
