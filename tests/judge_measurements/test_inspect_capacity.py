"""Inspect call budgets, source reservations and replay at scale."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import importlib.metadata
import json
from dataclasses import asdict, replace

import pytest

from invarlock.judge_measurements import (
    InspectJudgeError,
    RunnerOptions,
    collect,
    import_export,
    prepare_collection,
)
from invarlock.judge_measurements.contracts import (
    JudgeMeasurementContractError,
    canonical_payload,
    validate_measurements,
)
from tests.judge_measurements._support_runner import data as data
from tests.judge_measurements._support_runner import (
    frozen_runs,
    ingest,
)


def test_planning_reserves_bounded_batch_and_budget(data):
    plan, _, _, options = data
    prepared = prepare_collection(plan, replace(options, concurrency=1))
    assert len(prepared["next_batch"]) == 1
    assert prepared["pending_trials"] == 2
    assert prepared["minimum_request_spacing_seconds"] == 1
    checkpoint = ingest(data)
    prepared = prepare_collection(
        plan, options, checkpoint=checkpoint, **frozen_runs(data)
    )
    assert prepared["spent_calls"] == 2
    assert prepared["next_batch"] == []
    prepared = prepare_collection(plan, replace(options, max_input_tokens=1))
    assert prepared["budget_exhausted"]
    assert prepared["next_batch"] == []


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("input_tokens", 101, "input token usage"),
        ("output_tokens", 129, "output token usage"),
        ("input_tokens", 30.0, "input token usage"),
    ],
)
def test_import_rejects_usage_outside_per_call_reservations(
    data, field, value, message
):
    exported = copy.deepcopy(data[1])
    exported["samples"][0]["events"][0]["output"]["usage"][field] = value
    with pytest.raises(InspectJudgeError, match=message):
        ingest(data, exported)


def test_completed_call_requires_usage_for_budget_accounting(data):
    exported = copy.deepcopy(data[1])
    exported["samples"][0]["events"][0]["output"]["usage"] = None
    with pytest.raises(InspectJudgeError, match="requires token usage"):
        ingest(data, exported)


@pytest.mark.parametrize(
    ("usage", "message"),
    [
        (None, "requires token usage"),
        ({"input_tokens": 101, "output_tokens": 4}, "input tokens"),
        ({"input_tokens": 10, "output_tokens": 129}, "output tokens"),
    ],
)
def test_core_replay_enforces_retained_per_call_usage_bounds(data, usage, message):
    result = ingest(data)
    retained = json.loads(result["sources"][0]["content"])
    retained["records"][0]["events"][0]["output"]["usage"] = copy.deepcopy(usage)
    retained["records"][0]["trial"]["attempts"][0]["usage"] = copy.deepcopy(usage)
    result["trials"][0]["attempts"][0]["usage"] = copy.deepcopy(usage)
    payload = canonical_payload(retained)
    result["sources"][0].update(
        content=payload.decode(),
        byte_size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    with pytest.raises(JudgeMeasurementContractError, match=message):
        validate_measurements(result, data[0], **frozen_runs(data))


def test_import_enforces_cumulative_call_reservations(data):
    exported = copy.deepcopy(data[1])
    exported["collection"]["max_calls"] = 1
    options = replace(data[3], max_calls=1)
    with pytest.raises(InspectJudgeError, match="call allowance"):
        import_export(
            canonical_payload(exported),
            plan=data[0],
            options=options,
            **frozen_runs(data),
        )


def test_retained_sources_shard_deterministically_and_keep_local_mappings(
    data, monkeypatch
):
    import invarlock.judge_measurements.collector as collector

    monkeypatch.setattr(collector, "MAX_SOURCE_BYTES", 5000)
    result = ingest(data)
    assert result == ingest(data)
    assert [source["source_id"] for source in result["sources"]] == [
        "inspect-export",
        "inspect-export-0002",
    ]
    for source in result["sources"]:
        assert source["byte_size"] <= 5000
        record = json.loads(source["content"])["records"][0]
        mapping = record["trial"]["attempts"][0]["source"]
        assert mapping["source_id"] == source["source_id"]
        assert mapping["record_index"] == 0
    validate_measurements(result, data[0], **frozen_runs(data))


def test_sharded_source_reservations_are_aggregate(data, monkeypatch):
    import invarlock.judge_measurements.collector as collector

    monkeypatch.setattr(collector, "MAX_SOURCE_BYTES", 5000)
    result = ingest(data)
    for source in result["sources"]:
        retained = json.loads(source["content"])
        retained["collection"]["max_calls"] = 1
        payload = canonical_payload(retained)
        source.update(
            content=payload.decode(),
            byte_size=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
        )
    with pytest.raises(JudgeMeasurementContractError, match="aggregate resource"):
        validate_measurements(result, data[0], **frozen_runs(data))


def test_storage_reservation_stops_calls_before_aggregate_exhaustion(data, monkeypatch):
    import invarlock.judge_measurements.collector as collector

    # Plenty of call/token/cost budget; the retained-source reservation alone
    # makes the first provider call inadmissible.
    monkeypatch.setattr(collector, "MEASUREMENTS_MAX_BYTES", 10000)
    batch = prepare_collection(data[0], data[3])
    assert batch["budget_exhausted"] and batch["next_batch"] == []
    assert batch["storage_reservation"]["retained_bytes"] < 10000


def test_source_count_and_single_record_caps_fail_closed(data, monkeypatch):
    import invarlock.judge_measurements.collector as collector

    monkeypatch.setattr(collector, "MAX_SOURCE_BYTES", 5000)
    monkeypatch.setattr(collector, "MAX_SOURCES", 1)
    with pytest.raises(InspectJudgeError, match="source allowance"):
        ingest(data)
    monkeypatch.setattr(collector, "MAX_SOURCE_BYTES", 1000)
    with pytest.raises(InspectJudgeError, match="one retained trial"):
        ingest(data)


def _expand_paired_cases(plan, runs, case_ids):
    """Replicate the first pair and bind both expanded runs to the new case set."""
    from invarlock.evaluation_records.cases import case_set_digest
    from invarlock.evaluation_records.io import run_digest

    plan["sampling"]["case_units"] = [
        {"case_id": case_id, "unit_id": case_id} for case_id in case_ids
    ]
    plan["answer_bindings"] = [
        dict(plan["answer_bindings"][0], case_id=case_id) for case_id in case_ids
    ]
    plan["schedule"]["expected_trials"] = 2 * len(case_ids)
    for side in ("baseline", "subject"):
        run = runs[f"{side}_run"]
        run["records"] = [dict(run["records"][0], id=case_id) for case_id in case_ids]
        plan[f"{side}_run_sha256"] = run_digest(run)
    plan["case_set_sha256"] = case_set_digest(
        {
            "format": "invarlock/evaluation-case-set-v1",
            "cases": [
                {key: record[key] for key in ("id", "input", "expected", "metadata")}
                for record in runs["baseline_run"]["records"]
            ],
        }
    )


def test_reference_capacity_7728_completed_trials_shards_and_replays(data):
    from invarlock.judge_measurements.contracts import (
        expected_trial_id,
        measurement_plan_digest,
    )

    plan, original, _, options = copy.deepcopy(data)
    runs = frozen_runs(data)
    cases = [f"case-{index:04d}" for index in range(3864)]
    _expand_paired_cases(plan, runs, cases)
    digest = measurement_plan_digest(plan)
    exported = dict(original, samples=[])
    for case_id in cases:
        for template in original["samples"]:
            sample = copy.deepcopy(template)
            sample["metadata"].update(case_id=case_id, plan_sha256=digest)
            sample["id"] = expected_trial_id(
                digest, case_id, sample["metadata"]["side"], 1
            )
            sample["events"][0]["uuid"] = f"event-{len(exported['samples'])}"
            sample["events"][0]["output"]["request_id"] = (
                f"response-{len(exported['samples'])}"
            )
            exported["samples"].append(sample)
    options = replace(
        options,
        max_calls=7728,
        max_input_tokens=10**9,
        max_output_tokens=10**9,
        max_cost_microusd=10**9,
    )
    exported["collection"] = asdict(options)
    assert prepare_collection(plan, options)["next_batch"]
    result = import_export(
        canonical_payload(exported), plan=plan, options=options, **runs
    )
    assert result["completeness"]["completed_trials"] == 7728
    assert 1 < len(result["sources"]) <= 1000
    assert max(source["byte_size"] for source in result["sources"]) <= 16 * 1024 * 1024
    assert len(canonical_payload(result)) <= 384 * 1024 * 1024


def test_live_collection_replays_only_at_boundaries_for_thousands_of_slots(
    data, monkeypatch, tmp_path
):
    import invarlock.judge_measurements.runner as live

    plan = copy.deepcopy(data[0])
    runs = frozen_runs(data)
    case_ids = [f"case-{index:04d}" for index in range(600)]
    _expand_paired_cases(plan, runs, case_ids)
    options = replace(
        data[3],
        concurrency=8,
        max_calls=1200,
        max_input_tokens=10**9,
        max_output_tokens=10**9,
        max_cost_microusd=10**9,
    )
    counts = {"calls": 0, "imports": 0, "exports": 0}
    original_import = live.import_export
    original_export = live._checkpoint_export

    def counted_import(*args, **kwargs):
        counts["imports"] += 1
        return original_import(*args, **kwargs)

    def counted_export(*args, **kwargs):
        counts["exports"] += 1
        return original_export(*args, **kwargs)

    async def call_one(*args, request, **kwargs):
        counts["calls"] += 1
        event = copy.deepcopy(data[1]["samples"][0]["events"][0])
        event["uuid"] = f"live-{counts['calls']}"
        event["output"]["request_id"] = f"response-{counts['calls']}"
        event["input"] = request["messages"]
        event["call"]["request"]["messages"] = request["messages"]
        event["config"]["max_connections"] = options.concurrency
        await asyncio.sleep(0)
        return event

    class Model:
        def __str__(self):
            return options.grader

    model = Model()
    monkeypatch.setattr(live, "import_export", counted_import)
    monkeypatch.setattr(live, "_checkpoint_export", counted_export)
    monkeypatch.setattr(live, "_call_one", call_one)
    monkeypatch.setattr(live, "prepare_inspect_config", lambda *_: None)
    monkeypatch.setattr(live, "_require_provider_retries_disabled", lambda _: None)
    monkeypatch.setattr(live, "_require_clean_model_configuration", lambda _: None)
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "0.3.263")
    runner = RunnerOptions(tmp_path / "scaling", "correctness", 120)
    result = asyncio.run(
        collect(plan=plan, options=options, runner=runner, model=model, **runs)
    )
    assert result["completeness"]["completed_trials"] == 1200
    assert counts == {"calls": 1200, "imports": 2, "exports": 2}
    assert len(list(runner.checkpoint_directory.glob("result-*.json"))) == 1200
    # Boundary replay produces exactly the same bytes after restart, and a
    # completed schedule never dispatches another paid call.
    resumed = asyncio.run(
        collect(plan=plan, options=options, runner=runner, model=model, **runs)
    )
    assert resumed == result
    assert counts == {"calls": 1200, "imports": 4, "exports": 4}
