"""Plan validation and call admission for compatible judge services."""

from __future__ import annotations

import asyncio

import pytest

from invarlock.judge_measurements.contracts import JudgeMeasurementContractError
from invarlock.judge_measurements.openai_compatible import (
    OpenAICompatibleJudgeError,
    OpenAICompatibleJudgeOptions,
    collect_openai_compatible,
    preflight_openai_compatible,
    validate_openai_compatible_collection,
)
from tests.judge_measurements._support_openai_compatible import (
    _inputs,
    _install_transport,
)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda plan: plan["judge"].update(requested_model="other"),
        lambda plan: plan["judge"]["config"].update(reasoning_effort="low"),
        lambda plan: plan["schedule"].update(
            max_attempts=2, retry_on=["transport_error"]
        ),
    ],
)
def test_endpoint_plan_constraints_reject_misbound_or_retrying_plans(
    tmp_path, mutation
):
    plan, collection, *_ = _inputs(tmp_path)
    mutation(plan)
    with pytest.raises((OpenAICompatibleJudgeError, JudgeMeasurementContractError)):
        validate_openai_compatible_collection(collection, plan)


@pytest.mark.parametrize("field", ["max_calls", "max_output_tokens"])
def test_endpoint_budgets_must_reserve_the_complete_plan(tmp_path, field):
    plan, collection, *_ = _inputs(tmp_path)
    collection[field] = 1
    with pytest.raises(OpenAICompatibleJudgeError, match="reserve every"):
        validate_openai_compatible_collection(collection, plan)


def test_endpoint_plan_rejects_source_count_before_rendering(tmp_path, monkeypatch):
    from invarlock.judge_measurements import openai_compatible

    plan, collection, baseline, subject = _inputs(tmp_path)
    binding = plan["answer_bindings"][0]
    plan["answer_bindings"] = [
        {**binding, "case_id": f"case-{index:03d}"} for index in range(101)
    ]
    plan["sampling"]["case_units"] = [
        {"case_id": item["case_id"], "unit_id": item["case_id"]}
        for item in plan["answer_bindings"]
    ]
    plan["schedule"].update(repetitions=5, expected_trials=1010)
    collection.update(max_calls=1010, max_output_tokens=1010 * 128)
    with pytest.raises(OpenAICompatibleJudgeError, match="source-count limit"):
        validate_openai_compatible_collection(collection, plan)

    monkeypatch.setattr(
        openai_compatible,
        "render_judge_request",
        lambda *_args, **_kwargs: pytest.fail("oversized plan rendered a request"),
    )
    with pytest.raises(OpenAICompatibleJudgeError, match="source-count limit"):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
        )


def test_endpoint_input_budget_stops_at_first_exceeding_request(tmp_path, monkeypatch):
    from invarlock.judge_measurements import openai_compatible

    plan, collection, baseline, subject = _inputs(tmp_path)
    collection["max_input_bytes"] = 1
    monkeypatch.setenv("INVARLOCK_ALLOW_JUDGE_NETWORK", "1")
    rendered = 0
    original = openai_compatible.render_judge_request

    def counted_render(*args, **kwargs):
        nonlocal rendered
        rendered += 1
        if rendered > 1:
            pytest.fail("collector rendered after exhausting the input-byte budget")
        return original(*args, **kwargs)

    monkeypatch.setattr(openai_compatible, "render_judge_request", counted_render)
    monkeypatch.setattr(
        openai_compatible,
        "_client",
        lambda *_args, **_kwargs: pytest.fail("input budget admitted a network call"),
    )
    with pytest.raises(OpenAICompatibleJudgeError, match="input-byte reservation"):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
        )
    assert rendered == 1


def test_preflight_rejects_missing_wrong_dependency_and_credential(
    tmp_path, monkeypatch
):
    from invarlock.judge_measurements import openai_compatible

    plan, collection, *_ = _inputs(tmp_path)
    monkeypatch.setattr(
        openai_compatible.importlib.metadata,
        "version",
        lambda _name: (_ for _ in ()).throw(
            openai_compatible.importlib.metadata.PackageNotFoundError
        ),
    )
    with pytest.raises(OpenAICompatibleJudgeError, match="httpx==0.28.1"):
        preflight_openai_compatible(collection, plan)
    monkeypatch.setattr(
        openai_compatible.importlib.metadata, "version", lambda _name: "0"
    )
    with pytest.raises(OpenAICompatibleJudgeError, match="httpx==0.28.1"):
        preflight_openai_compatible(collection, plan)
    monkeypatch.setattr(
        openai_compatible.importlib.metadata, "version", lambda _name: "0.28.1"
    )
    collection["authentication"] = "bearer_env"
    monkeypatch.delenv("INVARLOCK_OPENAI_COMPATIBLE_API_KEY", raising=False)
    with pytest.raises(OpenAICompatibleJudgeError, match="must be set"):
        preflight_openai_compatible(collection, plan)


def test_small_collection_can_run_without_checkpoint(tmp_path, monkeypatch):
    plan, collection, baseline, subject = _inputs(tmp_path)
    calls = _install_transport(monkeypatch)
    measurements = collect_openai_compatible(
        plan,
        configuration=collection,
        baseline_run=baseline,
        subject_run=subject,
    )
    assert measurements["completeness"]["completed_trials"] == 4
    assert len(calls) == 4


def test_collection_rejects_network_input_and_client_before_admission(
    tmp_path, monkeypatch
):
    from invarlock.judge_measurements import openai_compatible

    plan, collection, baseline, subject = _inputs(tmp_path)
    monkeypatch.delenv("INVARLOCK_ALLOW_JUDGE_NETWORK", raising=False)
    monkeypatch.setattr(openai_compatible, "network_policy_allows", lambda: False)
    with pytest.raises(OpenAICompatibleJudgeError, match="allowed network policy"):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
        )

    monkeypatch.setenv("INVARLOCK_ALLOW_JUDGE_NETWORK", "1")
    too_small = dict(collection)
    too_small["max_input_bytes"] = 1
    with pytest.raises(OpenAICompatibleJudgeError, match="input-byte reservation"):
        collect_openai_compatible(
            plan,
            configuration=too_small,
            baseline_run=baseline,
            subject_run=subject,
        )

    monkeypatch.setattr(
        openai_compatible,
        "_client",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("private")),
    )
    checkpoint = tmp_path / "client-checkpoint"
    with pytest.raises(OpenAICompatibleJudgeError, match="could not be initialized"):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
            options=OpenAICompatibleJudgeOptions(checkpoint_directory=checkpoint),
        )
    assert not list(checkpoint.glob("admission-*.json"))


def test_collection_capacity_and_credential_defenses_run_before_calls(
    tmp_path, monkeypatch
):
    from invarlock.judge_measurements import openai_compatible

    plan, collection, baseline, subject = _inputs(tmp_path)
    monkeypatch.setenv("INVARLOCK_ALLOW_JUDGE_NETWORK", "1")
    monkeypatch.setattr(
        openai_compatible,
        "_NEXT_SOURCE_RESERVATION_BYTES",
        openai_compatible.MEASUREMENTS_MAX_BYTES,
    )
    with pytest.raises(OpenAICompatibleJudgeError, match="durable checkpoint"):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
        )
    with pytest.raises(OpenAICompatibleJudgeError, match="capacity was exhausted"):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
            options=OpenAICompatibleJudgeOptions(
                checkpoint_directory=tmp_path / "capacity-checkpoint"
            ),
        )

    monkeypatch.setattr(openai_compatible, "preflight_openai_compatible", lambda *_: {})
    collection["authentication"] = "bearer_env"
    monkeypatch.delenv("INVARLOCK_OPENAI_COMPATIBLE_API_KEY", raising=False)
    monkeypatch.setattr(openai_compatible, "_NEXT_SOURCE_RESERVATION_BYTES", 1)
    with pytest.raises(OpenAICompatibleJudgeError, match="must be set"):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
        )


def test_active_event_loop_rejects_before_checkpoint(tmp_path):
    plan, collection, baseline, subject = _inputs(tmp_path)
    checkpoint = tmp_path / "checkpoint"

    async def invoke():
        with pytest.raises(OpenAICompatibleJudgeError, match="active event loop"):
            collect_openai_compatible(
                plan,
                configuration=collection,
                baseline_run=baseline,
                subject_run=subject,
                options=OpenAICompatibleJudgeOptions(checkpoint_directory=checkpoint),
            )

    asyncio.run(invoke())
    assert not checkpoint.exists()
