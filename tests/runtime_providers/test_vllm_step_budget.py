"""CPU conformance for continuous vLLM step and live reservation budgets."""

from types import SimpleNamespace

import pytest

from invarlock.runtime_providers.vllm_offline import OfflineEngine
from tests.runtime_providers.test_vllm_offline import offline_backend as offline_backend
from tests.workflows.test_continuous import Steps, request


@pytest.fixture
def worker_backend(offline_backend):
    _, model, modules, runtime, _, core, calls = offline_backend
    model["settings"].update(scheduler="continuous-v1", cache=False)
    runtime.cache_config.enable_prefix_caching = False
    loop = Steps()
    loop.engine_core = core
    loop.vllm_config = runtime
    options = []

    def start(**kwargs):
        options.append(kwargs)
        return SimpleNamespace(llm_engine=loop)

    modules["vllm.v1.engine.llm_engine"] = SimpleNamespace(LLMEngine=Steps)
    modules["vllm.sampling_params"] = SimpleNamespace(
        RequestOutputKind=SimpleNamespace(FINAL_ONLY="final")
    )
    modules["vllm"].LLM = start
    return model, runtime, options, calls


@pytest.mark.parametrize("budget", [None, True, 4096.0, "4096", 4095, 8193])
def test_invalid_step_budget_rejected_before_start(worker_backend, budget):
    model, _, options, calls = worker_backend
    model["settings"]["engine_step_tokens"] = budget
    with pytest.raises(ValueError, match="engine step token"):
        OfflineEngine(model, tokenize_only=True)
    assert not options and not calls


def test_step_budget_requires_continuous_and_room_for_all_slots(worker_backend):
    model, _, options, calls = worker_backend
    settings = model["settings"]
    del settings["scheduler"]
    settings["engine_step_tokens"] = model["context"]
    with pytest.raises(ValueError, match="engine step token"):
        OfflineEngine(model, tokenize_only=True)
    model.update(context=3, output=1)
    settings.update(scheduler="continuous-v1", engine_step_tokens=3)
    with pytest.raises(ValueError, match="engine step token"):
        OfflineEngine(model, tokenize_only=True)
    settings["engine_step_tokens"] = model["batch_size"]
    worker = OfflineEngine(model, tokenize_only=True)
    assert worker.receipt["engine_step_tokens"] == 4
    worker.close()
    assert not options and not calls


@pytest.mark.parametrize("effective", [4096, 8192, 6144.0])
def test_rejects_unplanned_effective_step_budget(worker_backend, effective):
    model, runtime, options, calls = worker_backend
    model["settings"]["engine_step_tokens"] = 6144
    runtime.scheduler_config.max_num_batched_tokens = effective
    with pytest.raises(ValueError, match="unexpected effective"):
        OfflineEngine(model, tokenize_only=False)
    assert options[0]["max_num_batched_tokens"] == 6144
    assert calls == ["shutdown"]


@pytest.mark.parametrize("tokenize_only", [True, False])
@pytest.mark.parametrize("budget", [None, 4096, 6144, 8192])
def test_step_budget_bound_only_when_planned(worker_backend, tokenize_only, budget):
    model, runtime, options, calls = worker_backend
    if budget is not None:
        model["settings"]["engine_step_tokens"] = budget
        runtime.scheduler_config.max_num_batched_tokens = budget
    engine = OfflineEngine(model, tokenize_only=tokenize_only)
    try:
        if budget is None:
            assert "engine_step_tokens" not in engine.receipt
        else:
            assert engine.receipt["engine_step_tokens"] == budget
        if tokenize_only:
            assert options == []
        else:
            assert options[0]["max_num_batched_tokens"] == (budget or 8192)
            assert options[0]["max_num_seqs"] == model["batch_size"]
            assert engine.stepper.model["batch_tokens"] == 8192
    finally:
        engine.close()
    assert calls == ([] if tokenize_only else ["shutdown"])


def test_step_limit_does_not_reduce_active_reservation(worker_backend):
    model, runtime, _, _ = worker_backend
    model["settings"]["engine_step_tokens"] = model["context"]
    runtime.scheduler_config.max_num_batched_tokens = model["context"]
    worker = OfflineEngine(model, tokenize_only=False)
    try:
        # Two full contexts fit exactly across the lifetime of active requests.
        n = model["context"] - model["output"]
        jobs = [request(i, i, n) for i in range(2)]
        with pytest.raises(ValueError, match="active token budget"):
            worker.stepper.tick([*jobs, request(2, 2)], [])
        result = worker.stepper.tick(jobs, [])
        assert result["active"] == [jobs[0]["id"]]
        assert result["done"][0]["id"] == jobs[1]["id"]
    finally:
        worker.close()
