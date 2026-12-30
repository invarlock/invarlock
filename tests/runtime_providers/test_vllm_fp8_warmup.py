"""Exercise the opt-in FP8 warmup policy in a CPU-only fake worker."""

import pytest

from invarlock.runtime_providers import vllm_offline as worker
from invarlock.workflows.contracts import digest
from tests.runtime_providers.test_vllm_offline import offline_backend as offline_backend
from tests.runtime_providers.test_vllm_step_budget import (
    worker_backend as worker_backend,
)

WARMUP = "VLLM_DEEP_GEMM_WARMUP"


@pytest.fixture
def fp8(offline_backend, worker_backend, monkeypatch):
    model, runtime, options, calls = worker_backend
    settings = model["settings"]
    settings.update(precision="fp8", deep_gemm_warmup="skip")
    runtime.model_config.quantization = "fp8"
    modules = offline_backend[2]
    imports = []

    def load(name):
        if name == "vllm" or name.startswith("vllm."):
            imports.append((name, worker.os.environ.get(WARMUP)))
        return modules[name]

    monkeypatch.setattr(worker.importlib, "import_module", load)
    return model, runtime, modules, imports, options, calls


@pytest.mark.parametrize("tokenize_only", [True, False])
@pytest.mark.parametrize("invalid", ["fixed", "bf16", "strict", True, 1, None, "auto"])
def test_skip_requires_non_strict_continuous_fp8(fp8, tokenize_only, invalid):
    model, runtime, _, imports, options, calls = fp8
    settings = model["settings"]
    if invalid == "fixed":
        del settings["scheduler"]
    elif invalid == "bf16":
        settings["precision"] = "bf16"
        runtime.model_config.quantization = None
    elif invalid == "strict":
        settings["strict"] = True
        model["batch_size"] = runtime.scheduler_config.max_num_seqs = 1
    else:
        settings["deep_gemm_warmup"] = invalid
    with pytest.raises(ValueError, match="warmup"):
        worker.OfflineEngine(model, tokenize_only=tokenize_only)
    assert not imports and not options and not calls
    assert WARMUP not in worker.os.environ


@pytest.mark.parametrize("tokenize_only", [True, False])
@pytest.mark.parametrize("resolved", ["relax", True, None])
def test_reject_unexpected_backend_warmup(fp8, tokenize_only, resolved):
    model, _, modules, imports, options, calls = fp8
    setattr(modules["vllm.envs"], WARMUP, resolved)
    with pytest.raises(ValueError, match="warmup"):
        worker.OfflineEngine(model, tokenize_only=tokenize_only)
    assert ("vllm", "skip") in imports
    assert not options and not calls


def test_warmup_drift_during_load_closes_engine(fp8):
    model, _, modules, _, _, calls = fp8
    construct = modules["vllm"].LLM

    def override(**options):
        engine = construct(**options)
        setattr(modules["vllm.envs"], WARMUP, "relax")
        return engine

    modules["vllm"].LLM = override
    with pytest.raises(ValueError, match="warmup"):
        worker.OfflineEngine(model, tokenize_only=False)
    assert calls == ["shutdown"]


@pytest.mark.parametrize("tokenize_only", [True, False])
@pytest.mark.parametrize(
    "profile", ["explicit", "invariant", "omitted", "legacy-strict"]
)
def test_fp8_warmup_before_import_and_receipt(fp8, tokenize_only, profile):
    model, runtime, modules, imports, options, calls = fp8
    settings = model["settings"]
    if profile in ("omitted", "legacy-strict"):
        del settings["deep_gemm_warmup"]
    if profile == "legacy-strict":
        del settings["scheduler"]
        settings["strict"] = True
        model["batch_size"] = runtime.scheduler_config.max_num_seqs = 1
    elif profile == "omitted":
        modules["vllm.envs"].VLLM_DEEP_GEMM_WARMUP = "relax"
    elif profile == "invariant":
        settings.update(
            batch_invariant=True,
            token_evidence="sha256-v1",
            engine_step_tokens=model["context"],
        )
        runtime.scheduler_config.max_num_batched_tokens = model["context"]
        modules["vllm.envs"].VLLM_BATCH_INVARIANT = True

    engine = worker.OfflineEngine(model, tokenize_only=tokenize_only)
    try:
        expected = None if profile == "omitted" else "skip"
        assert ("vllm", expected) in imports
        assert all(value == expected for _, value in imports)
        assert worker.os.environ.get(WARMUP) == expected
        assert engine.receipt["model"] == digest(model)
        assert engine.receipt["precision"] == "fp8"
        if profile in ("explicit", "invariant"):
            assert engine.receipt["deep_gemm_warmup"] == "skip"
        else:
            assert "deep_gemm_warmup" not in engine.receipt
        if profile == "invariant":
            assert engine.receipt["batch_invariant"] is True
            assert engine.receipt["token_evidence"] == "sha256-v1"
            assert engine.receipt["engine_step_tokens"] == model["context"]
        if tokenize_only:
            assert not options and engine.stepper is None
        else:
            assert options[0]["quantization"] == "fp8"
            assert options[0]["enforce_eager"] is settings["strict"]
            assert (engine.stepper is None) == (profile == "legacy-strict")
    finally:
        engine.close()
    assert calls == ([] if tokenize_only else ["shutdown"])
