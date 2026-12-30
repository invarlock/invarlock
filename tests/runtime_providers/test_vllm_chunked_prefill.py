"""CPU controls for explicit sub-context prefill steps on a continuous worker."""

import pytest

from invarlock.runtime_providers.vllm_offline import OfflineEngine
from invarlock.workflows.contracts import digest
from invarlock.workflows.providers import providers
from tests.runtime_providers.test_vllm_offline import offline_backend as offline_backend
from tests.runtime_providers.test_vllm_step_budget import (
    worker_backend as worker_backend,
)
from tests.workflows.test_continuous import request


@pytest.fixture
def chunked(worker_backend):
    model, runtime, _, _ = worker_backend
    model["settings"].update(chunked_prefill=True, engine_step_tokens=512)
    runtime.scheduler_config.max_num_batched_tokens = 512
    runtime.scheduler_config.enable_chunked_prefill = True
    runtime.model_config.is_chunked_prefill_supported = True
    return worker_backend


@pytest.mark.parametrize("tokenize_only", [True, False])
@pytest.mark.parametrize("invalid", [False, None, 1, "true", "implicit", "context"])
def test_no_implicit_prefill_policy(chunked, tokenize_only, invalid):
    model, _, options, calls = chunked
    settings = model["settings"]
    if invalid == "implicit":
        del settings["engine_step_tokens"]
    elif invalid == "context":
        settings["engine_step_tokens"] = model["context"]
    else:
        settings["chunked_prefill"] = invalid
    with pytest.raises(ValueError, match="chunked prefill"):
        OfflineEngine(model, tokenize_only=tokenize_only)
    assert not options and not calls


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("scheduler_config", "enable_chunked_prefill"),
        ("model_config", "is_chunked_prefill_supported"),
    ],
)
@pytest.mark.parametrize("effective", [False, None, 1, "true", "missing"])
def test_unsupported_or_dropped_prefill_closes_core(chunked, section, key, effective):
    model, runtime, options, calls = chunked
    group = getattr(runtime, section)
    if effective == "missing":
        delattr(group, key)
    else:
        setattr(group, key, effective)
    with pytest.raises(ValueError, match="chunked prefill"):
        OfflineEngine(model, tokenize_only=False)
    assert options[0]["enable_chunked_prefill"] is True
    assert calls == ["shutdown"]


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("model_config", "max_model_len", 512),
        ("scheduler_config", "max_num_batched_tokens", 4096),
        ("scheduler_config", "max_num_seqs", 1),
        ("cache_config", "enable_prefix_caching", True),
    ],
)
def test_prefill_keeps_existing_runtime_guards(chunked, section, key, value):
    model, runtime, _, calls = chunked
    setattr(getattr(runtime, section), key, value)
    with pytest.raises(ValueError, match="unexpected effective"):
        OfflineEngine(model, tokenize_only=False)
    assert calls == ["shutdown"]


def test_prefill_requires_loader_support_without_fallback(chunked, offline_backend):
    model, _, _, calls = chunked

    def unsupported(**kwargs):
        calls.append(kwargs["enable_chunked_prefill"])
        raise TypeError("unsupported chunked prefill")

    offline_backend[2]["vllm"].LLM = unsupported
    with pytest.raises(TypeError, match="unsupported chunked prefill"):
        OfflineEngine(model, tokenize_only=False)
    assert calls == [True, "partial"]


def test_prefill_exposes_capability_without_enabling_it(worker_backend):
    offline = next(p for p in providers() if p["provider"] == "vllm_offline")
    assert offline["chunked_prefill"] is True
    model, _, options, calls = worker_backend
    engine = OfflineEngine(model, tokenize_only=False)
    try:
        assert "enable_chunked_prefill" not in options[0]
        assert "chunked_prefill" not in engine.receipt
    finally:
        engine.close()
    assert calls == ["shutdown"]


@pytest.mark.parametrize("tokenize_only", [True, False])
@pytest.mark.parametrize("precision", ["bf16", "fp8"])
def test_prefill_keeps_full_prompt_and_output_reserve(
    chunked, offline_backend, tokenize_only, precision
):
    model, runtime, options, calls = chunked
    if precision == "fp8":
        model["settings"].update(
            precision=precision,
            batch_invariant=True,
            token_evidence="sha256-v1",
            deep_gemm_warmup="skip",
        )
        offline_backend[2]["vllm.envs"].VLLM_BATCH_INVARIANT = True
        runtime.model_config.quantization = precision
    engine = OfflineEngine(model, tokenize_only=tokenize_only)
    limit = model["context"] - model["output"]
    text = "a" * (limit - 1) + "z"
    messages = [{"role": "user", "content": text}]
    rendered = digest(list(text.encode()))
    try:
        assert engine.receipt["chunked_prefill"] is True
        assert engine.receipt["engine_step_tokens"] == 512
        assert engine.receipt["model"] == digest(model)
        assert engine.run({"op": "count", "messages": [messages]}) == [
            {"input_tokens": limit, "rendered": rendered}
        ]
        if tokenize_only:
            assert not options and engine.stepper is None
        else:
            assert options[0]["enable_chunked_prefill"] is True
            assert options[0]["max_num_batched_tokens"] == 512
            assert options[0]["max_model_len"] == model["context"] > 512
            assert engine.sampling.max_tokens == model["output"]
            job = {
                "id": digest("job"),
                "scope": digest("session"),
                "messages": messages,
                "rendered": rendered,
            }
            result = engine.run({"op": "tick", "add": [job], "cancel": []})
            reply = result["done"][0]["reply"]
            assert reply["rendered"] == rendered and reply["input_tokens"] == limit
            if precision == "fp8":
                assert reply["tokens"]["sha256"] == digest([1])
            too_long = dict(
                job,
                id=digest("overflow"),
                messages=[{"role": "user", "content": text + "b"}],
                rendered=digest(list((text + "b").encode())),
            )
            with pytest.raises(ValueError, match="exceeds context"):
                engine.run({"op": "tick", "add": [too_long], "cancel": []})
            assert len(engine.stepper.engine.adds) == 1
    finally:
        engine.close()
    assert calls == ([] if tokenize_only else ["shutdown"])


def test_unfinished_prefill_reserves_full_context_until_abort(chunked):
    model, _, _, calls = chunked
    engine = OfflineEngine(model, tokenize_only=False)
    stepper = engine.stepper
    loop = stepper.engine
    loop.emit = lambda: []  # No first token before the next cancellation poll.
    limit = model["context"] - model["output"]
    a, b = request(1, 1, limit), request(2, 2, limit)
    try:
        assert stepper.tick([a, b], [])["active"] == [a["id"], b["id"]]
        with pytest.raises(ValueError, match="active token budget"):
            stepper.tick([request(3, 3)], [])
        assert stepper.tick([], [a["id"]])["active"] == [b["id"]]
    finally:
        engine.close()
    assert loop.aborts == [[a["id"]], [b["id"]]]
    assert calls == ["shutdown"]
