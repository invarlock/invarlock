"""CPU conformance for optional output and worker admission evidence."""

from types import SimpleNamespace

import pytest

from invarlock.runtime_providers.vllm_offline import OfflineEngine
from invarlock.runtime_providers.vllm_steps import Stepper
from invarlock.workflows.contracts import digest
from tests.runtime_providers.test_vllm_offline import offline_backend as offline_backend
from tests.workflows.test_continuous import Steps, request


def model():
    return {
        "settings": {
            "token_evidence": "sha256-v1",
            "scheduler": "continuous-v1",
            "stop_ids": [42, 57],
            "cache": False,
        },
        "context": 32,
        "batch_tokens": 96,
        "batch_size": 3,
        "output": 3,
    }


def complete(engine, job, ids, finish="stop", reason=None):
    prompt = engine.active.pop(job["id"])
    choice = SimpleNamespace(
        text="reply", token_ids=ids, finish_reason=finish, stop_reason=reason
    )
    return SimpleNamespace(
        request_id=job["id"],
        prompt_token_ids=prompt["prompt_token_ids"],
        finished=True,
        outputs=[choice],
    )


def test_admission_evidence_survives_refill_and_reverse_completion():
    engine = Steps()
    runner = Stepper(engine, model(), object())
    a, b, c, d = [request(i, i) for i in range(4)]
    engine.emit = lambda: [complete(engine, b, (0, 42), reason=42)]
    first = runner.tick([a, b, c], [])
    reply = first["done"][0]["reply"]
    expected = {
        "sha256": digest([0, 42]),
        "stop_id": 42,
        "ordinal": 1,
        "worker": digest(runner.nonce),
        "cohort": digest(sorted(j["scope"] for j in [a, b, c])),
        "width": 3,
    }
    assert reply["tokens"] == expected
    assert reply["output_tokens"] == 2
    engine.emit = lambda: [
        complete(engine, d, [11, 12, 13], "length"),
        complete(engine, c, [7]),
    ]
    second = runner.tick([d], [a["id"]])
    refilled, survivor = second["done"]
    assert refilled["reply"]["tokens"] == {
        **expected,
        "sha256": digest([11, 12, 13]),
        "stop_id": None,
        "ordinal": 3,
        "width": 2,
        "cohort": digest(sorted([c["scope"], d["scope"]])),
    }
    assert survivor["reply"]["tokens"] == {
        **expected,
        "sha256": digest([7]),
        "stop_id": None,
        "ordinal": 2,
    }
    runner.close()
    restarted = Stepper(Steps(), model(), object())
    fresh = restarted.tick([a], [])["done"][0]["reply"]["tokens"]
    assert fresh["worker"] != expected["worker"]
    assert fresh["ordinal"] == 0 and fresh["width"] == 1


@pytest.mark.parametrize(
    ("ids", "finish", "reason"),
    [
        ([], "stop", None),
        ([True], "stop", None),
        ([1.0], "stop", None),
        ([-1], "stop", None),
        ([2**31], "stop", None),
        (b"abc", "length", None),
        ([42, 1], "stop", None),
        ([57, 42], "stop", 42),
        ([1, 2, 42], "length", None),
        ([1, 2], "length", None),
        ([1, 2, 3], "length", 3),
        ([1, 57], "stop", 42),
    ],
)
def test_reject_invalid_generated_ids_and_reasons(ids, finish, reason):
    engine = Steps()
    runner = Stepper(engine, model(), object())
    job = request(1, 1)
    engine.emit = lambda: [complete(engine, job, ids, finish, reason)]
    with pytest.raises(ValueError):
        runner.tick([job], [])


def test_optional_mode_must_be_continuous(offline_backend):
    _, config, *_ = offline_backend
    config["settings"].update(token_evidence="sha256-v1")
    with pytest.raises(ValueError, match="token evidence"):
        OfflineEngine(config, tokenize_only=True)
    config["settings"].update(scheduler="continuous-v1", token_evidence=None)
    with pytest.raises(ValueError, match="token evidence"):
        Stepper(Steps(), config, object())


@pytest.mark.parametrize("tokenize_only", [True, False])
@pytest.mark.parametrize("enabled", [True, False])
def test_worker_receipt_and_reply(offline_backend, tokenize_only, enabled):
    _, config, modules, runtime, _, core, calls = offline_backend
    config["settings"].update(scheduler="continuous-v1", cache=False)
    if enabled:
        config["settings"]["token_evidence"] = "sha256-v1"
    runtime.cache_config.enable_prefix_caching = False
    loop = Steps()
    loop.vllm_config = runtime
    loop.engine_core = core
    modules["vllm.v1.engine.llm_engine"] = SimpleNamespace(LLMEngine=loop)
    modules["vllm.sampling_params"] = SimpleNamespace(
        RequestOutputKind=SimpleNamespace(FINAL_ONLY="final")
    )
    modules["vllm"].LLM = lambda **kw: SimpleNamespace(llm_engine=loop)
    worker = OfflineEngine(config, tokenize_only=tokenize_only)
    if enabled:
        assert worker.receipt["token_evidence"] == "sha256-v1"
    else:
        assert "token_evidence" not in worker.receipt
    if not tokenize_only:
        messages = [{"role": "user", "content": "abc"}]
        job = {
            "messages": messages,
            "rendered": digest(list(b"abc")),
            "id": digest("turn"),
            "scope": digest("scope"),
        }
        result = worker.run({"op": "tick", "add": [job], "cancel": []})
        reply = result["done"][0]["reply"]
        assert ("tokens" in reply) is enabled
        if enabled:
            assert reply["tokens"]["sha256"] == digest([1])
    worker.close()
    assert calls == ([] if tokenize_only else ["shutdown"])
