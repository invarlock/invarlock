"""Token counting and admission share only a bounded, single-use encoding."""

from types import SimpleNamespace

import pytest

from invarlock.runtime_providers import vllm_offline
from invarlock.workflows.contracts import digest, encode
from tests.runtime_providers.test_vllm_offline import offline_backend as offline_backend
from tests.workflows.test_continuous import Steps


@pytest.fixture
def start(offline_backend):
    _, model, modules, runtime, _, core, _ = offline_backend
    model["settings"].update(scheduler="continuous-v1", cache=False)
    runtime.cache_config.enable_prefix_caching = False
    modules["vllm.sampling_params"] = SimpleNamespace(
        RequestOutputKind=SimpleNamespace(FINAL_ONLY="final")
    )
    modules["vllm.v1.engine.llm_engine"] = SimpleNamespace(LLMEngine=Steps)

    def worker(preflight=False, *, width=4):
        model["batch_size"] = runtime.scheduler_config.max_num_seqs = width
        calls = []
        engine = Steps()
        engine.engine_core = core
        engine.vllm_config = runtime
        modules["vllm"].LLM = lambda **kw: SimpleNamespace(llm_engine=engine)
        client = vllm_offline.OfflineEngine(model, tokenize_only=preflight)

        def tokenize(text, **kw):
            assert kw == {"add_special_tokens": False, "truncation": False}
            calls.append(text)
            return list(text.encode())

        client.tokenizer = SimpleNamespace(
            apply_chat_template=lambda rows, **kw: encode(rows).decode(),
            encode=tokenize,
        )
        return client, engine, calls

    return worker


def message(text):
    return [{"role": "user", "content": text}]


def count(worker, *histories):
    return worker.run({"op": "count", "messages": list(histories)})


def job(index, messages, counted):
    return {
        "scope": digest(["case", index]),
        "id": digest(["turn", index]),
        "messages": messages,
        "rendered": counted["rendered"],
    }


def tick(worker, *adds):
    return worker.run({"op": "tick", "add": list(adds), "cancel": []})


def test_grouped_counts_are_independent_one_shot_encodings(start):
    worker, engine, calls = start()
    a, b = message("same opening"), message("other")
    first, second, third = count(worker, a, a, b)
    assert first == second and first != third and len(calls) == 3
    jobs = [job(2, b, third), job(0, a, first), job(1, a, second)]
    out = tick(worker, *jobs)
    assert len(calls) == 3
    assert [k for k, _, _ in engine.adds] == [j["id"] for j in jobs]
    left, right = [args["prompt_token_ids"] for _, args, _ in engine.adds[1:]]
    assert left == right == list(encode(a)) and left is not right
    assert not any("cache_salt" in args for _, args, _ in engine.adds)
    while out["active"]:
        out = tick(worker)
    tick(worker, job(3, a, first))
    assert len(calls) == 4
    worker.close()


@pytest.mark.parametrize("width", [64, 128, 512])
def test_pending_encodings_cover_one_full_lookahead_then_evict(start, width):
    worker, engine, calls = start(width=width)
    histories = [message(str(i)) for i in range(2 * width)]
    counted = []
    for offset in range(0, len(histories), 64):
        counted.extend(count(worker, *histories[offset : offset + 64]))
    assert len(calls) == len(histories)
    tick(worker, job(0, histories[0], counted[0]))
    assert len(calls) == len(histories)
    assert engine.adds[0][1]["prompt_token_ids"] == list(encode(histories[0]))

    # Two arrivals fill the released slot and evict the oldest remaining one.
    count(worker, message("extra"), message("overflow"))
    tick(worker, job(1, histories[1], counted[1]))
    tick(worker, job(2, histories[2], counted[2]))
    assert len(calls) == len(histories) + 3
    worker.close()


def test_count_must_match_full_messages_template_and_digest(start):
    worker, engine, calls = start()
    history = [*message("start"), {"role": "assistant", "content": "next"}]
    (original,) = count(worker, history)
    assert original["input_tokens"] == len(encode(history))
    with pytest.raises(ValueError, match="rendered prompt changed"):
        tick(worker, job(0, history, {"rendered": digest([123])}))
    (original,) = count(worker, history)
    for changed in (
        [*message("other"), history[-1]],
        [history[0], {"role": "user", "content": "next"}],
        list(reversed(history)),
    ):
        with pytest.raises(ValueError, match="rendered prompt changed"):
            tick(worker, job(0, changed, original))
    worker.tokenizer.apply_chat_template = lambda rows, **kw: "template changed"
    with pytest.raises(ValueError, match="rendered prompt changed"):
        tick(worker, job(0, history, original))
    assert len(calls) == 6
    assert not engine.adds
    worker.close()


def test_same_template_output_different_roles_do_not_share_encodings(start):
    worker, _, calls = start()
    worker.tokenizer.apply_chat_template = lambda rows, **kw: rows[0]["content"]
    prompt = message("same")
    (original,) = count(worker, prompt)
    tick(worker, job(0, [{"role": "assistant", "content": "same"}], original))
    assert len(calls) == 2
    tick(worker, job(1, prompt, original))
    assert len(calls) == 2
    worker.close()


def test_pending_renders_expire_and_never_survive_worker_cleanup(start, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(vllm_offline, "time", SimpleNamespace(monotonic=lambda: now[0]))
    a = message("test")
    worker, _, calls = start()
    (first,) = count(worker, a)
    now[0] = 10000
    tick(worker, job(1, a, first))
    assert len(calls) == 2
    count(worker, a)
    worker.close()
    assert worker._pending_renders is None
    fresh, _, calls = start()
    tick(fresh, job(1, a, first))
    assert len(calls) == 1
    fresh.close()


def test_group_and_byte_caps_fall_back_to_fresh_encoding(start, monkeypatch):
    monkeypatch.setattr(vllm_offline, "_RENDER_LIMIT", 3)
    worker, _, calls = start()
    messages = [message(str(i)) for i in range(64)]
    sizes = count(worker, *messages)
    assert len(calls) == len(sizes) == 64
    tick(worker, job(0, messages[0], sizes[0]))
    tick(worker, job(1, messages[-1], sizes[-1]))
    assert len(calls) == 65
    monkeypatch.setattr(vllm_offline, "_RENDER_BYTES", 16)
    (extra,) = count(worker, message("oversized"))
    tick(worker, job(2, message("oversized"), extra))
    assert len(calls) == 67
    worker.close()


def test_combined_byte_bound_evicts_oldest_and_skips_overflow(start, monkeypatch):
    worker, _, calls = start()
    first, second = message("one"), message("two")
    (a,) = count(worker, first)
    size = worker._pending_renders.size
    with monkeypatch.context() as patch:
        patch.setattr(vllm_offline, "_RENDER_BYTES", 2 * size - 1)
        (b,) = count(worker, second)
    assert worker._pending_renders.size == size
    tick(worker, job(1, first, a))
    assert len(calls) == 3
    tick(worker, job(2, second, b))
    assert len(calls) == 3 and worker._pending_renders.size == 0
    (too_long,) = count(worker, message("x" * worker.model["context"]))
    assert too_long["input_tokens"] > worker.model["context"]
    assert worker._pending_renders.size == 0
    worker.close()


def test_count_only_workers_never_retain_inputs(start):
    worker, _, calls = start(preflight=True)
    a = message("preflight")
    assert count(worker, a) == count(worker, a)
    assert len(calls) == 2 and worker._pending_renders is None
    worker.close()


def test_pending_budget_omits_duplicate_prompt_text(start, monkeypatch):
    monkeypatch.setattr(vllm_offline, "_RENDER_BYTES", 5 * 1024)
    worker, _, calls = start()
    first, second = message("a" * 500), message("b" * 500)
    a, b = count(worker, first, second)
    assert worker._pending_renders.size <= 5 * 1024
    tick(worker, job(0, first, a), job(1, second, b))
    assert len(calls) == 2 and worker._pending_renders.size == 0
    worker.close()
