from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from tests.examples._support_evaluator_transaction import (
    bridge_schedule,
    evaluator_sample,
    records_bytes,
    transaction_module,
)


@pytest.mark.parametrize("evaluator", ["inspect-ai", "openai-evals"])
def test_evaluator_profiles_bind_distinct_upstream_entrypoints(evaluator: str) -> None:
    module = transaction_module()
    config = module.execution_config(evaluator)
    assert config["evaluator"] == evaluator
    assert config["evaluator_entrypoint"] == module.EVALUATORS[evaluator]["entrypoint"]
    assert config["max_generation_tokens"] == 1
    assert config["trust_remote_code"] is False


@pytest.mark.parametrize("evaluator", ["inspect-ai", "openai-evals"])
def test_flagship_evaluator_profile_isolates_each_inference_record(
    evaluator: str,
) -> None:
    module = transaction_module()
    flagship = module.corpus_profile("flagship")

    config = module.execution_config(evaluator, flagship)

    assert config["batch_size"] == 1
    assert config["model_profile"] == "qwen35-9b-base-to-post-trained-bf16-singleton-v1"


def test_evaluator_transaction_dataset_digest_matches_the_staging_writer() -> None:
    module = transaction_module()
    staged_bytes = records_bytes()
    assert (
        module.corpus_profile("quick").dataset_sha256
        == hashlib.sha256(staged_bytes).hexdigest()
    )


def test_inspect_bridge_restores_the_authenticated_causal_boundary() -> None:
    module = transaction_module()

    assert (
        module.adapters._restore_inspect_causal_boundary("Paris", " Paris") == " Paris"
    )
    assert module.adapters._restore_inspect_causal_boundary("Paris", "Paris") == "Paris"
    assert (
        module.adapters._restore_inspect_causal_boundary(" Paris", " Paris") == " Paris"
    )


def test_evaluator_transaction_record_loader_accepts_only_pinned_corpora() -> None:
    module = transaction_module()
    assert len(module.adapters._records(records_bytes())) == 102
    with pytest.raises(module.BridgeError, match="not a pinned evaluator corpus"):
        module.adapters._records(module.canonical_json_bytes({"id": "only-one"}))
    with pytest.raises(module.BridgeError, match="not a pinned evaluator corpus"):
        module.adapters._records(records_bytes(duplicate=True))


def _stub_inspect_ai(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    inspect_ai = types.ModuleType("inspect_ai")
    inspect_ai.Task = lambda **kwargs: SimpleNamespace(**kwargs)  # type: ignore[attr-defined]
    dataset = types.ModuleType("inspect_ai.dataset")
    dataset.MemoryDataset = lambda values: values
    dataset.Sample = lambda **kwargs: SimpleNamespace(**kwargs)
    scorer = types.ModuleType("inspect_ai.scorer")
    scorer.match = lambda **kwargs: kwargs
    solver = types.ModuleType("inspect_ai.solver")
    solver.generate = lambda: "generate"
    monkeypatch.setitem(sys.modules, "inspect_ai", inspect_ai)
    monkeypatch.setitem(sys.modules, "inspect_ai.dataset", dataset)
    monkeypatch.setitem(sys.modules, "inspect_ai.scorer", scorer)
    monkeypatch.setitem(sys.modules, "inspect_ai.solver", solver)
    return inspect_ai


def test_inspect_runner_binds_each_sample_to_native_output_and_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = transaction_module()
    monkeypatch.setenv("INVARLOCK_EVALUATOR", "inspect-ai")
    records = [json.loads(line) for line in records_bytes().splitlines()]

    class FakeSample:
        def __init__(self, item: dict[str, str]) -> None:
            self.id = item["id"]
            self.input = item["prompt"]
            self.target = item["expected"]
            self.output = SimpleNamespace(completion=item["expected"])
            self.scores = {
                "match": SimpleNamespace(
                    value="C", answer=item["expected"], explanation="exact"
                )
            }

    inspect_ai = _stub_inspect_ai(monkeypatch)
    inspect_ai.eval = lambda *_args, **_kwargs: [
        SimpleNamespace(
            status="success",
            samples=[FakeSample(item) for item in records],
        )
    ]

    generated, scored = module.adapters._run_inspect_ai(Path("/model"), records_bytes())
    assert generated[0]["output"] == records[0]["expected"]
    assert generated[-1]["id"] == records[-1]["id"]
    assert scored[0][0] == 1.0
    assert scored[0][1]["value"] == "C"


class _Recorder:
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self.events: list[object] = []

    def get_events(self, _name: str) -> list[object]:
        return self.events


def _stub_openai_evals(monkeypatch: pytest.MonkeyPatch, match_class: type) -> None:
    evals = types.ModuleType("evals")
    elsuite = types.ModuleType("evals.elsuite")
    basic = types.ModuleType("evals.elsuite.basic")
    match = types.ModuleType("evals.elsuite.basic.match")
    match.Match = match_class
    record = types.ModuleType("evals.record")
    record.DummyRecorder = _Recorder
    record.RunSpec = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "evals", evals)
    monkeypatch.setitem(sys.modules, "evals.elsuite", elsuite)
    monkeypatch.setitem(sys.modules, "evals.elsuite.basic", basic)
    monkeypatch.setitem(sys.modules, "evals.elsuite.basic.match", match)
    monkeypatch.setitem(sys.modules, "evals.record", record)


@pytest.mark.parametrize("close_error", [False, True])
def test_openai_runner_binds_event_identity_and_restores_environment(
    monkeypatch: pytest.MonkeyPatch,
    close_error: bool,
) -> None:
    module = transaction_module()
    records = [json.loads(line) for line in records_bytes().splitlines()]
    samples = [{"input": item["prompt"], "ideal": item["expected"]} for item in records]
    targets = iter(item["expected"] for item in records)

    class FakeGenerator:
        def __init__(self, _path: Path) -> None:
            self.closed = False

        def generate(self, prompts: list[str]) -> list[str]:
            return [next(targets) for _ in prompts]

        def close(self) -> None:
            self.closed = True
            if close_error:
                raise RuntimeError("generator cleanup failed")

    class FakeMatch:
        def __init__(self, *, completion_fns: list[object], **_kwargs: object) -> None:
            self.completion_fns = completion_fns

        def get_samples(self) -> list[dict[str, str]]:
            return samples

        def eval_all_samples(
            self, recorder: object, samples: list[dict[str, str]], **_kwargs: object
        ) -> None:
            for index, item in enumerate(samples):
                result = self.completion_fns[0](prompt=item["input"])
                completion = result.get_completions()[0]
                recorder.events.append(
                    SimpleNamespace(
                        sample_id=f"sample.{index}",
                        data={
                            "sample_id": f"sample.{index}",
                            "expected": item["ideal"],
                            "sampled": completion,
                            "correct": True,
                            "picked": completion,
                        },
                    )
                )

    _stub_openai_evals(monkeypatch, FakeMatch)
    monkeypatch.setattr(module.adapters, "_HfGreedyGenerator", FakeGenerator)
    monkeypatch.setenv("EVALS_SEQUENTIAL", "before")
    monkeypatch.delenv("EVALS_THREADS", raising=False)
    monkeypatch.delenv("EVALS_SHOW_EVAL_PROGRESS", raising=False)

    if close_error:
        with pytest.raises(RuntimeError, match="generator cleanup failed"):
            module.adapters._run_openai_evals(Path("/model"), records_bytes())
    else:
        generated, scored = module.adapters._run_openai_evals(
            Path("/model"), records_bytes()
        )
        assert generated[0]["output"] == records[0]["expected"]
        assert scored[-1][0] == 1.0
    assert module.os.environ["EVALS_SEQUENTIAL"] == "before"
    assert "EVALS_THREADS" not in module.os.environ


def test_openai_completion_callback_rejects_invalid_adapter_results() -> None:
    module = transaction_module()

    class Generator:
        def __init__(self, result: list[str]) -> None:
            self.result = result

        def generate(self, _prompts: list[str]) -> list[str]:
            return self.result

    callback = module.adapters._OpenAIHfCompletionFn(Generator(["Answer"]))
    assert callback(prompt="Prompt").get_completions() == ["Answer"]
    with pytest.raises(module.BridgeError, match="non-text prompt"):
        callback(prompt=1)  # type: ignore[arg-type]
    with pytest.raises(module.BridgeError, match="invalid result"):
        module.adapters._OpenAIHfCompletionFn(Generator([]))(prompt="Prompt")


def test_openai_evals_event_shape_is_bound_to_the_upstream_record() -> None:
    module = transaction_module()
    record = {"id": "stable-1", "prompt": "Prompt", "expected": "Answer"}

    completion, score, detail = module.adapters._openai_event_to_sample(
        record,
        {
            "expected": "Answer",
            "sampled": "Answer",
            "correct": True,
            "picked": "Answer",
        },
    )
    assert (completion, score, detail) == (
        "Answer",
        1.0,
        {
            "picked": "Answer",
            "native_correct": True,
            "transaction_correct": True,
        },
    )

    completion, score, detail = module.adapters._openai_event_to_sample(
        record,
        {
            "expected": "Answer",
            "sampled": "Answer with extra text",
            "correct": True,
            "picked": "Answer",
        },
    )
    assert completion == "Answer with extra text"
    assert score == 0.0
    assert detail == {
        "picked": "Answer",
        "native_correct": True,
        "transaction_correct": False,
    }

    with pytest.raises(module.BridgeError, match="identity or target"):
        module.adapters._openai_event_to_sample(
            record,
            {"expected": ["Answer"], "sampled": "Answer", "correct": True},
        )

    with pytest.raises(module.BridgeError, match="inconsistent native match"):
        module.adapters._openai_event_to_sample(
            record,
            {"expected": "Answer", "sampled": "Answer", "correct": False},
        )


def test_adapter_emits_strict_runtime_import_records(tmp_path: Path) -> None:
    module = transaction_module()
    samples = tmp_path / "samples.jsonl"
    samples.write_bytes(module.canonical_json_bytes(evaluator_sample(module)))
    destination = tmp_path / "records.jsonl"

    bindings = module.adapt(samples, bridge_schedule(), destination)

    record = json.loads(destination.read_text(encoding="utf-8"))
    assert record == {
        "input_sha256": bridge_schedule().records[0].input_sha256,
        "output_sha256": hashlib.sha256(b"Answer").hexdigest(),
        "output_text": "Answer",
        "record_id": "stable-1",
        "status": "ok",
    }
    assert bindings == [
        {
            "input_sha256": hashlib.sha256(b"Prompt").hexdigest(),
            "output_sha256": hashlib.sha256(b"Answer").hexdigest(),
            "record_id": "stable-1",
            "reported_score": 1.0,
            "status": "ok",
            "target_sha256": hashlib.sha256(b"Answer").hexdigest(),
        }
    ]
    assert "Prompt" not in json.dumps(bindings)


def test_compact_evaluator_provenance_has_a_headroom_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = transaction_module()

    assert module._compact_provenance_bytes({"format": "test"}).endswith(b"\n")
    monkeypatch.setattr(module, "MAX_PROVENANCE_BYTES", 4)
    with pytest.raises(module.BridgeError, match="provenance exceeds"):
        module._compact_provenance_bytes({"format": "test"})


def test_adapter_rejects_evaluator_score_disagreement(tmp_path: Path) -> None:
    module = transaction_module()
    samples = tmp_path / "samples.jsonl"
    samples.write_bytes(
        module.canonical_json_bytes(evaluator_sample(module, score=0.0))
    )

    with pytest.raises(module.BridgeError, match="disagrees with replay"):
        module.adapt(samples, bridge_schedule(), tmp_path / "records.jsonl")


def test_hf_generator_and_compatibility_adapter_are_exercised_without_model_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = transaction_module()
    monkeypatch.setenv("INVARLOCK_EVALUATOR", "inspect-ai")

    class FakeTensor:
        shape = (1, 1)

        def to(self, _device: str) -> FakeTensor:
            return self

    class FakeTokenizer:
        pad_token_id = None
        eos_token_id = 2
        eos_token = "<eos>"

        def __call__(self, prompts: list[str], **_kwargs: object) -> dict[str, object]:
            assert prompts
            return {"input_ids": FakeTensor()}

        def decode(self, _tokens: object, **_kwargs: object) -> str:
            return "Answer\nignored"

    class FakeModel:
        def to(self, _device: str) -> FakeModel:
            return self

        def eval(self) -> FakeModel:
            return self

        def generate(self, **_kwargs: object) -> object:
            class Generated:
                def __getitem__(self, _key: object) -> list[list[int]]:
                    return [[1]]

            return Generated()

    class Inference:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: object) -> None:
            return None

    torch = types.ModuleType("torch")
    torch.float32 = object()
    torch.manual_seed = lambda _seed: None
    torch.set_num_threads = lambda _count: None
    torch.inference_mode = lambda: Inference()
    torch.cuda = SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = SimpleNamespace(
        from_pretrained=lambda *_a, **_k: FakeTokenizer()
    )
    transformers.AutoModelForCausalLM = SimpleNamespace(
        from_pretrained=lambda *_a, **_k: FakeModel()
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    generator = module.adapters._HfGreedyGenerator(tmp_path / "model")
    assert generator._tokenizer.pad_token == "<eos>"
    assert generator.generate(["Prompt"]) == ["Answer"]
    generator.close()

    class FakeGenerator:
        def __init__(self, _path: Path) -> None:
            pass

        def generate(self, prompts: list[str]) -> list[str]:
            return ["Answer" for _ in prompts]

        def close(self) -> None:
            pass

    monkeypatch.setattr(module.adapters, "_HfGreedyGenerator", FakeGenerator)
    generated = module.adapters._generate(tmp_path / "model", records_bytes())
    assert len(generated) == 102
    assert generated[0]["output"] == "Answer"


def test_evaluator_transaction_runner_rejects_malformed_native_results_and_restores_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = transaction_module()
    record = {"id": "stable-1", "prompt": "Prompt", "expected": "Answer"}
    for data, message in (
        ({"expected": "Answer", "sampled": 1, "correct": True}, "non-text"),
        (
            {"expected": "Answer", "sampled": "Answer", "correct": "yes"},
            "invalid match",
        ),
        (None, "identity or target"),
    ):
        with pytest.raises(module.BridgeError, match=message):
            module.adapters._openai_event_to_sample(record, data)

    class FakeGenerator:
        def __init__(self, _path: Path) -> None:
            pass

        def close(self) -> None:
            pass

    class FakeMatch:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def get_samples(self) -> list[object]:
            return []

        def eval_all_samples(
            self, _recorder: object, _samples: object, **_kwargs: object
        ) -> None:
            return None

    class FakeRecorder:
        def __init__(self, *_a: object, **_k: object) -> None:
            pass

        def get_events(self, _name: str) -> list[object]:
            return []

    for name, value in {
        "evals.elsuite.basic.match": SimpleNamespace(Match=FakeMatch),
        "evals.record": SimpleNamespace(
            DummyRecorder=FakeRecorder, RunSpec=lambda **k: k
        ),
    }.items():
        monkeypatch.setitem(sys.modules, name, value)
    monkeypatch.setattr(module.adapters, "_HfGreedyGenerator", FakeGenerator)
    monkeypatch.setenv("EVALS_SEQUENTIAL", "previous")
    with pytest.raises(module.BridgeError, match="one match event"):
        module.adapters._run_openai_evals(Path("/model"), records_bytes())
    assert module.os.environ["EVALS_SEQUENTIAL"] == "previous"


def test_evaluator_transaction_adaptation_and_canonical_sample_boundaries(
    tmp_path: Path,
) -> None:
    module = transaction_module()
    schedule = bridge_schedule()
    valid = evaluator_sample(module)
    for raw, message in (
        (b"not-json\n", "not JSON"),
        (b'{ "record_id": "stable-1"}\n', "not canonical"),
    ):
        with pytest.raises(module.BridgeError, match=message):
            module.load_canonical_samples(raw, role="baseline")
    with pytest.raises(module.BridgeError, match="every schedule record"):
        module.adapt(b"", schedule, tmp_path / "records.jsonl")
    for field, value, message in (
        ("record_id", 1, "invalid text"),
        ("reported_score", True, "invalid evaluator score"),
        ("reported_score", 0.0, "disagrees with replay"),
        ("input_sha256", "bad", "authenticated inputs"),
    ):
        sample = dict(valid)
        sample[field] = value
        with pytest.raises(module.BridgeError, match=message):
            module.adapt(
                module.canonical_json_bytes(sample),
                schedule,
                tmp_path / "records.jsonl",
            )
    incomplete = dict(valid)
    incomplete.pop("score_detail")
    with pytest.raises(module.BridgeError, match="complete per-record"):
        module.adapt(
            module.canonical_json_bytes(incomplete),
            schedule,
            tmp_path / "records.jsonl",
        )


def test_evaluator_transaction_native_runner_and_worker_failure_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = transaction_module()
    monkeypatch.setenv("INVARLOCK_EVALUATOR", "inspect-ai")
    records = [json.loads(line) for line in records_bytes().splitlines()]

    class Sample:
        def __init__(
            self, item: dict[str, str], *, completion: object = "Answer"
        ) -> None:
            self.id = item["id"]
            self.input = item["prompt"]
            self.target = item["expected"]
            self.output = SimpleNamespace(completion=completion)
            self.scores = {
                "match": SimpleNamespace(
                    value="C", answer="Answer", explanation="exact"
                )
            }

    inspect_ai = _stub_inspect_ai(monkeypatch)

    logs: list[object] = []
    inspect_ai.eval = lambda *_args, **_kwargs: logs  # type: ignore[attr-defined]

    def run_logs(samples: object, status: str = "success") -> None:
        logs[:] = [SimpleNamespace(status=status, samples=samples)]
        module.adapters._run_inspect_ai(Path("/model"), records_bytes())

    with pytest.raises(module.BridgeError, match="one successful sample log"):
        run_logs(None, status="failed")
    with pytest.raises(module.BridgeError, match="identity or target"):
        run_logs([Sample(records[0], completion="Answer")])
    with pytest.raises(module.BridgeError, match="non-text completion"):
        run_logs([Sample(item, completion=1) for item in records])
    no_scores = [Sample(item) for item in records]
    for sample in no_scores:
        sample.scores = {}
    with pytest.raises(module.BridgeError, match="match score"):
        run_logs(no_scores)

    class FakeGenerator:
        def __init__(self, _path: Path) -> None:
            pass

        def close(self) -> None:
            pass

    class FakeMatch:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def get_samples(self) -> list[dict[str, str]]:
            return [
                {"input": item["prompt"], "ideal": item["expected"]} for item in records
            ]

        def eval_all_samples(
            self, recorder: _Recorder, _samples: object, **_kwargs: object
        ) -> None:
            recorder.events.extend(
                SimpleNamespace(sample_id="sample.0", data={"sample_id": "sample.0"})
                for _ in records
            )

    _stub_openai_evals(monkeypatch, FakeMatch)
    monkeypatch.setattr(module.adapters, "_HfGreedyGenerator", FakeGenerator)
    with pytest.raises(module.BridgeError, match="ambiguous"):
        module.adapters._run_openai_evals(Path("/model"), records_bytes())

    assert module._run_local_cli([sys.executable, "-c", "print('ok')"]) == "ok\n"


def test_generation_failure_releases_the_model_owner(tmp_path, monkeypatch):
    module = transaction_module()
    error = RuntimeError("generation failed")
    closed = []

    class Generator:
        def generate(self, prompts):
            raise error

        def close(self):
            closed.append(self)

    generator = Generator()
    monkeypatch.setattr(module.adapters, "_HfGreedyGenerator", lambda path: generator)
    with pytest.raises(RuntimeError) as failure:
        module.adapters._generate(tmp_path, records_bytes())
    assert failure.value is error
    assert closed == [generator]
