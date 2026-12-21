from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from examples.integrations.evaluator_transaction.model_profiles import (
    ModelProfile,
    Snapshot,
)
from tests._support_evidence_pack_signing import (
    generate_signing_keypair,
    write_signing_key,
)
from tests._support_scripts import load_script
from tests.examples._support_evaluator_transaction import (
    ROOT,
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


def test_evaluator_transaction_worker_and_cli_command_wrappers_are_bounded(
    tmp_path: Path,
) -> None:
    del tmp_path
    module = transaction_module()
    with pytest.raises(module.BridgeError, match="stdout limit exceeded"):
        module._run_local_cli([sys.executable, "-c", "print('x' * (5 * 1024 * 1024))"])
    module.WORKER_TIMEOUT_SECONDS = 1
    with pytest.raises(module.BridgeError, match="timed out"):
        module._run_local_cli([sys.executable, "-c", "import time; time.sleep(2)"])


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

    inspect_ai = types.ModuleType("inspect_ai")
    inspect_ai.Task = lambda **kwargs: SimpleNamespace(**kwargs)  # type: ignore[attr-defined]
    inspect_ai.eval = lambda *_args, **_kwargs: [
        SimpleNamespace(
            status="success",
            samples=[FakeSample(item) for item in records],
        )
    ]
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

    generated, scored = module.adapters._run_inspect_ai(Path("/model"), records_bytes())
    assert generated[0]["output"] == records[0]["expected"]
    assert generated[-1]["id"] == records[-1]["id"]
    assert scored[0][0] == 1.0
    assert scored[0][1]["value"] == "C"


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

    class FakeRecorder:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.events: list[object] = []

        def get_events(self, _name: str) -> list[object]:
            return self.events

    evals = types.ModuleType("evals")
    elsuite = types.ModuleType("evals.elsuite")
    basic = types.ModuleType("evals.elsuite.basic")
    match = types.ModuleType("evals.elsuite.basic.match")
    match.Match = FakeMatch
    record = types.ModuleType("evals.record")
    record.DummyRecorder = FakeRecorder
    record.RunSpec = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "evals", evals)
    monkeypatch.setitem(sys.modules, "evals.elsuite", elsuite)
    monkeypatch.setitem(sys.modules, "evals.elsuite.basic", basic)
    monkeypatch.setitem(sys.modules, "evals.elsuite.basic.match", match)
    monkeypatch.setitem(sys.modules, "evals.record", record)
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


def _prepare_quick_request(
    module: ModuleType, prepared: Path, image: str, models: ModelProfile
) -> bytes:
    quick = module.corpus_profile("quick")
    raw_dataset = records_bytes()
    assert module.digest(raw_dataset) == quick.dataset_sha256
    dataset_path = prepared / "evaluation/inputs/records.jsonl"
    dataset_path.parent.mkdir(parents=True)
    dataset_path.write_bytes(raw_dataset)
    policy = {
        "resolved_policy": {
            "metrics": {
                "exact_match": {
                    "delta_min_pp": -20.0,
                    "maximum_interval_width_pp": 20.0,
                    "minimum_record_count": 102,
                    "minimum_side_accuracy": quick.minimum_side_accuracy,
                }
            }
        }
    }
    policy_path = prepared / "evaluation/inputs/acceptance.json"
    policy_path.write_bytes(module.canonical_json_bytes(policy))
    (prepared / "evaluation/inputs/corpus-profile.json").write_bytes(
        module.canonical_json_bytes(module.corpus_provenance(quick))
    )
    artifacts = module.model_artifacts(models)
    comparisons = {}
    for role in ("baseline", "subject"):
        (prepared / f"evaluation/models/{role}").mkdir(parents=True)
        snapshot = models.snapshot(role)
        settings = {
            "batch_size": models.batch_size,
            "checkpoint_tree_sha256": snapshot.checkpoint_tree_sha256,
            "context_length": 64,
            "max_output_tokens": module.MAX_GENERATION_TOKENS,
            "offline": True,
            "seed": module.SEED,
            "timeout_seconds": module.PER_RECORD_TIMEOUT_SECONDS,
            "tokenizer_metadata_sha256": snapshot.tokenizer_contract_sha256,
        }
        comparisons[role] = {
            "artifact": artifacts[role],
            "runtime": {"provider": "hf_transformers", "settings": settings},
        }
    request = {
        "comparison": {
            **comparisons,
            "dataset": {
                "path": "inputs/records.jsonl",
                "sha256": quick.dataset_sha256,
                "format": "jsonl",
                "name": quick.dataset_name,
                "split": "validation",
                "input_field": "prompt",
                "expected_output_field": "expected",
                "id_field": "id",
            },
            "policy": "inputs/acceptance.json",
            "task": "text_causal",
            "metric": "exact_match",
        }
    }
    prepared_request = prepared / "evaluation/request.yaml"
    prepared_request.write_text(yaml.safe_dump(request), encoding="utf-8")
    (prepared / "runtime-image-id.txt").write_text(image + "\n", encoding="ascii")
    return raw_dataset


def _stub_inspect_worker(
    module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    models: ModelProfile,
    image: str,
    dataset: bytes,
) -> None:
    """Write both worker outputs from the same records staged for the request."""
    lock_digest = module.evaluator_lock_digest("inspect-ai")
    records = [json.loads(line) for line in dataset.splitlines()]

    def write_run(*, role: str, output: Path, **_kwargs: object) -> None:
        output.mkdir(parents=True)
        samples = [
            evaluator_sample(
                module,
                record_id=record["id"],
                prompt=record["prompt"],
                target=record["expected"],
            )
            for record in records
        ]
        sample_bytes = b"".join(module.canonical_json_bytes(item) for item in samples)
        (output / "samples.jsonl").write_bytes(sample_bytes)
        task = module.task_config("/records.jsonl", "inspect-ai")
        execution = module.execution_config("inspect-ai")
        manifest = {
            "format": "invarlock/evaluator-run-v1",
            "role": role,
            "evaluator": "inspect-ai",
            "evaluator_version": module.EVALUATORS["inspect-ai"]["version"],
            "task_config": task,
            "task_config_sha256": module.digest(module.canonical_json_bytes(task)),
            "execution_config": execution,
            "execution_config_sha256": module.digest(
                module.canonical_json_bytes(execution)
            ),
            "samples": "samples.jsonl",
            "samples_sha256": module.digest(sample_bytes),
            "model_tree_sha256": models.snapshot(role).checkpoint_tree_sha256,
            "dataset_sha256": module.corpus_profile("quick").dataset_sha256,
            "evaluator_lock_sha256": lock_digest,
            "runtime_image_digest": image,
            "record_count": 102,
            "stable_id_field": "record_id",
        }
        (output / "run-manifest.json").write_bytes(
            module.canonical_json_bytes(manifest)
        )

    monkeypatch.setattr(module, "_run_verified_worker", write_run)


def _stub_runtime_imports(
    module: ModuleType, monkeypatch: pytest.MonkeyPatch, models: ModelProfile
) -> None:
    def snapshot(path: Path) -> Snapshot:
        return models.snapshot("subject" if "subject" in str(path) else "baseline")

    monkeypatch.setattr(module, "_inspect_runtime_image", lambda *_a, **_k: None)
    monkeypatch.setattr(
        module,
        "checkpoint_tree_sha256",
        lambda path: snapshot(path).checkpoint_tree_sha256,
    )
    monkeypatch.setattr(
        module,
        "_run_local_cli",
        lambda _command, **_kwargs: "ok",
    )
    monkeypatch.setattr(
        module, "validate_completed_outputs", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        module,
        "load_external_scoring_records_jsonl",
        lambda *_args, **_kwargs: [],
    )
    monkeypatch.setattr(
        module,
        "write_runtime_import_side",
        lambda *args, **kwargs: SimpleNamespace(
            provider_evidence=SimpleNamespace(artifact_identity_bytes=b"identity")
        ),
    )
    monkeypatch.setattr(
        module, "write_runtime_import_paired_records", lambda *_a, **_k: None
    )

    transformers = types.ModuleType("transformers")
    monkeypatch.setattr(
        transformers,
        "AutoTokenizer",
        SimpleNamespace(
            from_pretrained=lambda path, **_kwargs: SimpleNamespace(
                digest=snapshot(path).tokenizer_contract_sha256
            )
        ),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(
        "invarlock.runtime_providers.hf_transformers.hf_tokenizer_contract_sha256",
        lambda tokenizer: tokenizer.digest,
    )

    class FakeProvider:
        def authenticate_artifact(self, _spec: object, checkpoint: Path) -> object:
            return SimpleNamespace(artifact_identity_bytes=str(checkpoint).encode())

        def capabilities(self) -> dict[str, object]:
            return {}

    monkeypatch.setattr(module, "HFTransformersProvider", FakeProvider)


def test_evaluator_transaction_complete_replays_and_authenticates_a_fully_stubbed_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = transaction_module()
    prepared = tmp_path / "prepared"
    image = "sha256:" + "1" * 64
    models = module.model_profile("quick")
    dataset = _prepare_quick_request(module, prepared, image, models)
    _stub_inspect_worker(module, monkeypatch, models, image, dataset)
    _stub_runtime_imports(module, monkeypatch, models)
    evidence_key = tmp_path / "evidence.pem"
    verifier_key = tmp_path / "verifier.pem"
    builder_key = tmp_path / "builder.pem"
    for path in (evidence_key, verifier_key, builder_key):
        write_signing_key(path)
    builder_private = serialization.load_pem_private_key(
        builder_key.read_bytes(), password=None
    )
    assert isinstance(builder_private, ed25519.Ed25519PrivateKey)
    builder_public = tmp_path / "builder-public.pem"
    builder_public.write_bytes(
        builder_private.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    attestation = tmp_path / "attestation.json"
    attestation.write_text("{}\n", encoding="utf-8")

    evidence, receipt, report = module.complete(
        tmp_path / "transaction",
        prepared,
        image,
        "inspect-ai",
        container_engine="docker",
        evidence_signing_key=evidence_key,
        verifier_signing_key=verifier_key,
        trust_root=tmp_path / "trust-root",
        source_commit="a" * 40,
        base_image_id="sha256:" + "2" * 64,
        build_attestation=attestation,
        builder_public_key=builder_public,
    )
    assert evidence == tmp_path / "transaction/evidence"
    assert receipt == tmp_path / "transaction/verifier/verification.receipt.json"
    assert report == tmp_path / "transaction/comparison-report.html"
    imported_request = yaml.safe_load((evidence.parent / "request.yaml").read_bytes())
    assert imported_request["observations"] == [
        {
            "id": "inspect-ai-provenance",
            "kind": "evaluator_provenance",
            "scope": "comparison",
            "path": "inputs/evaluator-provenance.json",
        }
    ]
    for role in ("baseline", "subject"):
        side = imported_request["comparison"][role]
        snapshot = models.snapshot(role)
        assert side["artifact"] == {
            "model_id": snapshot.repository,
            "locator": snapshot.locator,
        }
        assert (
            side["runtime"]["settings"]["checkpoint_tree_sha256"]
            == snapshot.checkpoint_tree_sha256
        )
        assert imported_request["execution"][role]["receipt"] == (
            f"imports/{role}/runtime-provider.receipt.json"
        )
    provenance = json.loads(
        (tmp_path / "transaction/inputs/evaluator-provenance.json").read_text(
            encoding="utf-8"
        )
    )
    assert all(
        "samples" not in run and len(run["sample_bindings"]) == 102
        for run in provenance["runs"].values()
    )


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


@pytest.fixture(params=["inspect-ai", "openai-evals", "lm-evaluation-harness"])
def worker_bridge(request: pytest.FixtureRequest) -> tuple[ModuleType, dict[str, str]]:
    if request.param == "lm-evaluation-harness":
        script = ROOT / "examples/integrations/lm-evaluation-harness/example.py"
        return load_script("lm_eval_example", script), {}
    return transaction_module(), {
        "selected": request.param,
        "lock_digest": "sha256:" + "b" * 64,
    }


@pytest.mark.parametrize("role", ["baseline", "subject"])
def test_workers_mount_role_private_inputs_and_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    worker_bridge: tuple[ModuleType, dict[str, str]],
    role: str,
) -> None:
    module, options = worker_bridge
    model = tmp_path / f"evaluation/models/{role}"
    model.mkdir(parents=True)
    dataset = tmp_path / "evaluation/inputs/records.jsonl"
    dataset.parent.mkdir()
    dataset.write_text("{}\n", encoding="utf-8")
    output = tmp_path / f"upstream/{role}/result"
    worker = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(module, "run_evaluator_worker", worker)

    module._run_verified_worker(
        engine="docker",
        image="sha256:" + "a" * 64,
        role=role,
        prepared=tmp_path,
        output=output,
        **options,
    )

    worker.assert_called_once()
    call = worker.call_args.kwargs
    assert call["timeout_seconds"] == module.WORKER_TIMEOUT_SECONDS
    assert call["model_source"] == model
    assert call["dataset_source"] == dataset
    assert call["output"] == output
    assert call["worker_arguments"] == (
        "--role",
        role,
        "--model",
        "/model",
        "--dataset",
        "/records.jsonl",
        "--output",
        "/outputs/result",
    )


@pytest.mark.parametrize("name", ["missing", "symlink", "bad,path", "bad\tpath"])
def test_worker_rejects_unsafe_mount_before_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    worker_bridge: tuple[ModuleType, dict[str, str]],
    name: str,
) -> None:
    from examples.integrations.evaluator_transaction import worker

    module, options = worker_bridge
    prepared = tmp_path / name
    dataset = prepared / "evaluation/inputs/records.jsonl"
    dataset.parent.mkdir(parents=True)
    dataset.write_text("{}\n", encoding="utf-8")
    model = prepared / "evaluation/models/baseline"
    model.parent.mkdir()
    message = "missing or unsafe"
    if name == "symlink":
        model.symlink_to(dataset.parent, target_is_directory=True)
    elif name != "missing":
        model.mkdir()
        message = "evaluator model path.*OCI mount"
    output = tmp_path / "upstream/baseline/result"
    monkeypatch.setattr(
        worker, "run_side_worker", lambda *_a, **_kw: pytest.fail("worker started")
    )
    with pytest.raises(module.BridgeError, match=message):
        module._run_verified_worker(
            engine="docker",
            image="sha256:" + "a" * 64,
            role="baseline",
            prepared=prepared,
            output=output,
            **options,
        )
    assert not output.exists()


def test_completion_requires_distinct_evidence_and_verifier_signers() -> None:
    module = transaction_module()
    key = module.ed25519.Ed25519PrivateKey.generate()

    with pytest.raises(module.BridgeError, match="must be distinct"):
        module._require_distinct_signers(key, key)


@pytest.fixture
def inspect_worker(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = transaction_module()
    monkeypatch.setenv("INVARLOCK_EVALUATOR", "inspect-ai")
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_ID", "sha256:" + ("b" * 64))
    monkeypatch.setenv("INVARLOCK_EVALUATOR_LOCK_SHA256", "sha256:" + ("c" * 64))
    monkeypatch.setattr(
        module,
        "evaluator_lock_digest",
        lambda _selected, *, container=False, profile=None: "sha256:" + ("c" * 64),
    )
    monkeypatch.setattr(module.importlib.metadata, "version", lambda _name: "0.3.263")
    return module


def _run_inspect_worker(
    module: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Run the worker with fixed model outputs for the full 102-record corpus."""
    monkeypatch.setattr(
        module, "checkpoint_tree_sha256", lambda _path: "sha256:" + ("a" * 64)
    )
    records = [
        {"expected": "Answer", "id": f"id-{i}", "prompt": "Prompt"} for i in range(102)
    ]
    dataset = tmp_path / "records.jsonl"
    dataset.write_text(
        "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8"
    )
    generated = [{**row, "output": "Answer"} for row in records]
    monkeypatch.setattr(
        module.adapters,
        "_run_upstream_evaluator",
        lambda _model, _dataset, _evaluator: (generated, [(1.0, {})] * len(records)),
    )
    model = tmp_path / "model"
    model.mkdir()
    output = tmp_path / "output"
    module.worker("baseline", model, dataset, output)
    return output


def test_worker_load_run_returns_the_verified_sample_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inspect_worker: ModuleType
) -> None:
    module = inspect_worker
    output = _run_inspect_worker(module, tmp_path, monkeypatch)
    manifest, snapshot = module.load_run(
        output / "run-manifest.json", "baseline", "inspect-ai"
    )
    original = (output / "samples.jsonl").read_bytes()
    assert snapshot == original
    (output / "samples.jsonl").write_bytes(b"tampered\n")
    assert snapshot == original
    assert module.digest(snapshot) == manifest["samples_sha256"]


def test_worker_binds_model_dataset_and_upstream_output_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inspect_worker: ModuleType
) -> None:
    module = inspect_worker
    output = _run_inspect_worker(module, tmp_path, monkeypatch)
    manifest = json.loads((output / "run-manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "invarlock/evaluator-run-v1"
    assert manifest["evaluator"] == "inspect-ai"
    assert manifest["record_count"] == 102
    assert manifest["samples_sha256"] == module.digest(
        (output / "samples.jsonl").read_bytes()
    )


def test_worker_rejects_a_dataset_outside_its_declared_corpus_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = transaction_module()
    monkeypatch.setenv("INVARLOCK_EVALUATOR", "inspect-ai")
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_ID", "sha256:" + "a" * 64)
    monkeypatch.setenv("INVARLOCK_EVALUATOR_LOCK_SHA256", "sha256:" + "b" * 64)
    monkeypatch.setenv("INVARLOCK_CORPUS_PROFILE", "quick")
    monkeypatch.setattr(module.importlib.metadata, "version", lambda _name: "0.3.263")
    monkeypatch.setattr(
        module, "evaluator_lock_digest", lambda *_args, **_kwargs: "sha256:" + "b" * 64
    )
    monkeypatch.setattr(
        module, "checkpoint_tree_sha256", lambda _path: "sha256:" + "c" * 64
    )
    model = tmp_path / "model"
    model.mkdir()
    dataset = tmp_path / "records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")

    with pytest.raises(module.BridgeError, match="pinned evaluator corpus"):
        module.worker("baseline", model, dataset, tmp_path / "output")


def test_worker_rejects_symlinked_dataset(
    tmp_path: Path, inspect_worker: ModuleType
) -> None:
    module = inspect_worker
    model = tmp_path / "model"
    model.mkdir()
    real_dataset = tmp_path / "real-records.jsonl"
    real_dataset.write_text("{}\n", encoding="utf-8")
    dataset = tmp_path / "records.jsonl"
    dataset.symlink_to(real_dataset)

    with pytest.raises(module.BridgeError, match="inputs must exist"):
        module.worker("baseline", model, dataset, tmp_path / "output")


def test_evaluator_transaction_boundary_helpers_reject_untrusted_files_and_identity_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = transaction_module()
    original_nofollow = module.os.O_NOFOLLOW
    regular = tmp_path / "regular"
    regular.write_bytes(b"payload")
    assert module._read_regular_file(regular, label="regular") == b"payload"

    with pytest.raises(module.BridgeError, match="regular file"):
        module._read_regular_file(tmp_path, label="directory")
    oversized = tmp_path / "oversized"
    oversized.write_bytes(b"12345")
    with pytest.raises(module.BridgeError, match="size limit"):
        module._read_regular_file(oversized, label="oversized", max_bytes=4)
    link = tmp_path / "link"
    link.symlink_to(regular)
    with pytest.raises(module.BridgeError, match="opened without following"):
        module._read_regular_file(link, label="link")
    monkeypatch.setattr(module.os, "O_NOFOLLOW", None)
    with pytest.raises(module.BridgeError, match="unavailable"):
        module._read_regular_file(regular, label="regular")
    monkeypatch.setattr(module.os, "O_NOFOLLOW", original_nofollow)

    monkeypatch.delenv("INVARLOCK_RUNTIME_IMAGE_ID", raising=False)
    with pytest.raises(module.BridgeError, match="runtime image digest"):
        module._runtime_image_from_environment()
    monkeypatch.setenv("INVARLOCK_EVALUATOR", "not-maintained")
    with pytest.raises(module.BridgeError, match="maintained"):
        module.evaluator_id()
    with pytest.raises(module.BridgeError, match="unsupported evaluator"):
        module.task_config("records.jsonl", "not-maintained")

    invalid_private = tmp_path / "invalid-private.pem"
    invalid_private.write_bytes(b"bad")
    with pytest.raises(module.BridgeError, match="private key"):
        module._external_ed25519_key(invalid_private, label="private")
    invalid_public = tmp_path / "invalid-public.pem"
    invalid_public.write_bytes(b"bad")
    with pytest.raises(module.BridgeError, match="public key"):
        module._external_ed25519_public_key(invalid_public, label="public")
    private_path = tmp_path / "private.pem"
    public_path = tmp_path / "public.pem"
    generate_signing_keypair(private_path, public_key_path=public_path)
    assert isinstance(
        module._external_ed25519_key(private_path, label="private"),
        ed25519.Ed25519PrivateKey,
    )
    assert isinstance(
        module._external_ed25519_public_key(public_path, label="public"),
        ed25519.Ed25519PublicKey,
    )


def test_evaluator_transaction_cli_preserves_symlink_for_nofollow_rejection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = transaction_module()
    real_key = tmp_path / "real-evidence.pem"
    write_signing_key(real_key)
    key_link = tmp_path / "evidence.pem"
    key_link.symlink_to(real_key)
    prepared = tmp_path / "prepared"
    prepared.mkdir()

    result = module.main(
        [
            "complete",
            "--workspace",
            str(tmp_path / "transaction"),
            "--prepared",
            str(prepared),
            "--runtime-image",
            "sha256:" + "a" * 64,
            "--evaluator",
            "inspect-ai",
            "--evidence-signing-key",
            str(key_link),
            "--verifier-signing-key",
            str(tmp_path / "verifier.pem"),
            "--trust-root",
            str(tmp_path / "trust"),
            "--builder-public-key",
            str(tmp_path / "builder.pem"),
            "--source-commit",
            "b" * 40,
            "--base-image-id",
            "sha256:" + "c" * 64,
            "--build-attestation",
            str(tmp_path / "build-attestation.json"),
        ]
    )

    assert result == 2
    assert (
        "evidence signing key is not an Ed25519 private key" in capsys.readouterr().err
    )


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


def test_evaluator_transaction_local_cli_and_worker_validation_errors_are_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = transaction_module()
    with pytest.raises(module.BridgeError, match="could not start"):
        module._run_local_cli([str(tmp_path / "does-not-exist")])
    with pytest.raises(module.BridgeError, match="failed"):
        module._run_local_cli(
            [sys.executable, "-c", "import sys; print('failed'); sys.exit(3)"]
        )

    monkeypatch.setenv("INVARLOCK_EVALUATOR", "inspect-ai")
    monkeypatch.setattr(module.importlib.metadata, "version", lambda _name: "wrong")
    with pytest.raises(module.BridgeError, match="must contain"):
        module.worker("baseline", tmp_path, tmp_path / "records", tmp_path / "output")
    monkeypatch.setattr(module.importlib.metadata, "version", lambda _name: "0.3.263")
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_ID", "latest")
    with pytest.raises(module.BridgeError, match="runtime image digest"):
        module.worker("baseline", tmp_path, tmp_path / "records", tmp_path / "output")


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


def test_evaluator_transaction_completion_output_and_path_guards(
    tmp_path: Path,
) -> None:
    module = transaction_module()
    root = tmp_path / "transaction"
    root.mkdir()
    attestation = tmp_path / "attestation.json"
    trust_root = tmp_path / "trust-root"
    key = tmp_path / "key.pem"
    module._validate_completion_paths(
        root,
        build_attestation=attestation,
        trust_root=trust_root,
        key_paths=((key, "signing key"),),
    )
    with pytest.raises(module.BridgeError, match="attestation.*outside"):
        module._validate_completion_paths(
            root,
            build_attestation=root / "attestation.json",
            trust_root=trust_root,
            key_paths=((key, "signing key"),),
        )
    trust_root.mkdir()
    with pytest.raises(module.BridgeError, match="trust root must be new"):
        module._validate_completion_paths(
            root,
            build_attestation=attestation,
            trust_root=trust_root,
            key_paths=((key, "signing key"),),
        )

    evidence = root / "evidence"
    evaluation = evidence / "reports/evaluation.report.json"
    evaluation.parent.mkdir(parents=True)
    receipt = root / "receipt.json"
    report = root / "report.html"

    def write_result(
        policy_verdict: str, *, ok: bool, verification_status: int
    ) -> None:
        evaluation.write_text(
            json.dumps({"verdict": policy_verdict, "metric": "exact_match"}),
            encoding="utf-8",
        )
        verdict = {
            "ok": ok,
            "integrity_ok": True,
            "policy_verdict": policy_verdict,
            "verification_status": verification_status,
        }
        receipt.write_text(
            json.dumps({"statement": {"verdict": verdict}}), encoding="utf-8"
        )

    write_result("pass", ok=True, verification_status=0)
    report.write_text("<html>", encoding="utf-8")
    module.validate_completed_outputs(evidence, receipt, report)

    write_result("fail", ok=False, verification_status=7)
    with pytest.raises(module.BridgeError, match="passing result"):
        module.validate_completed_outputs(evidence, receipt, report)
    module.validate_completed_outputs(
        evidence, receipt, report, require_policy_pass=False
    )
    rejected = json.loads(receipt.read_text(encoding="utf-8"))
    rejected["statement"]["verdict"]["verification_status"] = 0
    receipt.write_text(json.dumps(rejected), encoding="utf-8")
    with pytest.raises(module.BridgeError, match="coherent result"):
        module.validate_completed_outputs(
            evidence, receipt, report, require_policy_pass=False
        )
    rejected["statement"]["verdict"]["verification_status"] = 7
    receipt.write_text(json.dumps(rejected), encoding="utf-8")

    report.unlink()
    with pytest.raises(module.BridgeError, match="coherent result"):
        module.validate_completed_outputs(
            evidence, receipt, report, require_policy_pass=False
        )


def test_evaluator_transaction_main_dispatches_and_reports_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = transaction_module()
    args = [
        "worker",
        "--role",
        "baseline",
        "--model",
        str(tmp_path),
        "--dataset",
        str(tmp_path / "records.jsonl"),
        "--output",
        str(tmp_path / "output"),
    ]
    monkeypatch.setattr(module, "worker", lambda *_args: None)
    assert module.main(args) == 0
    monkeypatch.setattr(
        module, "worker", Mock(side_effect=module.BridgeError("bad worker"))
    )
    assert module.main(args) == 2
    assert "FAIL bad worker" in capsys.readouterr().err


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

    inspect_ai = types.ModuleType("inspect_ai")
    inspect_ai.Task = lambda **kwargs: SimpleNamespace(**kwargs)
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

    class FakeRecorder:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.events: list[object] = []

        def get_events(self, _name: str) -> list[object]:
            return self.events

    class FakeMatch:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def get_samples(self) -> list[dict[str, str]]:
            return [
                {"input": item["prompt"], "ideal": item["expected"]} for item in records
            ]

        def eval_all_samples(
            self, recorder: FakeRecorder, _samples: object, **_kwargs: object
        ) -> None:
            recorder.events.extend(
                SimpleNamespace(sample_id="sample.0", data={"sample_id": "sample.0"})
                for _ in records
            )

    evals = types.ModuleType("evals")
    elsuite = types.ModuleType("evals.elsuite")
    basic = types.ModuleType("evals.elsuite.basic")
    match = types.ModuleType("evals.elsuite.basic.match")
    match.Match = FakeMatch
    record = types.ModuleType("evals.record")
    record.DummyRecorder = FakeRecorder
    record.RunSpec = lambda **kwargs: kwargs
    for name, value in {
        "evals": evals,
        "evals.elsuite": elsuite,
        "evals.elsuite.basic": basic,
        "evals.elsuite.basic.match": match,
        "evals.record": record,
    }.items():
        monkeypatch.setitem(sys.modules, name, value)
    monkeypatch.setattr(module.adapters, "_HfGreedyGenerator", FakeGenerator)
    with pytest.raises(module.BridgeError, match="ambiguous"):
        module.adapters._run_openai_evals(Path("/model"), records_bytes())

    assert module._run_local_cli([sys.executable, "-c", "print('ok')"]) == "ok\n"


def test_completion_cli_accepts_only_an_explicit_policy_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = transaction_module()

    def result(status: int) -> None:
        monkeypatch.setattr(
            module,
            "run_bounded_command",
            lambda *_args, **_kwargs: subprocess.CompletedProcess(
                ["verify"], status, "decision", "diagnostic"
            ),
        )

    result(7)
    with pytest.raises(module.BridgeError, match="diagnostic"):
        module._run_local_cli(["verify"])
    assert module._run_local_cli(["verify"], allow_policy_failure=True) == "decision"

    result(6)
    with pytest.raises(module.BridgeError, match="diagnostic"):
        module._run_local_cli(["verify"], allow_policy_failure=True)


def test_evaluator_transaction_worker_and_main_complete_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = transaction_module()
    monkeypatch.setenv("INVARLOCK_EVALUATOR", "inspect-ai")
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_ID", "sha256:" + "a" * 64)
    monkeypatch.setattr(
        module, "evaluator_lock_digest", lambda *_args, **_kwargs: "sha256:" + "b" * 64
    )
    monkeypatch.setattr(module.importlib.metadata, "version", lambda _name: "0.3.263")
    monkeypatch.setenv("INVARLOCK_EVALUATOR_LOCK_SHA256", "wrong")
    with pytest.raises(module.BridgeError, match="lock"):
        module.worker("baseline", tmp_path, tmp_path / "records", tmp_path / "output")

    with pytest.raises(module.BridgeError, match="engine"):
        module._run_verified_worker(
            engine="runc",
            image="sha256:" + "a" * 64,
            selected="inspect-ai",
            role="baseline",
            prepared=tmp_path,
            output=tmp_path / "output",
            lock_digest="sha256:" + "b" * 64,
        )
    with pytest.raises(module.BridgeError, match="role"):
        module._run_verified_worker(
            engine="docker",
            image="sha256:" + "a" * 64,
            selected="inspect-ai",
            role="other",
            prepared=tmp_path,
            output=tmp_path / "output",
            lock_digest="sha256:" + "b" * 64,
        )
    with pytest.raises(module.BridgeError, match="missing or unsafe"):
        module._run_verified_worker(
            engine="docker",
            image="sha256:" + "a" * 64,
            selected="inspect-ai",
            role="baseline",
            prepared=tmp_path,
            output=tmp_path / "output",
            lock_digest="sha256:" + "b" * 64,
        )

    completion_options: list[bool] = []

    def fake_complete(*_args: object, **kwargs: object) -> tuple[Path, Path, Path]:
        completion_options.append(bool(kwargs.get("allow_policy_fail")))
        return (
            tmp_path / "evidence",
            tmp_path / "receipt",
            tmp_path / "report",
        )

    monkeypatch.setattr(module, "complete", fake_complete)
    arguments = [
        "complete",
        "--workspace",
        str(tmp_path / "transaction"),
        "--prepared",
        str(tmp_path / "prepared"),
        "--runtime-image",
        "sha256:" + "a" * 64,
        "--evaluator",
        "inspect-ai",
        "--evidence-signing-key",
        str(tmp_path / "evidence.pem"),
        "--verifier-signing-key",
        str(tmp_path / "verifier.pem"),
        "--trust-root",
        str(tmp_path / "trust-root"),
        "--builder-public-key",
        str(tmp_path / "builder-public.pem"),
        "--source-commit",
        "c" * 40,
        "--base-image-id",
        "sha256:" + "b" * 64,
        "--build-attestation",
        str(tmp_path / "attestation.json"),
        "--allow-policy-fail",
    ]
    assert module.main(arguments) == 0
    assert completion_options == [True]
    assert "Evidence:" in capsys.readouterr().out


def test_evaluator_transaction_remaining_artifact_and_worker_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = transaction_module()
    private_path = tmp_path / "private.pem"
    public_path = tmp_path / "public.pem"
    generate_signing_keypair(private_path, public_key_path=public_path)
    with pytest.raises(module.BridgeError, match="private key"):
        module._external_ed25519_key(public_path, label="private")
    with pytest.raises(module.BridgeError, match="public key"):
        module._external_ed25519_public_key(private_path, label="public")

    real_fstat = module.os.fstat
    changed = tmp_path / "changed"
    changed.write_bytes(b"x")
    descriptor = module.os.open(changed, module.os.O_RDONLY)
    facts = module.os.fstat(descriptor)
    module.os.close(descriptor)
    calls = iter(
        [
            facts,
            SimpleNamespace(
                st_mode=facts.st_mode,
                st_ino=facts.st_ino,
                st_dev=facts.st_dev,
                st_size=facts.st_size,
                st_mtime_ns=facts.st_mtime_ns,
                st_ctime_ns=facts.st_ctime_ns + 1,
            ),
        ]
    )
    monkeypatch.setattr(module.os, "fstat", lambda _fd: next(calls))
    with pytest.raises(module.BridgeError, match="changed while"):
        module._read_regular_file(changed, label="changed")
    monkeypatch.setattr(module.os, "fstat", real_fstat)

    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(module.BridgeError, match="lacks the Hugging Face"):
        module.adapters._HfGreedyGenerator(tmp_path / "model")

    class ShortGenerator:
        def __init__(self, _path: Path) -> None:
            pass

        def generate(self, _prompts: list[str]) -> list[str]:
            return []

        def close(self) -> None:
            pass

    monkeypatch.setattr(module.adapters, "_HfGreedyGenerator", ShortGenerator)
    with pytest.raises(module.BridgeError, match="incomplete result"):
        module.adapters._generate(tmp_path / "model", records_bytes())

    with pytest.raises(module.BridgeError, match="inspected image"):
        module.complete(
            tmp_path / "transaction", tmp_path / "prepared", "latest", "inspect-ai"
        )
    with pytest.raises(module.BridgeError, match="caller-owned"):
        module.complete(
            tmp_path / "transaction-2",
            tmp_path / "prepared",
            "sha256:" + "a" * 64,
            "inspect-ai",
        )
    real_prepared = tmp_path / "real-prepared"
    real_prepared.mkdir()
    linked_prepared = tmp_path / "linked-prepared"
    linked_prepared.symlink_to(real_prepared, target_is_directory=True)
    with pytest.raises(module.BridgeError, match="prepared workspace"):
        module.complete(
            tmp_path / "transaction-3",
            linked_prepared,
            "sha256:" + "a" * 64,
            "inspect-ai",
            evidence_signing_key=tmp_path / "evidence.pem",
            verifier_signing_key=tmp_path / "verifier.pem",
            trust_root=tmp_path / "trust-root",
            source_commit="c" * 40,
            base_image_id="sha256:" + "b" * 64,
            build_attestation=tmp_path / "attestation.json",
            builder_public_key=tmp_path / "builder-public.pem",
        )

    prepared = tmp_path / "prepared-workers"
    (prepared / "evaluation/models/baseline").mkdir(parents=True)
    (prepared / "evaluation/inputs").mkdir(parents=True)
    dataset = prepared / "evaluation/inputs/records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    with pytest.raises(module.BridgeError, match="must be new"):
        output = tmp_path / "existing-output"
        output.mkdir()
        module._run_verified_worker(
            engine="docker",
            image="sha256:" + "a" * 64,
            selected="inspect-ai",
            role="baseline",
            prepared=prepared,
            output=output,
            lock_digest="sha256:" + "b" * 64,
        )

    class InvalidOutput:
        name = ".."
        parent = SimpleNamespace(mkdir=lambda **_kwargs: None)

        def exists(self) -> bool:
            return False

        def is_symlink(self) -> bool:
            return False

    with pytest.raises(module.BridgeError, match="output name"):
        module._run_verified_worker(
            engine="docker",
            image="sha256:" + "a" * 64,
            selected="inspect-ai",
            role="baseline",
            prepared=prepared,
            output=InvalidOutput(),  # type: ignore[arg-type]
            lock_digest="sha256:" + "b" * 64,
        )


def test_evaluator_transaction_lock_and_worker_contract_mismatch_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = transaction_module()
    monkeypatch.setattr(module, "_read_regular_file", lambda *_args, **_kwargs: b"lock")
    assert module.evaluator_lock_digest("inspect-ai", container=True) == (
        "sha256:" + module.digest(b"lock")
    )

    model = tmp_path / "model"
    model.mkdir()
    dataset = tmp_path / "records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("INVARLOCK_EVALUATOR", "inspect-ai")
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_ID", "sha256:" + "a" * 64)
    monkeypatch.setenv("INVARLOCK_EVALUATOR_LOCK_SHA256", "sha256:" + "b" * 64)
    monkeypatch.setattr(module.importlib.metadata, "version", lambda _name: "0.3.263")
    monkeypatch.setattr(
        module, "evaluator_lock_digest", lambda *_args, **_kwargs: "sha256:" + "b" * 64
    )
    monkeypatch.setattr(
        module, "checkpoint_tree_sha256", lambda _path: "sha256:" + "c" * 64
    )
    monkeypatch.setattr(
        module.adapters, "_run_upstream_evaluator", lambda *_args: ([], [(1.0, {})])
    )
    with pytest.raises(module.BridgeError, match="one result per record"):
        module.worker("baseline", model, dataset, tmp_path / "output")

    generation = model / "generation_config.json"
    generation.write_text("{}", encoding="utf-8")
    fake_torch = types.ModuleType("torch")
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModelForCausalLM = object()
    fake_transformers.AutoTokenizer = object()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    with pytest.raises(module.BridgeError, match="generation defaults"):
        module.adapters._HfGreedyGenerator(model)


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
