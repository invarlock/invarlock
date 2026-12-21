from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from tests._support_scripts import load_script
from tests.examples._support_evaluator_transaction import (
    ROOT,
    transaction_module,
)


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
