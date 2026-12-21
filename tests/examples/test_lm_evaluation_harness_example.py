from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from tests.examples._support_evaluator_transaction import bridge_schedule
from tests.examples._support_lm_evaluation_harness import (
    harness_module,
    run_manifest,
    sample_digest,
)


def test_flagship_harness_profile_isolates_each_inference_record() -> None:
    module = harness_module()
    config = module.execution_config(module.corpus_profile("flagship"))

    assert config["batch_size"] == 1
    assert config["model_profile"] == "qwen35-9b-base-to-post-trained-bf16-singleton-v1"


def _sample(*, record_id: str = "stable-1", prompt: str = "Prompt") -> dict:
    doc = {"expected": "Answer", "id": record_id, "prompt": "Prompt"}
    return {
        "doc_id": 0,
        "doc": doc,
        "target": "Answer",
        "arguments": {
            "gen_args_0": {
                "arg_0": prompt,
                "arg_1": {
                    "do_sample": False,
                    "max_gen_toks": 1,
                    "until": ["\n"],
                },
            }
        },
        "resps": [["Answer"]],
        "filtered_resps": ["Answer"],
        "filter": "none",
        "metrics": ["exact_match"],
        "doc_hash": sample_digest(
            json.dumps(doc, indent=2, default=str, ensure_ascii=False).encode()
        ),
        "prompt_hash": sample_digest(prompt.encode()),
        "target_hash": sample_digest(b"Answer"),
        "exact_match": 1.0,
    }


def _write_jsonl(path: Path, value: object) -> None:
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def _write_run(tmp_path: Path, module: ModuleType) -> Path:
    run_dir = tmp_path / "baseline"
    run_dir.mkdir()
    samples = run_dir / "samples.jsonl"
    _write_jsonl(samples, _sample())
    manifest = {
        **run_manifest(module, "baseline", samples),
        "model_tree_sha256": "sha256:" + ("a" * 64),
        "dataset_sha256": "b" * 64,
        "runtime_image_digest": "sha256:" + "c" * 64,
        "record_count": 1,
        "stable_id_field": "id",
    }
    manifest_path = run_dir / "run-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


def test_adapter_writes_schedule_bound_records(tmp_path: Path) -> None:
    module = harness_module()
    samples = tmp_path / "samples.jsonl"
    destination = tmp_path / "records.jsonl"
    _write_jsonl(samples, _sample())

    bindings = module.adapt(samples, bridge_schedule(), destination)

    record = json.loads(destination.read_text(encoding="utf-8"))
    assert record["record_id"] == "stable-1"
    assert record["output_text"] == "Answer"
    assert "exact_match" not in record
    assert bindings == [
        {
            "doc_sha256": _sample()["doc_hash"],
            "output_sha256": sample_digest(b"Answer"),
            "prompt_sha256": sample_digest(b"Prompt"),
            "record_id": "stable-1",
            "target_sha256": sample_digest(b"Answer"),
        }
    ]
    assert "Prompt" not in json.dumps(bindings)


def test_compact_provenance_has_a_headroom_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = harness_module()

    assert module._compact_provenance_bytes({"format": "test"}).endswith(b"\n")
    monkeypatch.setattr(module, "MAX_PROVENANCE_BYTES", 4)
    with pytest.raises(module.BridgeError, match="provenance exceeds"):
        module._compact_provenance_bytes({"format": "test"})


def test_worker_runs_the_pinned_harness_and_binds_official_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = harness_module()
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}\n", encoding="utf-8")
    dataset = tmp_path / "records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "output"
    commands: list[list[str]] = []
    monkeypatch.setattr(
        module.importlib.metadata, "version", lambda _name: module.VERSION
    )

    def run_bounded(command: list[str], *, timeout_seconds: int, label: str) -> object:
        assert timeout_seconds == module.WORKER_TIMEOUT_SECONDS
        assert label == "LM Evaluation Harness execution"
        commands.append(command)
        raw = Path(command[command.index("--output_path") + 1])
        raw.mkdir(parents=True)
        (raw / "samples_task.jsonl").write_text('{"sample":1}\n', encoding="utf-8")
        return type(
            "Result",
            (),
            {"returncode": 0, "stdout": "", "stderr": ""},
        )()

    monkeypatch.setattr(module, "_run_bounded_command", run_bounded)
    module.worker("baseline", model, dataset, output)

    command = commands[0]
    assert command[:4] == [sys.executable, "-m", "lm_eval", "run"]
    assert command[command.index("--device") + 1] == "cpu"
    assert command[command.index("--batch_size") + 1] == "8"
    assert command[command.index("--seed") + 1] == "20260716"
    assert command[command.index("--model") + 1] == "hf"
    assert "backend=causal" in command[command.index("--model_args") + 1]
    assert "dtype=float32" in command[command.index("--model_args") + 1]
    assert "trust_remote_code=False" in command[command.index("--model_args") + 1]
    assert "--log_samples" in command
    manifest = json.loads((output / "run-manifest.json").read_text(encoding="utf-8"))
    assert manifest["harness_version"] == module.VERSION
    assert manifest["task_config"] == module.task_config(str(dataset))
    assert manifest["task_config_sha256"] == module.digest(
        module.canonical_json_bytes(module.task_config(str(dataset)))
    )
    assert manifest["model_tree_sha256"] == module.checkpoint_tree_sha256(model)
    assert manifest["dataset_sha256"] == sample_digest(dataset.read_bytes())
    assert manifest["samples_sha256"] == sample_digest(
        (output / "samples.jsonl").read_bytes()
    )
    assert manifest["execution_config"] == module.execution_config()
    assert manifest["execution_config_sha256"] == module.digest(
        module.canonical_json_bytes(module.execution_config())
    )

    monkeypatch.setattr(module.importlib.metadata, "version", lambda _name: "0")
    with pytest.raises(module.BridgeError, match="must contain"):
        module.worker("baseline", model, dataset, tmp_path / "wrong-version")
    monkeypatch.setattr(
        module.importlib.metadata, "version", lambda _name: module.VERSION
    )
    with pytest.raises(module.BridgeError, match="inputs must exist"):
        module.worker("baseline", model, dataset, output)

    monkeypatch.setattr(
        module,
        "_run_bounded_command",
        lambda *_args, **_kwargs: type(
            "Result", (), {"returncode": 3, "stdout": "", "stderr": "failed"}
        )(),
    )
    with pytest.raises(module.BridgeError, match="execution failed"):
        module.worker("baseline", model, dataset, tmp_path / "failed-run")

    monkeypatch.setattr(
        module,
        "_run_bounded_command",
        lambda *_args, **_kwargs: type(
            "Result", (), {"returncode": 0, "stdout": "", "stderr": ""}
        )(),
    )
    with pytest.raises(module.BridgeError, match="one per-record file"):
        module.worker("baseline", model, dataset, tmp_path / "missing-samples")


@pytest.mark.parametrize("target", ["model", "dataset", "task"])
def test_worker_rejects_inputs_changed_during_harness_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    module = harness_module()
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}\n", encoding="utf-8")
    dataset = tmp_path / "records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(
        module.importlib.metadata, "version", lambda _name: module.VERSION
    )

    def run_bounded(command: list[str], *, timeout_seconds: int, label: str) -> object:
        assert timeout_seconds == module.WORKER_TIMEOUT_SECONDS
        assert label == "LM Evaluation Harness execution"
        if target == "model":
            (model / "config.json").write_text('{"changed":true}\n', encoding="utf-8")
        elif target == "dataset":
            dataset.write_text('{"changed":true}\n', encoding="utf-8")
        else:
            Path(command[command.index("--tasks") + 1]).write_text(
                "task: changed\n", encoding="utf-8"
            )
        return type("Result", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(module, "_run_bounded_command", run_bounded)
    with pytest.raises(module.BridgeError, match="inputs changed during execution"):
        module.worker("baseline", model, dataset, tmp_path / "output")


def test_worker_rejects_checkpoint_generation_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = harness_module()
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}\n", encoding="utf-8")
    (model / "generation_config.json").write_text(
        '{"max_new_tokens":2048}\n', encoding="utf-8"
    )
    dataset = tmp_path / "records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(
        module.importlib.metadata, "version", lambda _name: module.VERSION
    )

    with pytest.raises(module.BridgeError, match="generation defaults"):
        module.worker("baseline", model, dataset, tmp_path / "output")


def test_harness_worker_rejects_a_dataset_outside_its_declared_corpus_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = harness_module()
    monkeypatch.setenv("INVARLOCK_CORPUS_PROFILE", "flagship")
    monkeypatch.setattr(
        module.importlib.metadata, "version", lambda _name: module.VERSION
    )
    monkeypatch.setattr(module, "checkpoint_tree_sha256", lambda _path: "a" * 64)
    model = tmp_path / "model"
    model.mkdir()
    dataset = tmp_path / "records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")

    with pytest.raises(module.BridgeError, match="pinned evaluator corpus"):
        module.worker("baseline", model, dataset, tmp_path / "output")


def test_adapter_rejects_aggregate_only_results(tmp_path: Path) -> None:
    module = harness_module()
    samples = tmp_path / "samples.jsonl"
    _write_jsonl(samples, {"results": {"exact_match": 1.0}})

    with pytest.raises(module.BridgeError, match="aggregate-only"):
        module.adapt(samples, bridge_schedule(), tmp_path / "records.jsonl")


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("wrong-count", "one Harness sample"),
        ("not-object", "is not an object"),
        ("missing-facts", "lacks per-record facts"),
        ("wrong-prompt", "prompt does not match"),
        ("missing-response", "lacks one model response"),
    ],
)
def test_adapter_rejects_incomplete_per_record_output(
    tmp_path: Path, case: str, message: str
) -> None:
    module = harness_module()
    samples = tmp_path / "samples.jsonl"
    if case == "wrong-count":
        samples.write_bytes(b"")
    elif case == "not-object":
        _write_jsonl(samples, "not-an-object")
    elif case == "missing-facts":
        _write_jsonl(samples, {})
    else:
        sample = _sample(prompt="different" if case == "wrong-prompt" else "Prompt")
        if case == "missing-response":
            sample["filtered_resps"] = []
        _write_jsonl(samples, sample)

    with pytest.raises(module.BridgeError, match=message):
        module.adapt(samples, bridge_schedule(), tmp_path / "records.jsonl")


def test_adapter_rejects_unstable_ids(tmp_path: Path) -> None:
    module = harness_module()
    samples = tmp_path / "samples.jsonl"
    _write_jsonl(samples, _sample(record_id="0"))

    with pytest.raises(module.BridgeError, match="stable, ordered ID"):
        module.adapt(samples, bridge_schedule(), tmp_path / "records.jsonl")


def test_adapter_rejects_authenticated_input_tampering(tmp_path: Path) -> None:
    module = harness_module()
    samples = tmp_path / "samples.jsonl"
    value = _sample()
    value["target"] = "changed"
    _write_jsonl(samples, value)

    with pytest.raises(module.BridgeError, match="authenticated inputs"):
        module.adapt(samples, bridge_schedule(), tmp_path / "records.jsonl")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_gen_toks", 2),
        ("do_sample", True),
        ("until", []),
    ],
)
def test_adapter_rejects_generation_setting_drift(
    tmp_path: Path, field: str, value: object
) -> None:
    module = harness_module()
    samples = tmp_path / "samples.jsonl"
    sample = _sample()
    sample["arguments"]["gen_args_0"]["arg_1"][field] = value
    _write_jsonl(samples, sample)

    with pytest.raises(module.BridgeError, match="generation settings"):
        module.adapt(samples, bridge_schedule(), tmp_path / "records.jsonl")


def test_run_manifest_rejects_output_tampering(tmp_path: Path) -> None:
    module = harness_module()
    manifest = _write_run(tmp_path, module)
    with (manifest.parent / "samples.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{}\n")

    with pytest.raises(module.BridgeError, match="tampered"):
        module.load_run(manifest, "baseline")


def test_run_manifest_requires_provenance(tmp_path: Path) -> None:
    module = harness_module()

    with pytest.raises(module.BridgeError, match="provenance is missing"):
        module.load_run(tmp_path / "missing.json", "baseline")


@pytest.mark.parametrize("missing", ["execution_config", "runtime_image_digest"])
def test_run_manifest_rejects_incomplete_provenance(
    tmp_path: Path, missing: str
) -> None:
    module = harness_module()
    manifest = _write_run(tmp_path, module)
    value = json.loads(manifest.read_text(encoding="utf-8"))
    del value[missing]
    manifest.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(module.BridgeError, match="provenance is incomplete"):
        module.load_run(manifest, "baseline")


def test_run_manifest_requires_the_expected_task_configuration(tmp_path: Path) -> None:
    module = harness_module()
    manifest = _write_run(tmp_path, module)
    value = json.loads(manifest.read_text(encoding="utf-8"))
    value["task_config"]["generation_kwargs"]["do_sample"] = True
    value["task_config_sha256"] = module.digest(
        module.canonical_json_bytes(value["task_config"])
    )
    manifest.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(module.BridgeError, match="provenance is invalid"):
        module.load_run(manifest, "baseline")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("batch_size", 1),
        ("device", "cuda"),
        ("dtype", "float16"),
        ("max_generation_tokens", 2),
        ("seed", 0),
        ("checkpoint_generation_config", "included"),
        ("harness_backend", "other"),
        ("harness_model", "other"),
        ("trust_remote_code", True),
    ],
)
def test_run_manifest_rejects_execution_profile_drift(
    tmp_path: Path, field: str, value: object
) -> None:
    module = harness_module()
    manifest = _write_run(tmp_path, module)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["execution_config"][field] = value
    payload["execution_config_sha256"] = module.digest(
        module.canonical_json_bytes(payload["execution_config"])
    )
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(module.BridgeError, match="provenance is invalid"):
        module.load_run(manifest, "baseline")


def test_harness_bounded_command_captures_failures_and_start_errors(
    tmp_path: Path,
) -> None:
    module = harness_module()
    completed = module._run_bounded_command(
        [sys.executable, "-c", "print('ok')"],
        timeout_seconds=10,
        label="test command",
    )
    assert completed.returncode == 0
    assert completed.stdout == "ok\n"
    failed = module._run_bounded_command(
        [
            sys.executable,
            "-c",
            "import sys; print('failed', file=sys.stderr); sys.exit(3)",
        ],
        timeout_seconds=10,
        label="test command",
    )
    assert failed.returncode == 3
    assert "failed" in failed.stderr
    with pytest.raises(module.BridgeError, match="could not start"):
        module._run_bounded_command(
            [str(tmp_path / "missing-command")],
            timeout_seconds=10,
            label="test command",
        )
