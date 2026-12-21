from __future__ import annotations

import builtins
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml

from tests.examples._support_lm_evaluation_harness import (
    EXAMPLE,
    ROOT,
)

MODEL_INPUTS = EXAMPLE.with_name("model_inputs.py")


def _model_inputs_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("lm_eval_model_inputs", MODEL_INPUTS)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_model_inputs_pin_public_qwen35_snapshots_and_closed_records() -> None:
    module = _model_inputs_module()

    assert [
        (snapshot.role, snapshot.repository, snapshot.revision)
        for snapshot in module.SNAPSHOTS
    ] == [
        (
            "baseline",
            "Qwen/Qwen3.5-0.8B-Base",
            "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
        ),
        (
            "subject",
            "Qwen/Qwen3.5-0.8B",
            "2fc06364715b967f1860aea9cf38778875588b17",
        ),
    ]
    assert all(
        len(item.sha256) == 64 and item.byte_length > 0
        for snapshot in module.SNAPSHOTS
        for item in snapshot.files
    )
    assert all(
        item.name != "generation_config.json"
        for snapshot in module.SNAPSHOTS
        for item in snapshot.files
    )
    records = module._records()
    assert len(records) == 102
    assert len({record["id"] for record in records}) == 102
    assert all(record["id"].startswith("causal-cloze-") for record in records)


def test_model_inputs_direct_script_bootstraps_the_repository(
    tmp_path: Path,
) -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")

    completed = subprocess.run(
        [sys.executable, str(MODEL_INPUTS), "--help"],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert (
        "--corpus-profile {quick,deployment,flagship,portability}" in completed.stdout
    )
    assert "--benchmark-source" not in completed.stdout


@pytest.mark.parametrize(
    "missing",
    ["unrelated_dependency", "examples.integrations.evaluator_transaction.corpora"],
)
def test_model_inputs_propagate_import_failure_without_retry(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    real_import = builtins.__import__
    attempts = 0

    def reject_corpus_import(
        name: str,
        globals: object = None,
        locals: object = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        nonlocal attempts
        if name == "examples.integrations.evaluator_transaction.corpora":
            attempts += 1
            raise ModuleNotFoundError(f"No module named '{missing}'", name=missing)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", reject_corpus_import)

    with pytest.raises(ModuleNotFoundError) as exc:
        _model_inputs_module()
    assert exc.value.name == missing
    assert attempts == 1


def test_model_input_download_accepts_only_the_pinned_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _model_inputs_module()
    payload = b"authenticated snapshot file"
    item = module.SnapshotFile(
        "model.bin", len(payload), hashlib.sha256(payload).hexdigest()
    )
    snapshot = module.Snapshot("baseline", "Qwen/example", "a" * 40, "qwen3", (item,))

    class Response:
        def __init__(self) -> None:
            self.payload = payload

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self, _size: int) -> bytes:
            value, self.payload = self.payload, b""
            return value

    monkeypatch.setattr(
        module.urllib.request, "urlopen", lambda *_args, **_kwargs: Response()
    )
    destination = tmp_path / item.name
    module._download(destination, snapshot, item)
    assert destination.read_bytes() == payload

    bad = module.SnapshotFile("bad.bin", len(payload), "0" * 64)
    monkeypatch.setattr(
        module.urllib.request, "urlopen", lambda *_args, **_kwargs: Response()
    )
    with pytest.raises(RuntimeError, match="is not pinned"):
        module._download(tmp_path / bad.name, snapshot, bad)
    assert not (tmp_path / "bad.bin.partial").exists()


@pytest.mark.parametrize(
    ("chunk", "byte_length", "message"),
    [
        ("not-bytes", 9, "did not return bytes"),
        (b"too large", 1, "exceeds its pinned size"),
    ],
)
def test_model_input_download_rejects_invalid_streams_and_removes_partial_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chunk: object,
    byte_length: int,
    message: str,
) -> None:
    module = _model_inputs_module()
    item = module.SnapshotFile("model.bin", byte_length, "0" * 64)
    snapshot = module.Snapshot("baseline", "Qwen/example", "a" * 40, "qwen3", (item,))

    class Response:
        def __init__(self) -> None:
            self.chunk = chunk

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self, _size: int) -> object:
            value, self.chunk = self.chunk, b""
            return value

    monkeypatch.setattr(
        module.urllib.request, "urlopen", lambda *_args, **_kwargs: Response()
    )
    destination = tmp_path / item.name

    with pytest.raises(RuntimeError, match=message):
        module._download(destination, snapshot, item)

    assert not destination.exists()
    assert not destination.with_suffix(".bin.partial").exists()


def test_model_input_snapshot_staging_validates_architecture_and_cleans_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _model_inputs_module()
    item = module.SnapshotFile("config.json", 1, "0" * 64)

    def stage(payload: str) -> tuple[Path, object]:
        snapshot = module.Snapshot(
            "baseline", "Qwen/example", "a" * 40, "qwen3", (item,)
        )
        root = tmp_path / ("valid" if "qwen3" in payload else "invalid")
        root.mkdir()

        def download(destination: Path, *_args: object) -> None:
            destination.write_text(payload, encoding="utf-8")

        monkeypatch.setattr(module, "_download", download)
        return root, snapshot

    root, snapshot = stage('{"model_type":"qwen3"}')
    destination = module.stage_snapshot(root, snapshot)
    assert destination == root / "baseline"
    assert (
        json.loads((destination / "config.json").read_text())["model_type"] == "qwen3"
    )

    root, snapshot = stage('{"model_type":"other"}')
    with pytest.raises(RuntimeError, match="architecture is not pinned"):
        module.stage_snapshot(root, snapshot)
    assert not (root / "baseline").exists()


def test_model_input_snapshot_pair_is_staged_concurrently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _model_inputs_module()
    snapshots = (
        module.Snapshot("baseline", "Qwen/base", "a" * 40, "qwen3", ()),
        module.Snapshot("subject", "Qwen/subject", "b" * 40, "qwen3", ()),
    )
    observed: list[str] = []
    rendezvous = threading.Barrier(2, timeout=5)

    def stage(root: Path, snapshot: object) -> Path:
        observed.append(snapshot.role)
        rendezvous.wait()
        return root / snapshot.role

    monkeypatch.setattr(
        module, "model_profile", lambda _key: SimpleNamespace(snapshots=snapshots)
    )
    monkeypatch.setattr(module, "stage_snapshot", stage)

    staged = module.stage_snapshots(tmp_path / "models")

    assert staged == {
        "baseline": tmp_path / "models/baseline",
        "subject": tmp_path / "models/subject",
    }
    assert sorted(observed) == ["baseline", "subject"]


def test_model_input_records_render_the_closed_semantic_corpus_per_family() -> None:
    module = _model_inputs_module()
    quick = module._records(module.corpus_profile("quick"))
    deployment = module._records(module.corpus_profile("deployment"))
    flagship = module._records(module.corpus_profile("flagship"))
    portability = module._records(module.corpus_profile("portability"))

    assert len(quick) == 102
    assert len(deployment) == 400
    assert len(flagship) == 400
    assert len(portability) == 400
    assert [record["id"] for record in portability] == [
        record["id"] for record in flagship
    ]
    assert {record["expected"] for record in flagship} == set("ABCDEFGHIJ")
    assert all(record["id"].startswith("lambada-openai-") for record in deployment)
    assert all(record["expected"].startswith(" ") for record in deployment)
    assert all(
        record["prompt"].startswith("<|im_start|>system\n") for record in flagship
    )
    assert all(
        record["prompt"].startswith("<bos><|turn>system\n") for record in portability
    )


def test_model_input_tokenization_enforces_target_and_context_bounds() -> None:
    module = _model_inputs_module()
    record = {"id": "one", "prompt": "prompt", "expected": "A"}

    class Tokenizer:
        target_ids = [3]
        decoded = "A"

        def __call__(self, text: str, **_kwargs: object) -> dict[str, list[int]]:
            return {"input_ids": [1, 2] if text == "prompt" else self.target_ids}

        def decode(self, _ids: list[int], **_kwargs: object) -> str:
            return self.decoded

    tokenizer = Tokenizer()
    module._validate_record_tokenization(
        [record], tokenizer, role="baseline", context_length=3
    )

    with pytest.raises(RuntimeError, match="context length"):
        module._validate_record_tokenization(
            [record], tokenizer, role="baseline", context_length=2
        )
    tokenizer.target_ids = [3, 4]
    with pytest.raises(RuntimeError, match="generation bound"):
        module._validate_record_tokenization(
            [record], tokenizer, role="baseline", context_length=4
        )
    tokenizer.target_ids = [3]
    tokenizer.decoded = "B"
    with pytest.raises(RuntimeError, match="generation bound"):
        module._validate_record_tokenization(
            [record], tokenizer, role="baseline", context_length=3
        )


def test_model_input_prepare_rejects_unpinned_derived_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _model_inputs_module()
    profile = SimpleNamespace(key="quick", dataset_sha256="0" * 64)
    models = {
        "baseline": tmp_path / "models/baseline",
        "subject": tmp_path / "models/subject",
    }

    monkeypatch.setattr(module, "corpus_profile", lambda _key: profile)
    monkeypatch.setattr(module, "stage_snapshots", lambda _root, _profile: models)
    monkeypatch.setattr(
        module.AutoTokenizer,
        "from_pretrained",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        module,
        "_records",
        lambda *_args, **_kwargs: [
            {"id": "record-1", "prompt": "Prompt", "expected": " answer"}
        ],
    )

    with pytest.raises(RuntimeError, match="does not match its pinned profile"):
        module.prepare(tmp_path / "prepared", "sha256:" + "a" * 64)


def test_model_input_authoring_binds_qwen35_ids_and_fixed_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _model_inputs_module()
    root = tmp_path / "prepared"
    model_root = tmp_path / "models"
    models: dict[str, Path] = {}
    for snapshot in module.SNAPSHOTS:
        path = model_root / snapshot.role
        path.mkdir(parents=True)
        (path / "config.json").write_text('{"model_type":"qwen3"}\n')
        models[snapshot.role] = path

    monkeypatch.setattr(module, "stage_snapshots", lambda _root, _profile: models)

    class BoundTokenizer:
        last_text = ""

        def __call__(self, text: str, **_kwargs: object) -> dict[str, list[int]]:
            self.last_text = text
            return {"input_ids": list(range(min(len(text.split()), 4)))}

        def decode(self, _ids: list[int], **_kwargs: object) -> str:
            return self.last_text

    monkeypatch.setattr(
        module.AutoTokenizer,
        "from_pretrained",
        lambda *_args, **_kwargs: BoundTokenizer(),
    )
    monkeypatch.setattr(module, "checkpoint_tree_sha256", lambda _path: "a" * 64)
    monkeypatch.setattr(
        module, "hf_tokenizer_contract_sha256", lambda _tokenizer: "b" * 64
    )
    image = "sha256:" + "c" * 64
    module.prepare(root, image)

    request = yaml.safe_load(
        (root / "evaluation/request.yaml").read_text(encoding="utf-8")
    )
    comparison = request["comparison"]
    assert comparison["dataset"]["name"] == module.DATASET_NAME
    assert comparison["baseline"]["artifact"]["locator"].startswith(
        "hf://Qwen/Qwen3.5-0.8B-Base@"
    )
    assert comparison["subject"]["artifact"]["locator"].startswith(
        "hf://Qwen/Qwen3.5-0.8B@"
    )
    assert comparison["baseline"]["runtime"]["settings"]["batch_size"] == 8
    assert comparison["subject"]["runtime"]["settings"]["batch_size"] == 8
    assert (
        comparison["baseline"]["runtime"]["settings"]["max_output_tokens"]
        == module.MAX_GENERATION_TOKENS
    )
    policy = json.loads(
        (root / "evaluation/inputs/acceptance.json").read_text(encoding="utf-8")
    )
    assert policy["resolved_policy"]["metrics"]["exact_match"] == {
        "delta_min_pp": -20.0,
        "maximum_interval_width_pp": 20.0,
        "minimum_record_count": 102,
        "minimum_side_accuracy": 0.20,
    }


def test_model_input_authoring_rejects_existing_workspace_and_unsafe_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _model_inputs_module()
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(RuntimeError, match="workspace must be new"):
        module.prepare(existing, "sha256:" + "a" * 64)

    model_root = tmp_path / "models"
    models: dict[str, Path] = {}
    for snapshot in module.SNAPSHOTS:
        checkpoint = model_root / snapshot.role
        checkpoint.mkdir(parents=True)
        (checkpoint / "config.json").write_text(
            '{"model_type":"qwen3"}\n', encoding="utf-8"
        )
        models[snapshot.role] = checkpoint
    monkeypatch.setattr(module, "stage_snapshots", lambda _root, _profile: models)

    class OversizeTokenizer:
        def __call__(self, _text: str, **_kwargs: object) -> dict[str, list[int]]:
            return {"input_ids": [1, 2, 3, 4, 5]}

        def decode(self, _ids: list[int], **_kwargs: object) -> str:
            return "different"

    monkeypatch.setattr(
        module.AutoTokenizer,
        "from_pretrained",
        lambda *_args, **_kwargs: OversizeTokenizer(),
    )
    with pytest.raises(RuntimeError, match="lossless generation bound"):
        module.prepare(tmp_path / "oversize", "sha256:" + "b" * 64)


@pytest.mark.parametrize(
    "profile", [None, "quick", "deployment", "flagship", "portability"]
)
def test_model_input_main_resolves_workspace_and_dispatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str | None
) -> None:
    module = _model_inputs_module()
    workspace = tmp_path / "parent/../prepared"
    image = "sha256:" + "c" * 64
    observed: list[tuple[Path, str, str]] = []
    arguments = [
        str(MODEL_INPUTS),
        "--workspace",
        str(workspace),
        "--runtime-image",
        image,
    ]
    if profile:
        arguments.extend(["--corpus-profile", profile])
    monkeypatch.setattr(sys, "argv", arguments)
    monkeypatch.setattr(
        module,
        "prepare",
        lambda root, runtime_image, *, corpus_profile_key: observed.append(
            (root, runtime_image, corpus_profile_key)
        ),
    )

    assert module.main() == 0
    assert observed == [(workspace.expanduser().resolve(), image, profile or "quick")]


def test_model_input_main_rejects_linked_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _model_inputs_module()
    missing = tmp_path / "missing-workspace"
    linked = tmp_path / "linked-workspace"
    linked.symlink_to(missing, target_is_directory=True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(MODEL_INPUTS),
            "--workspace",
            str(linked),
            "--runtime-image",
            "sha256:" + "a" * 64,
        ],
    )
    with pytest.raises(RuntimeError, match="prepared workspace must be new"):
        module.main()
    assert not missing.exists()
