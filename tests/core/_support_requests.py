"""Evaluation request examples and input files."""

from __future__ import annotations

import hashlib
from copy import deepcopy
from pathlib import Path

import yaml

from invarlock.core.evaluation_request import (
    CAPTURED_EVALUATION_REQUEST_FORMAT_VERSION,
    EVALUATION_REQUEST_FORMAT,
)


def _sha(character: str) -> str:
    return character * 64


def _hf_settings(*, batch_size: int = 1) -> dict[str, object]:
    return {
        "batch_size": batch_size,
        "checkpoint_tree_sha256": _sha("a"),
        "context_length": 128,
        "immutable_revision": "b" * 40,
        "max_output_tokens": 16,
        "offline": True,
        "seed": 0,
        "timeout_seconds": 30,
        "tokenizer_metadata_sha256": _sha("c"),
    }


def _materialize_run_inputs(root: Path) -> None:
    (root / "models/baseline").mkdir(parents=True)
    (root / "models/subject").mkdir(parents=True)
    (root / "datasets").mkdir()
    (root / "datasets/acceptance.jsonl").write_text("{}\n", encoding="utf-8")
    (root / "policy").mkdir()
    (root / "policy/acceptance.yaml").write_text("tier: release\n", encoding="utf-8")


def _request_payload(*, mode: str = "run") -> dict[str, object]:
    execution: dict[str, object] = {"mode": mode}
    if mode == "import":
        execution.update(
            {
                "records": "imports/paired-records.json",
                "schedule": "imports/schedule.json",
                "baseline": {
                    "identity": "imports/baseline/model-artifact.identity.json",
                    "receipt": "imports/baseline/runtime-provider.receipt.json",
                    "observation": "imports/baseline/runtime-scoring.observation.json",
                    "run_report": "imports/baseline/runtime-side.report.json",
                    "runtime_manifest": "imports/baseline/runtime.manifest.json",
                    "runtime_config": "imports/baseline/run.yaml",
                },
                "subject": {
                    "identity": "imports/subject/model-artifact.identity.json",
                    "receipt": "imports/subject/runtime-provider.receipt.json",
                    "observation": "imports/subject/runtime-scoring.observation.json",
                    "run_report": "imports/subject/runtime-side.report.json",
                    "runtime_manifest": "imports/subject/runtime.manifest.json",
                    "runtime_config": "imports/subject/run.yaml",
                },
            }
        )
    dataset: object = "datasets/acceptance.jsonl"
    if mode == "run":
        dataset = {
            "path": "datasets/acceptance.jsonl",
            "sha256": hashlib.sha256(b"{}\n").hexdigest(),
            "format": "jsonl",
            "name": "acceptance",
            "split": "validation",
            "input_field": "prompt",
            "expected_output_field": "expected",
        }
    return {
        "format_version": EVALUATION_REQUEST_FORMAT,
        "comparison": {
            "baseline": {
                "artifact": {
                    "path": "models/baseline",
                    "model_id": "org/baseline",
                    "locator": "hf://org/baseline@" + "b" * 40,
                },
                "runtime": {
                    "provider": "hf_transformers",
                    "settings": _hf_settings(),
                },
            },
            "subject": {
                "artifact": {
                    "path": "models/subject",
                    "model_id": "org/subject",
                    "locator": "hf://org/subject@" + "b" * 40,
                },
                "runtime": {
                    "provider": "hf_transformers",
                    "settings": _hf_settings(batch_size=2),
                },
            },
            "dataset": dataset,
            "policy": "policy/acceptance.yaml",
            "task": "text_causal",
            "metric": "exact_match",
        },
        "execution": execution,
        "output": {"evidence": "artifacts/evidence"},
    }


def _run_comparison(tmp_path: Path) -> tuple[dict[str, object], dict[str, object]]:
    _materialize_run_inputs(tmp_path)
    payload = _request_payload()
    comparison = payload["comparison"]
    assert isinstance(comparison, dict)
    return payload, comparison


def _runtime(comparison: dict[str, object], side_name: str) -> dict[str, object]:
    side = comparison[side_name]
    assert isinstance(side, dict)
    runtime = side["runtime"]
    assert isinstance(runtime, dict)
    return runtime


def _materialize_import_inputs(root: Path) -> None:
    for relative in (
        "imports/paired-records.json",
        "imports/schedule.json",
        "imports/baseline/model-artifact.identity.json",
        "imports/baseline/runtime-provider.receipt.json",
        "imports/baseline/runtime-scoring.observation.json",
        "imports/baseline/runtime-side.report.json",
        "imports/baseline/runtime.manifest.json",
        "imports/baseline/run.yaml",
        "imports/subject/model-artifact.identity.json",
        "imports/subject/runtime-provider.receipt.json",
        "imports/subject/runtime-scoring.observation.json",
        "imports/subject/runtime-side.report.json",
        "imports/subject/runtime.manifest.json",
        "imports/subject/run.yaml",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")


def _write_request(path: Path, payload: object) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _valid_request(tmp_path: Path, *, mode: str = "run") -> Path:
    _materialize_run_inputs(tmp_path)
    if mode == "import":
        _materialize_import_inputs(tmp_path)
    return _write_request(tmp_path / "request.yaml", _request_payload(mode=mode))


def _captured_payload() -> dict[str, object]:
    source = {"path": "inputs/run.json", "adapter": "invarlock"}
    return {
        "format_version": CAPTURED_EVALUATION_REQUEST_FORMAT_VERSION,
        "execution": {"mode": "captured"},
        "comparison": {
            "baseline": dict(source),
            "subject": dict(source, path="inputs/subject.json"),
            "policy": "policy.json",
        },
        "output": {"evidence": "artifacts/evidence"},
    }


def model(tmp_path):
    (tmp_path / "judge-model").mkdir(exist_ok=True)
    value = deepcopy(_request_payload()["comparison"]["baseline"])
    value["artifact"].update(path="judge-model", model_id="org/judge")
    return value


def collected(tmp_path):
    return {
        "format_version": "invarlock/evaluation-request-v3",
        "execution": {
            "mode": "judge_collect",
            "collection": {
                "integration": "runtime-provider-judge",
                "configuration": "collection.json",
                "model": model(tmp_path),
            },
        },
        "comparison": {
            "baseline_run": "baseline.json",
            "subject_run": "subject.json",
            "plan": "plan.json",
            "measurements": None,
            "policy": "policy.json",
        },
        "output": {"evidence": "evidence", "signer_identity": "release"},
    }
