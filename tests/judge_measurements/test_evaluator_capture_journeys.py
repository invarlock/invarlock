"""Signed offline scorer journeys preserve native exports and evaluator identities."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from invarlock.cli.app import app
from invarlock.evaluation_record_contracts.contracts import digest
from invarlock.evaluation_records.adapters import load_run
from invarlock.evaluator_capture import capture_evaluator_run
from invarlock.judge_measurements import native_workflow
from tests.judge_measurements._support_capture import _journey, _write_request

ROOT = Path(__file__).resolve().parents[2]
EXPORTS = ROOT / "tests/evaluation_records/fixtures"
PROFILES = json.loads(
    (ROOT / "examples/evaluator-qualification/matrix.json").read_bytes()
)["profiles"]
ECOSYSTEMS = [profile["profile_id"] for profile in PROFILES]


@pytest.fixture(autouse=True)
def no_collection(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("retained measurement import attempted judge collection")

    monkeypatch.setattr(native_workflow, "collection_preflight", forbidden)
    monkeypatch.setattr(native_workflow, "collect_frozen", forbidden)


@pytest.fixture
def capture_helper():
    path = ROOT / "examples/evaluator-qualification/maintained/capture.py"
    spec = importlib.util.spec_from_file_location("capture_journey_helper", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "filename,adapter,pointer,version",
    [
        ("inspect-0.3.254.json", "inspect-json", "/input", "0.3.254"),
        ("lm-eval-0.4.12.jsonl", "lm-eval-samples", "/context/arguments/0/0", "0.4.12"),
        ("promptfoo-0.121.19.jsonl", "promptfoo-jsonl", "/context/prompt", "0.121.19"),
    ],
)
def test_retained_exports_project_evaluate_verify_and_report(
    tmp_path, filename, adapter, pointer, version
):
    sources, runs = [], []
    raw = (EXPORTS / filename).read_bytes()
    for side, marker in (("baseline", "a"), ("subject", "b")):
        path = tmp_path / f"{side}-{filename}"
        path.write_bytes(raw)
        source = {
            "adapter": adapter,
            "source": {"name": adapter, "version": version},
            "run_id": side,
            "artifact_digest": "sha256:" + marker * 64,
            "input_projection": {"kind": "json-pointer", "pointer": pointer},
        }
        runs.append(load_run(path, **source))
        sources.append({"path": path.name, **source})
    request, key, recipient = _write_request(tmp_path, sources, runs)
    _journey(tmp_path, request, key, recipient, runs)


@pytest.mark.parametrize("ecosystem", ECOSYSTEMS)
def test_all_maintained_evaluator_identities_use_captured_judge_journey(
    tmp_path, capture_helper, ecosystem
):
    records = [
        {
            "id": "case-1",
            "input": "What is the capital of France?",
            "expected": "Paris",
            "output": "Paris",
        },
        {
            "id": "case-2",
            "input": "Return the release label.",
            "expected": "approved",
            "output": "candidate",
        },
    ]
    records_path = tmp_path / "records.json"
    records_path.write_text(json.dumps(records))
    sources, runs = [], []
    for side, marker in (("baseline", "a"), ("subject", "b")):
        run = capture_helper.capture_records(
            ecosystem=ecosystem,
            records_path=records_path,
            run_id=side,
            artifact_digest="sha256:" + marker * 64,
            source_version="1.2.3",
        )
        assert (
            run["source"]["name"]
            == capture_helper.profiles()[ecosystem]["upstream"]["name"]
        )
        assert run["source"]["version"] == "1.2.3"
        path = tmp_path / f"{side}.json"
        path.write_text(json.dumps(run))
        sources.append({"path": path.name, "adapter": "invarlock"})
        runs.append(run)
    request, key, recipient = _write_request(tmp_path, sources, runs)
    _journey(tmp_path, request, key, recipient, runs)


def _structured_request(tmp_path):
    row = {
        "id": "one",
        "input": {"prompt": "question", "case_fact": "original"},
        "expected": "yes",
        "output": "yes",
    }
    runs, sources = [], []
    for side, marker in (("baseline", "a"), ("subject", "b")):
        run = capture_evaluator_run(
            [row],
            source={"name": "case-evaluator", "version": "1"},
            run_id=side,
            artifact_digest="sha256:" + marker * 64,
            input_projection={"kind": "json-pointer", "pointer": "/input/prompt"},
        )
        path = tmp_path / f"{side}.json"
        path.write_text(json.dumps(run))
        runs.append(run)
        sources.append({"path": path.name, "adapter": "invarlock"})
    return _write_request(tmp_path, sources, runs)


@pytest.mark.parametrize(
    "mutation", ["projected-text", "unselected-source", "measurements", "aggregate"]
)
def test_captured_judge_rejects_modified_or_aggregate_inputs_before_publication(
    tmp_path, mutation
):
    request, key, _ = _structured_request(tmp_path)
    path = tmp_path / (
        "measurements.json" if mutation == "measurements" else "subject.json"
    )
    value = json.loads(path.read_bytes())
    if mutation == "projected-text":
        value["records"][0]["input"] = "changed prompt"
    elif mutation == "unselected-source":
        binding = value["records"][0]["context"]["input_projection"]
        binding["source"]["input"]["case_fact"] = "changed fact"
        binding["source_digest"] = digest(binding["source"])
    elif mutation == "measurements":
        value["trials"][0]["attempts"][0]["request"]["text"] = "changed request"
    else:
        value = {"accuracy": 1, "count": 1}
    path.write_text(json.dumps(value))
    result = CliRunner().invoke(
        app, ["evaluate", str(request), "--signing-key", str(key), "--json"]
    )
    assert result.exit_code != 0, result.output
    assert not (tmp_path / "evidence").exists()
    assert not (tmp_path / "judge-work").exists()


@pytest.mark.parametrize(
    "pointer", ["/input", "/context/missing", "/context/arguments/0", "/output"]
)
def test_ambiguous_or_missing_native_projection_fails_before_judging(tmp_path, pointer):
    request, key, _ = _structured_request(tmp_path)
    export = tmp_path / "lm.jsonl"
    export.write_bytes((EXPORTS / "lm-eval-0.4.12.jsonl").read_bytes())
    value = yaml.safe_load(request.read_text())
    for side in ("baseline", "subject"):
        value["comparison"][side] = {
            "path": export.name,
            "adapter": "lm-eval-samples",
            "source": {"name": "lm_eval", "version": "0.4.12"},
            "run_id": side,
            "artifact_digest": "sha256:" + "a" * 64,
            "input_projection": {"kind": "json-pointer", "pointer": pointer},
        }
    request.write_text(yaml.safe_dump(value))
    result = CliRunner().invoke(
        app, ["evaluate", str(request), "--signing-key", str(key), "--json"]
    )
    assert result.exit_code != 0, result.output
    assert "projection" in result.output or "pointer" in result.output
    assert not (tmp_path / "evidence").exists()
