"""Run, import and captured evaluation inputs, observations and judge workspaces."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
import yaml

from invarlock.core.evaluation_request import (
    EVALUATION_REQUEST_FORMAT,
    CapturedEvaluationRequest,
    EvaluationRequestError,
    load_evaluation_request,
)
from invarlock.core.schedule_preparation import LocalDatasetRequest
from tests.core._support_requests import (
    _captured_payload,
    _materialize_import_inputs,
    _materialize_run_inputs,
    _request_payload,
    _run_comparison,
    _valid_request,
    _write_request,
)


def test_load_run_request_resolves_two_closed_runtime_sides(tmp_path: Path) -> None:
    request = load_evaluation_request(_valid_request(tmp_path))

    assert request.format_version == EVALUATION_REQUEST_FORMAT
    assert request.root == tmp_path.resolve()
    assert request.comparison.baseline.artifact.path == (tmp_path / "models/baseline")
    assert request.comparison.baseline.runtime.provider == "hf_transformers"
    assert request.comparison.subject.runtime.settings["batch_size"] == 2
    assert request.comparison.metric == "exact_match"
    assert isinstance(request.comparison.dataset, LocalDatasetRequest)
    assert request.comparison.dataset.path == tmp_path / "datasets/acceptance.jsonl"
    assert request.comparison.dataset.sha256 == hashlib.sha256(b"{}\n").hexdigest()
    assert request.comparison.dataset.input_field == "prompt"
    assert request.execution.mode == "run"
    assert request.execution.records is None
    assert request.output.evidence == tmp_path / "artifacts/evidence"
    with pytest.raises(TypeError):
        request.comparison.subject.runtime.settings["batch_size"] = 8  # type: ignore[index]


@pytest.mark.parametrize(
    "host_control",
    ["runtime_cpus", "runtime_memory_mib", "runtime_user", "container_engine"],
)
def test_run_request_cannot_select_caller_owned_oci_host_controls(
    tmp_path: Path,
    host_control: str,
) -> None:
    _materialize_run_inputs(tmp_path)
    payload = _request_payload()
    execution = payload["execution"]
    assert isinstance(execution, dict)
    execution[host_control] = "untrusted-request-value"

    with pytest.raises(EvaluationRequestError, match="does not match"):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


def test_request_resolves_optional_observation_payloads_without_embedding_paths(
    tmp_path: Path,
) -> None:
    _materialize_run_inputs(tmp_path)
    observation = tmp_path / "observations/subject-spectral.json"
    observation.parent.mkdir()
    observation.write_text(
        '{"format":"invarlock/diagnostic-observation-v1","kind":"spectral",'
        '"status":"observation"}\n',
        encoding="utf-8",
    )
    payload = _request_payload()
    payload["observations"] = [
        {
            "id": "subject-spectral",
            "kind": "spectral",
            "scope": "subject",
            "path": "observations/subject-spectral.json",
        }
    ]

    request = load_evaluation_request(
        _write_request(tmp_path / "request.yaml", payload)
    )

    assert len(request.observations) == 1
    assert request.observations[0].path == observation
    assert request.observations[0].scope == "subject"


def test_request_rejects_duplicate_or_prepared_observation_entries(
    tmp_path: Path,
) -> None:
    _materialize_run_inputs(tmp_path)
    observation = tmp_path / "observation.json"
    observation.write_text("{}\n", encoding="utf-8")
    entry = {
        "id": "same",
        "kind": "variance",
        "scope": "comparison",
        "path": "observation.json",
    }
    payload = _request_payload()
    payload["observations"] = [entry, dict(entry)]
    with pytest.raises(EvaluationRequestError, match="duplicate observation id"):
        load_evaluation_request(_write_request(tmp_path / "duplicate.yaml", payload))

    payload["observations"] = [
        {
            "id": "same",
            "kind": "variance",
            "scope": "comparison",
            "payload_digest": "sha256:" + "a" * 64,
        }
    ]
    with pytest.raises(EvaluationRequestError, match="authored observation with path"):
        load_evaluation_request(_write_request(tmp_path / "prepared.yaml", payload))


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unavailable")
def test_request_rejects_observation_payload_symlink_escape(tmp_path: Path) -> None:
    request_root = tmp_path / "request"
    request_root.mkdir()
    _materialize_run_inputs(request_root)
    outside = tmp_path / "outside-observation.json"
    outside.write_text('{"status":"observation"}\n', encoding="utf-8")
    observations = request_root / "observations"
    observations.mkdir()
    (observations / "subject-variance.json").symlink_to(outside)
    payload = _request_payload()
    payload["observations"] = [
        {
            "id": "subject-variance",
            "kind": "variance",
            "scope": "subject",
            "path": "observations/subject-variance.json",
        }
    ]

    with pytest.raises(EvaluationRequestError, match="symlink"):
        load_evaluation_request(_write_request(request_root / "request.yaml", payload))


def test_load_import_request_requires_all_authenticated_replay_inputs(
    tmp_path: Path,
) -> None:
    request = load_evaluation_request(_valid_request(tmp_path, mode="import"))

    assert request.execution.mode == "import"
    assert request.execution.records == tmp_path / "imports/paired-records.json"
    assert request.execution.schedule == tmp_path / "imports/schedule.json"
    assert request.execution.baseline is not None
    assert request.execution.baseline.identity.name == "model-artifact.identity.json"
    assert request.execution.subject is not None
    assert request.execution.subject.receipt.name == "runtime-provider.receipt.json"
    assert request.comparison.baseline.artifact.path is None
    assert request.comparison.baseline.artifact.model_id == "org/baseline"
    assert request.comparison.baseline.artifact.locator is not None
    assert request.comparison.dataset == tmp_path / "datasets/acceptance.jsonl"


def test_run_requires_pinned_local_dataset_object(tmp_path: Path) -> None:
    payload, comparison = _run_comparison(tmp_path)
    comparison["dataset"] = "datasets/acceptance.jsonl"

    with pytest.raises(EvaluationRequestError, match="pinned local dataset object"):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


def test_import_requires_canonical_schedule_reference(tmp_path: Path) -> None:
    _materialize_run_inputs(tmp_path)
    _materialize_import_inputs(tmp_path)
    payload = _request_payload(mode="import")
    comparison = payload["comparison"]
    assert isinstance(comparison, dict)
    comparison["dataset"] = {
        "path": "datasets/acceptance.jsonl",
        "sha256": hashlib.sha256(b"{}\n").hexdigest(),
        "format": "jsonl",
        "name": "acceptance",
        "split": "validation",
        "input_field": "prompt",
        "expected_output_field": "expected",
    }

    with pytest.raises(EvaluationRequestError, match="canonical schedule"):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


def test_import_does_not_require_source_model_bytes(tmp_path: Path) -> None:
    _materialize_run_inputs(tmp_path)
    _materialize_import_inputs(tmp_path)
    payload = _request_payload(mode="import")
    comparison = payload["comparison"]
    assert isinstance(comparison, dict)
    for side_name in ("baseline", "subject"):
        side = comparison[side_name]
        assert isinstance(side, dict)
        artifact = side["artifact"]
        assert isinstance(artifact, dict)
        del artifact["path"]
    (tmp_path / "models/baseline").rmdir()
    (tmp_path / "models/subject").rmdir()
    (tmp_path / "models").rmdir()

    request = load_evaluation_request(
        _write_request(tmp_path / "request.yaml", payload)
    )

    assert request.execution.mode == "import"
    assert request.comparison.baseline.artifact.path is None
    assert request.comparison.subject.artifact.path is None


def test_run_requires_real_local_artifact_bytes(tmp_path: Path) -> None:
    request_path = _valid_request(tmp_path)
    (tmp_path / "models/subject").rmdir()

    with pytest.raises(EvaluationRequestError, match="subject.artifact.path"):
        load_evaluation_request(request_path)


def test_run_requires_artifact_path_field(tmp_path: Path) -> None:
    payload, comparison = _run_comparison(tmp_path)
    baseline = comparison["baseline"]
    assert isinstance(baseline, dict)
    artifact = baseline["artifact"]
    assert isinstance(artifact, dict)
    del artifact["path"]

    with pytest.raises(EvaluationRequestError, match="artifact.path is required"):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


def test_artifact_requires_stable_locator_metadata(tmp_path: Path) -> None:
    payload, comparison = _run_comparison(tmp_path)
    subject = comparison["subject"]
    assert isinstance(subject, dict)
    artifact = subject["artifact"]
    assert isinstance(artifact, dict)
    del artifact["locator"]

    with pytest.raises(EvaluationRequestError, match="locator"):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


@pytest.mark.parametrize(
    "missing",
    ["records", "schedule", "baseline", "subject"],
)
def test_import_rejects_missing_replay_anchor(tmp_path: Path, missing: str) -> None:
    _materialize_run_inputs(tmp_path)
    _materialize_import_inputs(tmp_path)
    payload = _request_payload(mode="import")
    execution = payload["execution"]
    assert isinstance(execution, dict)
    del execution[missing]

    with pytest.raises(EvaluationRequestError, match=missing):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


@pytest.mark.parametrize("side", ["baseline", "subject"])
@pytest.mark.parametrize(
    "missing",
    [
        "identity",
        "receipt",
        "observation",
        "run_report",
        "runtime_manifest",
        "runtime_config",
    ],
)
def test_import_side_rejects_missing_provider_evidence_reference(
    tmp_path: Path, side: str, missing: str
) -> None:
    _materialize_run_inputs(tmp_path)
    _materialize_import_inputs(tmp_path)
    payload = _request_payload(mode="import")
    execution = payload["execution"]
    assert isinstance(execution, dict)
    side_payload = execution[side]
    assert isinstance(side_payload, dict)
    del side_payload[missing]

    with pytest.raises(EvaluationRequestError, match=missing):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


def test_run_rejects_import_only_fields(tmp_path: Path) -> None:
    _materialize_run_inputs(tmp_path)
    payload = _request_payload()
    execution = payload["execution"]
    assert isinstance(execution, dict)
    execution["records"] = "imports/paired-records.json"

    with pytest.raises(EvaluationRequestError, match="records"):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


@pytest.fixture
def captured_root(tmp_path: Path) -> Path:
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs/run.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "inputs/subject.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "policy.json").write_text("{}\n", encoding="utf-8")
    return tmp_path


def test_captured_request_dispatches_without_provider_resolution(
    captured_root: Path,
) -> None:

    request = load_evaluation_request(
        _write_request(captured_root / "request.yaml", _captured_payload())
    )

    assert isinstance(request, CapturedEvaluationRequest)
    assert request.execution_mode == "captured"
    assert request.baseline.path == captured_root / "inputs/run.json"
    assert request.subject.path == captured_root / "inputs/subject.json"
    assert request.policy == captured_root / "policy.json"
    assert request.evidence == captured_root / "artifacts/evidence"


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("execution", "mode"), "run"),
        (("execution", "unknown"), True),
        (("comparison", "baseline", "unknown"), True),
    ],
)
def test_captured_request_rejects_unknown_modes_and_fields(
    captured_root: Path, path: tuple[str, ...], value: object
) -> None:
    payload = _captured_payload()
    cursor: object = payload
    for key in path[:-1]:
        assert isinstance(cursor, dict)
        cursor = cursor[key]
    assert isinstance(cursor, dict)
    cursor[path[-1]] = value

    with pytest.raises(EvaluationRequestError, match="does not match"):
        load_evaluation_request(_write_request(captured_root / "request.yaml", payload))


@pytest.mark.parametrize(
    "reference", ["../outside.json", "/outside.json", "inputs/../outside.json"]
)
def test_captured_request_rejects_paths_that_escape_request_root(
    captured_root: Path, reference: str
) -> None:
    payload = _captured_payload()
    comparison = payload["comparison"]
    assert isinstance(comparison, dict)
    baseline = comparison["baseline"]
    assert isinstance(baseline, dict)
    baseline["path"] = reference

    with pytest.raises(EvaluationRequestError):
        load_evaluation_request(_write_request(captured_root / "request.yaml", payload))


@pytest.mark.parametrize("mode", ["run", "import"])
def test_native_judge_selects_text_collection_and_confined_workspace(tmp_path, mode):
    request_path = _valid_request(tmp_path, mode=mode)
    payload = yaml.safe_load(request_path.read_text())
    payload["comparison"].update(
        metric="judge",
        judge={"workspace": "judge-workspace", "signer_identity": "release"},
    )
    _write_request(request_path, payload)
    request = load_evaluation_request(request_path)
    assert request.comparison.metric == "judge"
    assert request.comparison.collection_metric == "exact_match"
    assert request.comparison.judge.workspace == tmp_path / "judge-workspace"
    assert request.comparison.judge.signer_identity == "release"
    (tmp_path / "judge-workspace").mkdir(mode=0o700)
    assert (
        load_evaluation_request(request_path).comparison.judge
        == request.comparison.judge
    )


@pytest.mark.parametrize(
    ("metric", "judge"),
    [
        ("judge", None),
        ("exact_match", {"workspace": "judge-workspace", "signer_identity": "release"}),
        ("judge", {"workspace": "../escape", "signer_identity": "release"}),
        ("judge", {"workspace": "judge-workspace", "signer_identity": ""}),
        (
            "judge",
            {
                "workspace": "judge-workspace",
                "signer_identity": "release",
                "api_key": "forbidden",
            },
        ),
    ],
)
def test_native_judge_configuration_is_closed_and_required(tmp_path, metric, judge):
    request_path = _valid_request(tmp_path)
    payload = yaml.safe_load(request_path.read_text())
    payload["comparison"]["metric"] = metric
    if judge is not None:
        payload["comparison"]["judge"] = judge
    _write_request(request_path, payload)
    with pytest.raises(EvaluationRequestError):
        load_evaluation_request(request_path)


@pytest.mark.parametrize(
    "workspace", ["artifacts/evidence", "artifacts", "artifacts/evidence/work"]
)
def test_native_judge_workspace_and_evidence_must_not_overlap(tmp_path, workspace):
    request_path = _valid_request(tmp_path)
    payload = yaml.safe_load(request_path.read_text())
    payload["comparison"].update(
        metric="judge", judge={"workspace": workspace, "signer_identity": "release"}
    )
    _write_request(request_path, payload)
    with pytest.raises(EvaluationRequestError, match="overlap"):
        load_evaluation_request(request_path)


@pytest.mark.parametrize("kind", ["symlink", "file"])
def test_native_judge_workspace_rejects_unsafe_existing_destination(tmp_path, kind):
    request_path = _valid_request(tmp_path)
    payload = yaml.safe_load(request_path.read_text())
    payload["comparison"].update(
        metric="judge",
        judge={"workspace": "judge-workspace", "signer_identity": "release"},
    )
    _write_request(request_path, payload)
    workspace = tmp_path / "judge-workspace"
    if kind == "symlink":
        workspace.symlink_to(tmp_path / "models", target_is_directory=True)
    else:
        workspace.write_bytes(b"not a directory")
    with pytest.raises(EvaluationRequestError, match="symlink|directory"):
        load_evaluation_request(request_path)


@pytest.mark.parametrize(
    "workspace", ["models/baseline", "models/baseline/judge", "models"]
)
def test_judge_workspace_cannot_modify_authenticated_model_inputs(tmp_path, workspace):
    request_path = _valid_request(tmp_path)
    payload = yaml.safe_load(request_path.read_text())
    baseline_path = payload["comparison"]["baseline"]["artifact"]["path"]
    workspace = workspace.replace("models/baseline", baseline_path)
    if workspace == "models":
        workspace = str(Path(baseline_path).parent)
    payload["comparison"].update(
        metric="judge", judge={"workspace": workspace, "signer_identity": "release"}
    )
    _write_request(request_path, payload)
    with pytest.raises(EvaluationRequestError, match="overlap.*artifact"):
        load_evaluation_request(request_path)
    assert not (tmp_path / workspace / ".evaluation.lock").exists()


def test_judge_workspace_cannot_contain_policy_dataset_or_request(tmp_path):
    request_path = _valid_request(tmp_path)
    payload = yaml.safe_load(request_path.read_text())
    policy = Path(payload["comparison"]["policy"])
    payload["comparison"].update(
        metric="judge",
        judge={"workspace": str(policy.parent), "signer_identity": "release"},
    )
    _write_request(request_path, payload)
    with pytest.raises(EvaluationRequestError, match="contain request inputs"):
        load_evaluation_request(request_path)


def test_native_judge_signer_has_same_closed_identity_as_its_envelope(tmp_path):
    request_path = _valid_request(tmp_path)
    payload = yaml.safe_load(request_path.read_text())
    payload["comparison"].update(
        metric="judge",
        judge={"workspace": "judge-work", "signer_identity": "release/team:judge"},
    )
    _write_request(request_path, payload)
    assert (
        load_evaluation_request(request_path).comparison.judge.signer_identity
        == "release/team:judge"
    )
    payload["comparison"]["judge"]["signer_identity"] = "release\n"
    _write_request(request_path, payload)
    with pytest.raises(EvaluationRequestError):
        load_evaluation_request(request_path)
