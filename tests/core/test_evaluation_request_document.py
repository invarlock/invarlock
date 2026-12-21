"""YAML syntax, schema limits and path confinement for evaluation requests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

import invarlock.core.evaluation_request as evaluation_request
from invarlock.core.evaluation_request import (
    EvaluationRequestError,
    load_evaluation_request,
)
from invarlock.core.schedule_preparation import LocalDatasetRequest
from tests.core._support_requests import (
    _captured_payload,
    _materialize_run_inputs,
    _request_payload,
    _run_comparison,
    _runtime,
    _valid_request,
    _write_request,
)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ("base: &base {value: 1}\nitem: {<<: *base}\n", "merge keys"),
        ("{1: value}\n", "non-empty strings"),
        ("flag: TRUE\n", "lowercase true or false"),
        ("count: 01\n", "canonical JSON syntax"),
        ("ratio: .inf\n", "finite JSON syntax"),
        ("ratio: 1.0e+999\n", "must be finite"),
        ("value: Null\n", "lowercase null"),
    ],
)
def test_strict_request_yaml_rejects_ambiguous_scalar_and_merge_syntax(
    payload: str,
    message: str,
) -> None:
    """YAML conveniences must not create alternate request interpretations."""

    with pytest.raises(EvaluationRequestError, match=message):
        yaml.load(payload, Loader=evaluation_request._StrictRequestYamlLoader)


def test_strict_request_yaml_preserves_canonical_json_scalar_semantics() -> None:
    """Accepted scalars must retain their JSON value and type."""

    loaded = yaml.load(
        "enabled: true\ncount: -2\nratio: 1.25\nvalue: null\n",
        Loader=evaluation_request._StrictRequestYamlLoader,
    )

    assert loaded == {
        "enabled": True,
        "count": -2,
        "ratio": 1.25,
        "value": None,
    }


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("unexpected",), True),
        (("comparison", "unexpected"), True),
        (("comparison", "baseline", "unexpected"), True),
        (("comparison", "subject", "runtime", "unexpected"), True),
        (("execution", "unexpected"), True),
        (("output", "unexpected"), True),
    ],
)
def test_request_rejects_unknown_contract_fields(
    tmp_path: Path, path: tuple[str, ...], value: object
) -> None:
    _materialize_run_inputs(tmp_path)
    payload = _request_payload()
    cursor: dict[str, object] = payload
    for component in path[:-1]:
        child = cursor[component]
        assert isinstance(child, dict)
        cursor = child
    cursor[path[-1]] = value

    with pytest.raises(
        EvaluationRequestError, match="unexpected|Additional properties"
    ):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


@pytest.mark.parametrize(
    "document, expected",
    [
        (
            """\
format_version: invarlock/evaluation-request-v1
format_version: invarlock/evaluation-request-v1
""",
            "duplicate key",
        ),
        ("shared: &shared value\ncopy: *shared\n", "aliases and anchors"),
        ("comparison: !include other.yaml\n", "explicit tags"),
        ("include: other.yaml\n", "include directives"),
    ],
)
def test_request_rejects_ambiguous_or_composed_yaml(
    tmp_path: Path, document: str, expected: str
) -> None:
    path = tmp_path / "request.yaml"
    path.write_text(document, encoding="utf-8")

    with pytest.raises(EvaluationRequestError, match=expected):
        load_evaluation_request(path)


def test_request_rejects_more_than_ten_thousand_yaml_nodes(tmp_path: Path) -> None:
    payload = _request_payload()
    comparison = payload["comparison"]
    assert isinstance(comparison, dict)
    runtime = _runtime(comparison, "baseline")
    runtime["settings"] = {f"setting_{index}": index for index in range(10_001)}

    with pytest.raises(EvaluationRequestError, match="10,000-node"):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


def test_request_rejects_more_than_64_levels_of_nesting(tmp_path: Path) -> None:
    path = tmp_path / "request.yaml"
    path.write_text("[" * 65 + "null" + "]" * 65, encoding="utf-8")

    with pytest.raises(EvaluationRequestError, match="64-level"):
        load_evaluation_request(path)


def test_request_rejects_files_over_one_mibibyte(tmp_path: Path) -> None:
    path = tmp_path / "request.yaml"
    path.write_bytes(b"#" + b"x" * (1024 * 1024))

    with pytest.raises(EvaluationRequestError, match="1048576-byte size limit"):
        load_evaluation_request(path)


@pytest.mark.parametrize("reference", ["/absolute", "safe/../escape"])
def test_reference_parser_rejects_unsafe_paths_at_owned_boundary(
    reference: str,
) -> None:
    """Root confinement must hold even when schema validation is bypassed."""

    with pytest.raises(EvaluationRequestError, match="safe relative reference"):
        evaluation_request._reference_parts(reference, label="artifact")


def test_existing_file_reference_rejects_directory_at_owned_boundary(
    tmp_path: Path,
) -> None:
    """The descriptor-based resolver must enforce the requested file type."""

    (tmp_path / "directory").mkdir()

    with pytest.raises(EvaluationRequestError, match="regular file"):
        evaluation_request._resolve_existing_reference(
            tmp_path,
            "directory",
            label="policy",
            expected="file",
        )


def test_output_reference_accepts_missing_leaf_below_existing_ancestors(
    tmp_path: Path,
) -> None:
    """A safe nested destination remains creatable after descriptor traversal."""

    (tmp_path / "artifacts" / "nested").mkdir(parents=True)

    resolved = evaluation_request._resolve_output_reference(
        tmp_path,
        "artifacts/nested/evidence",
        label="output.evidence",
    )

    assert resolved == tmp_path / "artifacts/nested/evidence"


def test_relative_references_are_anchored_to_request_not_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request_path = _valid_request(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    request = load_evaluation_request(request_path)

    assert isinstance(request.comparison.dataset, LocalDatasetRequest)
    assert request.comparison.dataset.path == tmp_path / "datasets/acceptance.jsonl"
    assert request.comparison.policy == tmp_path / "policy/acceptance.yaml"


@pytest.mark.parametrize(
    "reference",
    ["/tmp/model", "../outside", "file://outside", "C:\\outside", "./models/subject"],
)
def test_all_input_references_must_be_request_relative(
    tmp_path: Path, reference: str
) -> None:
    payload, comparison = _run_comparison(tmp_path)
    subject = comparison["subject"]
    assert isinstance(subject, dict)
    artifact = subject["artifact"]
    assert isinstance(artifact, dict)
    artifact["path"] = reference

    with pytest.raises(EvaluationRequestError, match="artifact.path"):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


@pytest.mark.parametrize(
    "reference", ["/tmp/evidence", "../evidence", "https://example.invalid/evidence"]
)
def test_output_reference_must_be_request_relative(
    tmp_path: Path, reference: str
) -> None:
    _materialize_run_inputs(tmp_path)
    payload = _request_payload()
    output = payload["output"]
    assert isinstance(output, dict)
    output["evidence"] = reference

    with pytest.raises(EvaluationRequestError, match="output.evidence"):
        load_evaluation_request(_write_request(tmp_path / "request.yaml", payload))


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unavailable")
def test_artifact_reference_rejects_symlink_escape(tmp_path: Path) -> None:
    request_root = tmp_path / "request-root"
    request_root.mkdir()
    _materialize_run_inputs(request_root)
    outside = tmp_path / "outside-model"
    outside.mkdir()
    (request_root / "models/subject").rmdir()
    (request_root / "models/subject").symlink_to(outside, target_is_directory=True)

    with pytest.raises(EvaluationRequestError, match="symlink"):
        load_evaluation_request(
            _write_request(request_root / "request.yaml", _request_payload())
        )


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unavailable")
def test_output_reference_rejects_symlinked_existing_ancestor(tmp_path: Path) -> None:
    request_root = tmp_path / "request-root"
    request_root.mkdir()
    _materialize_run_inputs(request_root)
    outside = tmp_path / "outside-output"
    outside.mkdir()
    (request_root / "artifacts").symlink_to(outside, target_is_directory=True)

    with pytest.raises(EvaluationRequestError, match="symlink"):
        load_evaluation_request(
            _write_request(request_root / "request.yaml", _request_payload())
        )


def test_output_destination_must_not_exist(tmp_path: Path) -> None:
    request_path = _valid_request(tmp_path)
    (tmp_path / "artifacts/evidence").mkdir(parents=True)

    with pytest.raises(EvaluationRequestError, match="already exists"):
        load_evaluation_request(request_path)


@pytest.mark.parametrize("captured", [False, True], ids=["run", "captured"])
@pytest.mark.parametrize(
    "replace_invalid", [False, True], ids=["invalid-override", "invalid-original"]
)
def test_schema_checks_authored_and_overridden_output_paths(
    tmp_path, captured, replace_invalid
):
    payload = _captured_payload() if captured else _request_payload()
    oversized = "x" * 5000
    payload["output"] = {"evidence": oversized if replace_invalid else "result"}
    override = tmp_path / ("result" if replace_invalid else oversized)
    path = _write_request(tmp_path / "request.yaml", payload)
    with pytest.raises(EvaluationRequestError, match="does not match") as caught:
        load_evaluation_request(path, output=override)
    message = str(caught.value)
    assert "output.evidence" in message
    assert len(message) <= 2400
