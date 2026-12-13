from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import invarlock.evaluator_qualification as qualification
from invarlock.evaluator_qualification import (
    EvaluatorQualificationError,
    qualify_evaluator_export,
)
from invarlock.filesystem import atomic_file
from tests.core.test_evaluator_qualification import (
    _digest_text,
    _write_json,
    qualification_fixture,
)


def _load(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _qualify(paths: tuple[Path, Path, Path, Path]):
    profile, schedule, export, raw = paths
    return qualify_evaluator_export(
        profile_path=profile,
        schedule_path=schedule,
        export_path=export,
        raw_output_path=raw,
    )


def test_raw_upstream_output_tamper_fails_closed(tmp_path: Path) -> None:
    paths = qualification_fixture(tmp_path)
    paths[3].write_bytes(b'{"native_results":[1,1]}\n')

    with pytest.raises(
        EvaluatorQualificationError,
        match="raw upstream output digest does not match",
    ):
        _qualify(paths)


def test_profile_and_package_provenance_mismatch_fails_closed(tmp_path: Path) -> None:
    paths = qualification_fixture(tmp_path)
    export = _load(paths[2])
    upstream = export["upstream"]
    assert isinstance(upstream, dict)
    upstream["version"] = "4.2.1"
    _write_json(paths[2], export)

    with pytest.raises(
        EvaluatorQualificationError,
        match="upstream package identity does not match",
    ):
        _qualify(paths)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("reverse", "record order and input identities"),
        ("duplicate", "non-unique elements"),
        ("output_digest", "output digest is invalid"),
        ("reported_score", "reported score does not match"),
        ("failed_status", "is not successful"),
    ],
)
def test_per_record_tampering_fails_closed(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    paths = qualification_fixture(tmp_path)
    export = _load(paths[2])
    records = export["records"]
    assert isinstance(records, list)
    assert all(isinstance(record, dict) for record in records)
    if mutation == "reverse":
        records.reverse()
    elif mutation == "duplicate":
        records[1] = dict(records[0])
    elif mutation == "output_digest":
        records[0]["output_sha256"] = _digest_text("tampered")
    elif mutation == "reported_score":
        records[0]["reported_score"] = 0.0
    elif mutation == "failed_status":
        records[0]["status"] = "error"
    _write_json(paths[2], export)

    with pytest.raises(EvaluatorQualificationError, match=message):
        _qualify(paths)


def test_aggregate_only_export_cannot_use_verdict_profile(tmp_path: Path) -> None:
    paths = qualification_fixture(tmp_path)
    export = _load(paths[2])
    export["records"] = []
    export["summary"] = {
        "kind": "aggregate_metrics",
        "sha256": export["bindings"]["raw_output_sha256"],
    }
    _write_json(paths[2], export)

    with pytest.raises(
        EvaluatorQualificationError,
        match="must not substitute an aggregate summary",
    ):
        _qualify(paths)


def test_unknown_contract_and_noncanonical_json_fail_closed(tmp_path: Path) -> None:
    paths = qualification_fixture(tmp_path)
    profile = _load(paths[0])
    profile["format"] = "invarlock/evaluator-profile-v999"
    _write_json(paths[0], profile)
    with pytest.raises(EvaluatorQualificationError, match="profile is invalid"):
        _qualify(paths)

    paths = qualification_fixture(tmp_path / "second")
    value = _load(paths[1])
    paths[1].write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(EvaluatorQualificationError, match="canonical JSON"):
        _qualify(paths)


@pytest.mark.parametrize(
    ("function", "value", "message"),
    [
        (qualification._object, [], "must be an object"),
        (qualification._objects, [None], "must be an array of objects"),
        (qualification._string, 1, "must be a string"),
        (qualification._number, True, "must be a number"),
        pytest.param(
            qualification._number, 10**400, "must be a number", id="oversized-score"
        ),
    ],
)
def test_internal_type_guards_fail_closed(
    function,
    value: object,
    message: str,
) -> None:
    with pytest.raises(EvaluatorQualificationError, match=message):
        function(value, field="test")


def test_non_object_profile_and_missing_raw_output_fail_closed(tmp_path: Path) -> None:
    paths = qualification_fixture(tmp_path)
    paths[0].write_bytes(b"[]\n")
    with pytest.raises(EvaluatorQualificationError, match="must be a JSON object"):
        _qualify(paths)

    paths = qualification_fixture(tmp_path / "missing-raw")
    paths[3].unlink()
    with pytest.raises(EvaluatorQualificationError, match="is unavailable"):
        _qualify(paths)


def test_profile_id_mismatch_fails_closed(tmp_path: Path) -> None:
    paths = qualification_fixture(tmp_path)
    export = _load(paths[2])
    export["profile_id"] = "different-profile"
    _write_json(paths[2], export)

    with pytest.raises(
        EvaluatorQualificationError,
        match="export profile_id does not match profile",
    ):
        _qualify(paths)


@pytest.mark.parametrize(
    "summary", [None, {"kind": "judge_scores", "sha256": "sha256:" + "0" * 64}]
)
def test_observation_summary_must_exist_and_bind_raw_output(
    tmp_path: Path,
    summary: object,
) -> None:
    paths = qualification_fixture(tmp_path, mode="observation_only")
    export = _load(paths[2])
    export["summary"] = summary
    _write_json(paths[2], export)

    message = (
        "must bind one upstream summary"
        if summary is None
        else "summary digest does not match"
    )
    with pytest.raises(EvaluatorQualificationError, match=message):
        _qualify(paths)


def test_result_write_refuses_to_replace_existing_file(tmp_path: Path) -> None:
    result = _qualify(qualification_fixture(tmp_path / "inputs"))
    destination = tmp_path / "result.json"
    result.write(destination)

    with pytest.raises(EvaluatorQualificationError, match="already exists"):
        result.write(destination)


def test_result_write_closes_descriptor_when_stream_creation_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    result = _qualify(qualification_fixture(tmp_path / "inputs"))
    real_open = atomic_file.os.open
    opened: list[int] = []

    def _tracked_open(path, flags, *args, **kwargs):
        descriptor = real_open(path, flags, *args, **kwargs)
        if path == "payload":
            opened.append(descriptor)
        return descriptor

    def _fail_fdopen(_descriptor: int, _mode: str, **_kwargs):
        raise RuntimeError("injected stream construction failure")

    monkeypatch.setattr(atomic_file.os, "open", _tracked_open)
    monkeypatch.setattr(atomic_file.os, "fdopen", _fail_fdopen)

    with pytest.raises(RuntimeError, match="stream construction"):
        result.write(tmp_path / "result.json")

    assert len(opened) == 1
    with pytest.raises(OSError):
        os.fstat(opened[0])
    assert sorted(path.name for path in tmp_path.iterdir()) == ["inputs"]


def test_core_qualification_module_has_no_evaluator_name_dispatch() -> None:
    module_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "invarlock"
        / "evaluator_qualification.py"
    )
    source = module_path.read_text(encoding="utf-8").lower()

    for evaluator_name in (
        "deepeval",
        "garak",
        "giskard",
        "inspect-ai",
        "lm-evaluation-harness",
        "promptfoo",
        "ragas",
    ):
        assert evaluator_name not in source
