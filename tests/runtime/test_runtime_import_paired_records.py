from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from pathlib import Path

import pytest

from invarlock.runtime_import_authoring import (
    RuntimeImportAuthoringError,
    RuntimeImportSideEvidence,
    write_runtime_import_paired_records,
)
from tests.runtime._support_imports import (
    _artifact,
    _schedule,
    _write_side,
)


def _write_pair(
    tmp_path: Path,
    *,
    subject_outputs: tuple[str, str] = ("A", "B"),
    artifact_markers: tuple[str, str] = ("1", "6"),
) -> tuple[RuntimeImportSideEvidence, RuntimeImportSideEvidence]:
    baseline_marker, subject_marker = artifact_markers
    baseline = _write_side(
        tmp_path / "baseline",
        role="baseline",
        artifact=_artifact("baseline.gguf", baseline_marker),
        outputs=("A", "B"),
        image_marker="a",
    )
    subject = _write_side(
        tmp_path / "subject",
        role="subject",
        artifact=_artifact("subject.gguf", subject_marker),
        outputs=subject_outputs,
        image_marker="b",
    )
    return baseline, subject


def test_paired_records_are_rederived_from_verified_side_evidence(
    tmp_path: Path,
) -> None:
    baseline, subject = _write_pair(tmp_path, subject_outputs=("A", "wrong"))

    paired = write_runtime_import_paired_records(
        tmp_path / "paired-records.json",
        schedule=_schedule(),
        metric="exact_match",
        baseline=baseline,
        subject=subject,
    )

    assert paired.payload["metric"] == "exact_match"
    records = paired.payload["records"]
    assert isinstance(records, list)
    assert [record["baseline"]["score"] for record in records] == [1.0, 1.0]
    assert [record["subject"]["score"] for record in records] == [1.0, 0.0]
    assert hashlib.sha256(paired.path.read_bytes()).hexdigest() == paired.sha256


def test_paired_records_reject_metric_outside_receipt_capabilities(
    tmp_path: Path,
) -> None:
    baseline, subject = _write_pair(tmp_path)

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="does not declare metric 'normalized_nll_per_utf8_byte'",
    ):
        write_runtime_import_paired_records(
            tmp_path / "paired-records.json",
            schedule=_schedule(),
            metric="normalized_nll_per_utf8_byte",
            baseline=baseline,
            subject=subject,
        )


def test_paired_records_publish_only_after_complete_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline, subject = _write_pair(tmp_path)
    destination = tmp_path / "paired-records.json"

    def interrupt_before_publish(*_args, **_kwargs) -> None:
        assert not destination.exists()
        raise OSError("simulated publication interruption")

    monkeypatch.setattr(
        "invarlock.filesystem.atomic_file._rename_no_replace", interrupt_before_publish
    )

    with pytest.raises(RuntimeImportAuthoringError, match="new and writable"):
        write_runtime_import_paired_records(
            destination,
            schedule=_schedule(),
            metric="exact_match",
            baseline=baseline,
            subject=subject,
        )

    assert not destination.exists()
    assert not list(tmp_path.glob(".invarlock-write-*"))


def test_paired_records_reject_swapped_side_roles(tmp_path: Path) -> None:
    baseline, subject = _write_pair(tmp_path)

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="require baseline and subject side roles",
    ):
        write_runtime_import_paired_records(
            tmp_path / "paired.json",
            schedule=_schedule(),
            metric="exact_match",
            baseline=replace(baseline, role="subject"),
            subject=replace(subject, role="baseline"),
        )


def test_paired_records_reject_sides_from_another_schedule(tmp_path: Path) -> None:
    baseline, subject = _write_pair(tmp_path)

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="paired records are invalid",
    ):
        write_runtime_import_paired_records(
            tmp_path / "paired.json",
            schedule=_schedule(("different", "B")),
            metric="exact_match",
            baseline=baseline,
            subject=subject,
        )


@pytest.mark.parametrize(
    "destination_kind", ["unnamed", "missing_parent", "file_parent"]
)
def test_paired_records_reject_unsafe_destinations(
    tmp_path: Path,
    destination_kind: str,
) -> None:
    baseline, subject = _write_pair(tmp_path)
    if destination_kind == "unnamed":
        destination = Path()
        message = "destination must name a file"
    elif destination_kind == "missing_parent":
        destination = tmp_path / "missing" / "paired.json"
        message = "destination parent must exist"
    else:
        parent = tmp_path / "not-a-directory"
        parent.write_text("occupied\n", encoding="utf-8")
        destination = parent / "paired.json"
        message = "destination parent must exist"

    with pytest.raises(RuntimeImportAuthoringError, match=message):
        write_runtime_import_paired_records(
            destination,
            schedule=_schedule(),
            metric="exact_match",
            baseline=baseline,
            subject=subject,
        )


def test_paired_records_no_clobber_preserves_existing_evidence(tmp_path: Path) -> None:
    baseline, subject = _write_pair(tmp_path)
    destination = tmp_path / "paired.json"
    destination.write_text('{"owner":"existing"}\n', encoding="utf-8")

    with pytest.raises(RuntimeImportAuthoringError, match="new and writable"):
        write_runtime_import_paired_records(
            destination,
            schedule=_schedule(),
            metric="exact_match",
            baseline=baseline,
            subject=subject,
        )

    assert destination.read_text(encoding="utf-8") == '{"owner":"existing"}\n'


def test_paired_records_cleanup_failure_preserves_success_and_closes_descriptors(
    tmp_path, monkeypatch
):
    baseline, subject = _write_pair(tmp_path, artifact_markers=("a", "b"))
    original_open = os.open
    opened = []

    def open_parent(path, *args, **kwargs):
        descriptor = original_open(path, *args, **kwargs)
        opened.append(descriptor)
        return descriptor

    def fail_cleanup(*args, **kwargs):
        raise PermissionError("staging cleanup denied")

    monkeypatch.setattr(os, "open", open_parent)
    monkeypatch.setattr(os, "rmdir", fail_cleanup)
    paired = write_runtime_import_paired_records(
        tmp_path / "paired.json",
        schedule=_schedule(),
        metric="exact_match",
        baseline=baseline,
        subject=subject,
    )
    assert hashlib.sha256(paired.path.read_bytes()).hexdigest() == paired.sha256
    assert len(list(tmp_path.glob(".invarlock-write-*"))) == 1
    assert opened
    for descriptor in opened:
        with pytest.raises(OSError):
            os.fstat(descriptor)


@pytest.mark.parametrize("change", ["contents", "replacement"])
def test_paired_records_detect_post_rename_change_without_deleting_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    from invarlock.filesystem import atomic_file

    baseline, subject = _write_pair(tmp_path)
    destination = tmp_path / "paired.json"
    original_rename = atomic_file._rename_no_replace

    def rename_then_tamper(**kwargs) -> int:
        result = original_rename(**kwargs)
        assert result == 0
        if change == "replacement":
            destination.unlink()
        destination.write_text("{}\n", encoding="utf-8")
        return result

    monkeypatch.setattr(atomic_file, "_rename_no_replace", rename_then_tamper)

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="paired-record destination must be new and writable",
    ):
        write_runtime_import_paired_records(
            destination,
            schedule=_schedule(),
            metric="exact_match",
            baseline=baseline,
            subject=subject,
        )

    assert destination.read_bytes() == b"{}\n"


def test_paired_records_preserve_destination_created_at_publication_instant(
    tmp_path, monkeypatch
):
    from invarlock.filesystem import atomic_file

    baseline, subject = _write_pair(tmp_path, artifact_markers=("a", "b"))
    destination = tmp_path / "paired.json"
    original_rename = atomic_file._rename_no_replace

    def race_then_rename(**kwargs):
        destination.write_bytes(b"concurrent output")
        return original_rename(**kwargs)

    monkeypatch.setattr(atomic_file, "_rename_no_replace", race_then_rename)
    with pytest.raises(RuntimeImportAuthoringError, match="new and writable"):
        write_runtime_import_paired_records(
            destination,
            schedule=_schedule(),
            metric="exact_match",
            baseline=baseline,
            subject=subject,
        )
    assert destination.read_bytes() == b"concurrent output"
    assert not list(tmp_path.glob(".invarlock-write-*"))
