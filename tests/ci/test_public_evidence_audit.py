"""Audit public evidence indexes, artifact locations and published bytes."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.ci._support_public_evidence import (
    DIGEST,
    _canonical_json_bytes,
    _load,
    _write_external_publication,
    _write_index,
    _write_local_publication,
)


def test_empty_public_evidence_is_an_explicit_valid_state(tmp_path: Path) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    _write_index(root)

    assert module.check_public_evidence(root) == []


def test_empty_public_evidence_requires_the_not_created_label(tmp_path: Path) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    _write_index(root, status="available", status_label="Available")

    errors = module.check_public_evidence(root)

    assert any("Evidence not yet created" in error for error in errors)


def test_public_evidence_rejects_obsolete_and_private_markers(tmp_path: Path) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    _write_index(root)
    index = root / "evidence_index.json"
    payload = json.loads(index.read_text(encoding="utf-8"))
    payload["note"] = "frozen-v1 at /root/private"
    index.write_text(json.dumps(payload), encoding="utf-8")

    errors = module.check_public_evidence(root)

    assert any("obsolete marker" in error for error in errors)
    assert any("private marker" in error for error in errors)


def test_output_text_that_resembles_a_drive_prefix_is_not_a_host_path(
    tmp_path: Path,
) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    _write_local_publication(module, root)
    index = root / "evidence_index.json"
    payload = json.loads(index.read_text(encoding="utf-8"))
    payload["entries"][0]["summary"] = "F:\n"
    index.write_text(json.dumps(payload), encoding="utf-8")

    assert module.check_public_evidence(root) == []


def test_windows_host_path_is_rejected_in_a_typed_artifact_path() -> None:
    module = _load()

    assert not module._safe_logical_path(
        "C:\\Users\\operator\\evidence.json",
        prefix="public_evidence/evidence/example/",
    )


def test_public_evidence_rejects_unindexed_surfaces(tmp_path: Path) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    _write_index(root)
    (root / "historical_failures.json").write_text("{}", encoding="utf-8")

    errors = module.check_public_evidence(root)

    assert errors == ["unexpected public evidence surfaces: historical_failures.json"]


def test_public_evidence_ignores_untracked_macos_directory_metadata(
    tmp_path: Path,
) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    _write_index(root)
    (root / ".DS_Store").write_bytes(b"local Finder state")
    evidence_root = root / "evidence"
    evidence_root.mkdir()
    (evidence_root / ".DS_Store").write_bytes(b"local Finder state")

    assert module.check_public_evidence(root) == []


@pytest.mark.parametrize("entry_kind", ["directory", "symlink"])
def test_public_evidence_rejects_non_file_macos_metadata_surfaces(
    tmp_path: Path, entry_kind: str
) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    _write_index(root)
    metadata = root / ".DS_Store"
    if entry_kind == "directory":
        metadata.mkdir()
        (metadata / "unreviewed.txt").write_text("not evidence", encoding="utf-8")
    else:
        target = tmp_path / "unreviewed.txt"
        target.write_text("not evidence", encoding="utf-8")
        metadata.symlink_to(target)

    assert module.check_public_evidence(root) == [
        "unexpected public evidence surfaces: .DS_Store"
    ]


def test_external_entries_can_coexist_without_local_directories(tmp_path: Path) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    _write_external_publication(root)

    assert module.check_public_evidence(root) == []


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/evidence.tar.zst",
        "https://user:secret@example.com/evidence.tar.zst",
        "https://example.com/evidence.tar.zst?token=secret",
        "https://example.com/evidence.tar.zst#signed-token",
        "https:///evidence.tar.zst",
        "https://[invalid/evidence.tar.zst",
    ],
)
def test_external_entries_reject_unsafe_or_credential_bearing_urls(
    tmp_path: Path,
    url: str,
) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    _write_external_publication(root, pack_url=url, receipt_url=url)

    errors = module.check_public_evidence(root)

    assert any("credential-free HTTPS" in error for error in errors)


def test_local_artifact_summary_must_match_published_bytes(tmp_path: Path) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    _write_local_publication(module, root)
    index_path = root / "evidence_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    pack_summary = index["entries"][0]["artifacts"]["evidence_pack"]
    pack_summary["size_bytes"] += 1
    index["evidence_size_bytes"] += 1
    index_path.write_text(json.dumps(index), encoding="utf-8")

    errors = module.check_public_evidence(root)

    assert any("artifact summary does not match its bytes" in error for error in errors)


def test_local_metadata_fields_are_closed(tmp_path: Path) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    pack, _receipt = _write_local_publication(module, root)
    metadata_path = pack.parent / "evidence.meta.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["review_note"] = "undeclared metadata"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    errors = module.check_public_evidence(root)

    assert any("metadata fields are not closed" in error for error in errors)


def test_index_artifact_paths_must_remain_under_their_slug(tmp_path: Path) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    _write_local_publication(module, root)
    index_path = root / "evidence_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["entries"][0]["artifacts"]["evidence_pack"]["path"] = (
        "public_evidence/evidence/another-entry/evidence"
    )
    index_path.write_text(json.dumps(index), encoding="utf-8")

    errors = module.check_public_evidence(root)

    assert any("unsafe evidence_pack path" in error for error in errors)


@pytest.mark.parametrize(
    "value",
    [None, "/absolute/path", "public_evidence/evidence/demo/../secret", "wrong/root"],
)
def test_safe_logical_path_rejects_noncanonical_or_escaping_values(
    value: object,
) -> None:
    module = _load()

    assert not module._safe_logical_path(value, prefix="public_evidence/evidence/demo/")


def test_safe_external_url_rejects_non_text() -> None:
    module = _load()

    assert not module._safe_external_url(None)


def test_index_entry_rejects_non_object_and_invalid_slug(tmp_path: Path) -> None:
    module = _load()
    errors: list[str] = []

    module._check_index_entry(errors, [], tmp_path)
    module._check_index_entry(errors, {"slug": "bad/slug"}, tmp_path)

    assert "public evidence entry must be an object" in errors
    assert "public evidence entry slug is invalid" in errors


def test_index_entry_rejects_wrong_class_path_and_missing_artifacts(
    tmp_path: Path,
) -> None:
    module = _load()
    errors: list[str] = []
    entry = {
        "slug": "demo",
        "path": "elsewhere",
        "evidence_class": "historical",
        "artifacts": {},
    }

    module._check_index_entry(errors, entry, tmp_path / "public_evidence")

    assert any(
        "evidence_class must be signed_evidence_pack" in error for error in errors
    )
    assert any("entry path must be" in error for error in errors)
    assert any("missing evidence_pack" in error for error in errors)
    assert any("missing verification_receipt" in error for error in errors)


@pytest.mark.parametrize(
    ("summary", "message"),
    [
        (
            {
                "kind": "file",
                "path": "public_evidence/evidence/demo/receipt.json",
                "size_bytes": 1,
                "sha256": DIGEST,
                "undeclared": True,
            },
            "summary fields are not closed",
        ),
        (
            {
                "kind": "archive",
                "path": "public_evidence/evidence/demo/evidence",
                "size_bytes": 1,
            },
            "kind must be file or directory",
        ),
        (
            {
                "kind": "file",
                "path": "public_evidence/evidence/demo/receipt.json",
                "size_bytes": True,
                "sha256": DIGEST,
            },
            "artifact size is invalid",
        ),
        (
            {
                "kind": "file",
                "path": "public_evidence/evidence/demo/receipt.json",
                "size_bytes": 1,
                "sha256": "bad",
            },
            "artifact digest is invalid",
        ),
        (
            {
                "kind": "directory",
                "path": "public_evidence/evidence/demo/evidence",
                "size_bytes": 1,
                "file_count": -1,
                "control_hashes": {},
            },
            "artifact file count is invalid",
        ),
        (
            {
                "kind": "directory",
                "path": "public_evidence/evidence/demo/evidence",
                "size_bytes": 1,
                "file_count": 1,
                "control_hashes": {"unexpected.json": DIGEST},
            },
            "artifact control hashes are invalid",
        ),
    ],
)
def test_artifact_summary_rejects_invalid_shape_and_totals(
    tmp_path: Path,
    summary: dict[str, object],
    message: str,
) -> None:
    module = _load()
    errors: list[str] = []
    entry = {
        "slug": "demo",
        "artifacts": {"evidence_pack": summary},
    }

    module._check_artifact_summary(
        errors, entry, "evidence_pack", tmp_path / "public_evidence"
    )

    assert any(message in error for error in errors)


def test_artifact_summary_rejects_open_external_asset_and_carrier_conflict(
    tmp_path: Path,
) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    local = root / "evidence" / "demo" / "receipt.json"
    local.parent.mkdir(parents=True)
    local.write_text("{}\n", encoding="utf-8")
    summary = {
        "kind": "file",
        "path": "public_evidence/evidence/demo/receipt.json",
        "size_bytes": local.stat().st_size,
        "sha256": module._sha256_bytes(local.read_bytes()),
        "external_asset": {
            "url": "http://example.com/receipt.json",
            "sha256": "bad",
            "token": "secret",
        },
    }
    errors: list[str] = []

    module._check_artifact_summary(
        errors,
        {"slug": "demo", "artifacts": {"verification_receipt": summary}},
        "verification_receipt",
        root,
    )

    assert any("external asset fields are not closed" in error for error in errors)
    assert any("credential-free HTTPS" in error for error in errors)
    assert any("external asset digest is invalid" in error for error in errors)
    assert any("one publication carrier" in error for error in errors)


def test_artifact_summary_rejects_symlinked_local_carrier(tmp_path: Path) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    outside = tmp_path / "outside.json"
    outside.write_text("{}\n", encoding="utf-8")
    local = root / "evidence" / "demo" / "receipt.json"
    local.parent.mkdir(parents=True)
    local.symlink_to(outside)
    errors: list[str] = []

    module._check_artifact_summary(
        errors,
        {
            "slug": "demo",
            "artifacts": {
                "verification_receipt": {
                    "kind": "file",
                    "path": "public_evidence/evidence/demo/receipt.json",
                    "size_bytes": outside.stat().st_size,
                    "sha256": module._sha256_bytes(outside.read_bytes()),
                }
            },
        },
        "verification_receipt",
        root,
    )

    assert any("symlinks are not allowed" in error for error in errors)


def test_artifact_totals_ignore_open_or_untyped_entries() -> None:
    module = _load()

    assert module._artifact_totals(
        [
            None,
            {"artifacts": None},
            {"artifacts": {"invalid": None}},
            {
                "artifacts": {
                    "directory": {
                        "kind": "directory",
                        "file_count": 2,
                        "size_bytes": 30,
                    },
                    "file": {"kind": "file", "size_bytes": 10},
                    "bools": {
                        "kind": "directory",
                        "file_count": True,
                        "size_bytes": False,
                    },
                }
            },
        ]
    ) == (3, 40)


def test_local_entry_reports_pack_format_anchor_and_rendered_manifest_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    pack, _receipt = _write_local_publication(module, root)
    manifest_path = pack / "manifest.json"
    manifest_path.chmod(0o644)
    manifest = json.loads(manifest_path.read_bytes())
    manifest["format"] = "invarlock/evidence-pack-v99"
    manifest["inputs"]["baseline"]["material_digest"] = "sha256:" + "0" * 64
    manifest_path.write_bytes(_canonical_json_bytes(manifest))
    monkeypatch.setattr(
        module,
        "render_evidence",
        lambda _pack: SimpleNamespace(pack_manifest_digest="sha256:" + "9" * 64),
    )
    errors: list[str] = []

    module._check_local_entry(errors, root / "evidence/local")

    joined = "\n".join(errors)
    assert "only the canonical invarlock/evidence-pack-v1" in joined
    assert "baseline anchor does not bind the pack manifest" in joined
    assert "does not match the verified pack manifest" in joined


def test_local_entry_rejects_missing_pack_before_receipt_processing(
    tmp_path: Path,
) -> None:
    module = _load()
    entry = tmp_path / "evidence/local"
    entry.mkdir(parents=True)
    entry.joinpath("evidence.meta.json").write_text(
        json.dumps(
            {
                "format_version": "invarlock/public-evidence-meta-v1",
                "summary": "Missing pack",
                "artifact_paths": {
                    "evidence_pack": "evidence",
                    "verification_receipt": "verification.receipt.json",
                },
            }
        ),
        encoding="utf-8",
    )
    errors: list[str] = []

    module._check_local_entry(errors, entry)

    assert errors == [f"{entry / 'evidence'}: evidence pack is missing or unsafe"]


def test_local_tree_rejects_unindexed_directory_and_loose_file(tmp_path: Path) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    evidence_root = root / "evidence"
    (evidence_root / "orphan").mkdir(parents=True)
    (evidence_root / "loose.txt").write_text("unexpected\n", encoding="utf-8")
    errors: list[str] = []

    module._check_local_evidence_tree(errors, root, [])

    assert "every local evidence directory must appear in the index" in errors
    assert any("unexpected files" in error for error in errors)
    assert any("missing safe evidence.meta.json" in error for error in errors)


def test_public_evidence_reports_missing_root_readme_and_index(tmp_path: Path) -> None:
    module = _load()
    missing = tmp_path / "missing"

    assert module.check_public_evidence(missing) == [
        f"public evidence root not found: {missing.resolve()}"
    ]

    root = tmp_path / "public_evidence"
    root.mkdir()
    errors = module.check_public_evidence(root)
    assert "public_evidence/README.md is required" in errors
    assert "public_evidence/evidence_index.json is required" in errors


def test_public_evidence_rejects_invalid_index_json(tmp_path: Path) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    root.mkdir()
    (root / "README.md").write_text("# Evidence\n", encoding="utf-8")
    (root / "evidence_index.json").write_text("{", encoding="utf-8")

    errors = module.check_public_evidence(root)

    assert errors and "Expecting property name" in errors[0]


def test_public_evidence_rejects_index_format_and_summary_total_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load()
    monkeypatch.setattr(module, "_validate_index", lambda *_args: None)
    root = tmp_path / "public_evidence"
    _write_index(
        root,
        format_version="invarlock/public-evidence-index-v99",
        evidence_file_count=1,
        evidence_size_bytes=1,
    )

    errors = module.check_public_evidence(root)

    assert "public evidence index format is invalid" in errors
    assert "evidence_file_count must match artifact summaries" in errors
    assert "evidence_size_bytes must match artifact summaries" in errors


def test_public_evidence_checks_packaged_index_at_canonical_root(
    tmp_path: Path,
) -> None:
    module = _load()
    root = tmp_path / "public_evidence"
    packaged = tmp_path / "packaged"
    _write_index(root)
    packaged.mkdir()
    (packaged / "evidence_index.json").write_text("{}\n", encoding="utf-8")
    module.SOURCE_ROOT = root
    module.PACKAGED_ROOT = packaged

    errors = module.check_public_evidence(root)

    assert "source and packaged public evidence indexes differ" in errors


def test_public_evidence_cli_reports_success_and_failure(tmp_path: Path) -> None:
    script = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "checks"
        / "check_public_evidence.py"
    )
    valid = tmp_path / "valid"
    invalid = tmp_path / "invalid"
    _write_index(valid)

    passed = subprocess.run(
        [sys.executable, str(script), "--root", str(valid)],
        capture_output=True,
        text=True,
        check=False,
    )
    failed = subprocess.run(
        [sys.executable, str(script), "--root", str(invalid)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert passed.returncode == 0
    assert "audit passed" in passed.stdout
    assert failed.returncode == 1
    assert "public evidence root not found" in failed.stdout
