from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from invarlock.core.runtime_provider import (
    GGUFArtifactIdentity,
    RuntimeDeviceFacts,
    ScoringObservation,
)
from invarlock.runtime_import_authoring import (
    MAX_EXTERNAL_RECORDS,
    RuntimeImportAuthoringError,
    RuntimeImportSideEvidence,
    build_runtime_import_observation,
    build_runtime_import_receipt,
    load_runtime_import_side,
)
from tests.runtime._support_imports import (
    _GENERATED_AT,
    _POLICY_DIGEST,
    _artifact,
    _backend,
    _capabilities,
    _execution_settings,
    _plugin,
    _records,
    _schedule,
    _write_side,
)


def _write_baseline(destination: Path) -> RuntimeImportSideEvidence:
    return _write_side(
        destination,
        role="baseline",
        artifact=_artifact("baseline.gguf", "1"),
        outputs=("A", "B"),
        image_marker="a",
    )


def _reload_side(side, *, schedule=None):
    return load_runtime_import_side(
        side.directory,
        role=side.role,
        schedule=schedule or _schedule(),
        policy_digest=_POLICY_DIGEST,
        expected_runtime_image_digest=side.runtime_image_digest,
    )


def _observation(
    artifact: GGUFArtifactIdentity, *, provider_name: str = "neutral_records"
) -> ScoringObservation:
    return build_runtime_import_observation(
        provider_name=provider_name,
        artifact_identity=artifact,
        schedule=_schedule(),
        records=_records(("A", "B")),
    )


def test_import_observation_rejects_non_schedule_and_empty_record_sets() -> None:
    artifact = _artifact("baseline.gguf", "1")

    with pytest.raises(TypeError, match="schedule must be RuntimeBehavioralSchedule"):
        build_runtime_import_observation(
            provider_name="neutral_records",
            artifact_identity=artifact,
            schedule=object(),  # type: ignore[arg-type]
            records=_records(("A", "B")),
        )

    with pytest.raises(RuntimeImportAuthoringError, match="non-empty tuple"):
        build_runtime_import_observation(
            provider_name="neutral_records",
            artifact_identity=artifact,
            schedule=_schedule(),
            records=(),
        )

    with pytest.raises(
        RuntimeImportAuthoringError,
        match=f"exceed the {MAX_EXTERNAL_RECORDS}-record limit",
    ):
        build_runtime_import_observation(
            provider_name="neutral_records",
            artifact_identity=artifact,
            schedule=_schedule(),
            records=(_records(("A", "B"))[0],) * (MAX_EXTERNAL_RECORDS + 1),
        )


def test_import_receipt_rejects_provider_identity_mismatch() -> None:
    artifact = _artifact("baseline.gguf", "1")

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="plugin, capabilities, and observation provider names must agree",
    ):
        build_runtime_import_receipt(
            plugin=_plugin("different_provider"),
            backend=_backend(),
            capabilities=_capabilities(),
            artifact_identity=artifact,
            execution_settings=_execution_settings(),
            device=RuntimeDeviceFacts(device_kind="cpu", device_name="fixture-cpu"),
            runtime_image_digest="sha256:" + "a" * 64,
            observation=_observation(artifact),
        )


def test_import_receipt_rejects_undeclared_artifact_format() -> None:
    artifact = _artifact("baseline.gguf", "1")

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="artifact format is not declared by provider capabilities",
    ):
        build_runtime_import_receipt(
            plugin=_plugin(),
            backend=_backend(),
            capabilities=_capabilities(artifact_formats=("hf_snapshot",)),
            artifact_identity=artifact,
            execution_settings=_execution_settings(),
            device=RuntimeDeviceFacts(device_kind="cpu", device_name="fixture-cpu"),
            runtime_image_digest="sha256:" + "a" * 64,
            observation=_observation(artifact),
        )


def test_import_receipt_rejects_network_enabled_execution() -> None:
    artifact = _artifact("baseline.gguf", "1")

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="requires offline execution settings",
    ):
        build_runtime_import_receipt(
            plugin=_plugin(),
            backend=_backend(),
            capabilities=_capabilities(),
            artifact_identity=artifact,
            execution_settings=_execution_settings(allow_network=True),
            device=RuntimeDeviceFacts(device_kind="cpu", device_name="fixture-cpu"),
            runtime_image_digest="sha256:" + "a" * 64,
            observation=_observation(artifact),
        )


def test_import_receipt_rejects_artifact_identity_substitution() -> None:
    supplied_artifact = _artifact("baseline.gguf", "1")
    observed_artifact = _artifact("other.gguf", "6")

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="observation does not bind the supplied artifact identity",
    ):
        build_runtime_import_receipt(
            plugin=_plugin(),
            backend=_backend(),
            capabilities=_capabilities(),
            artifact_identity=supplied_artifact,
            execution_settings=_execution_settings(),
            device=RuntimeDeviceFacts(device_kind="cpu", device_name="fixture-cpu"),
            runtime_image_digest="sha256:" + "a" * 64,
            observation=_observation(observed_artifact),
        )


def test_import_receipt_wraps_invalid_runtime_image_identity() -> None:
    artifact = _artifact("baseline.gguf", "1")

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="runtime import receipt is invalid: outer_image_digest",
    ):
        build_runtime_import_receipt(
            plugin=_plugin(),
            backend=_backend(),
            capabilities=_capabilities(),
            artifact_identity=artifact,
            execution_settings=_execution_settings(),
            device=RuntimeDeviceFacts(device_kind="cpu", device_name="fixture-cpu"),
            runtime_image_digest="mutable-image-tag",
            observation=_observation(artifact),
        )


def test_complete_import_side_is_deterministic_and_strictly_reloadable(
    tmp_path: Path,
) -> None:
    artifact = _artifact("baseline.gguf", "1")
    first = _write_side(
        tmp_path / "first",
        role="baseline",
        artifact=artifact,
        outputs=("A", "B"),
        image_marker="a",
    )
    second = _write_side(
        tmp_path / "second",
        role="baseline",
        artifact=artifact,
        outputs=("A", "B"),
        image_marker="a",
    )

    filenames = (
        "model-artifact.identity.json",
        "runtime-scoring.observation.json",
        "runtime-provider.receipt.json",
        "report.json",
        "run.yaml",
        "runtime.manifest.json",
    )
    assert all(
        (first.directory / filename).read_bytes()
        == (second.directory / filename).read_bytes()
        for filename in filenames
    )
    assert (
        json.loads(first.manifest_path.read_bytes())["generated_at_utc"]
        == _GENERATED_AT
    )
    assert (
        load_runtime_import_side(
            first.directory,
            role="baseline",
            schedule=_schedule(),
            policy_digest=_POLICY_DIGEST,
            expected_runtime_image_digest="sha256:" + "a" * 64,
        )
        == first
    )


def test_reload_rejects_tampered_report_binding(tmp_path: Path) -> None:
    side = _write_baseline(tmp_path / "baseline")
    report = json.loads(side.report_path.read_bytes())
    report["record_count"] = 1
    side.report_path.write_text(
        json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="report does not bind its observation",
    ):
        load_runtime_import_side(
            side.directory,
            role="baseline",
            schedule=_schedule(),
            policy_digest=_POLICY_DIGEST,
            expected_runtime_image_digest="sha256:" + "a" * 64,
        )


@pytest.mark.parametrize(
    ("role", "policy_digest", "message"),
    [
        ("control", _POLICY_DIGEST, "role must be baseline or subject"),
        ("baseline", "not-a-digest", "policy_digest must be a sha256 digest"),
        (
            "baseline",
            "sha256:" + "F" * 64,
            "policy_digest must be a sha256 digest",
        ),
    ],
)
def test_reload_rejects_invalid_caller_side_bindings(
    tmp_path: Path,
    role: str,
    policy_digest: str,
    message: str,
) -> None:
    side = _write_baseline(tmp_path / "baseline")

    with pytest.raises(RuntimeImportAuthoringError, match=message):
        load_runtime_import_side(
            side.directory,
            role=role,  # type: ignore[arg-type]
            schedule=_schedule(),
            policy_digest=policy_digest,
            expected_runtime_image_digest="sha256:" + "a" * 64,
        )


@pytest.mark.parametrize(
    "destination_kind", ["unnamed", "missing_parent", "file_parent"]
)
def test_side_writer_rejects_unsafe_output_locations(
    tmp_path: Path,
    destination_kind: str,
) -> None:
    if destination_kind == "unnamed":
        destination = Path()
        message = "output must name a directory"
    elif destination_kind == "missing_parent":
        destination = tmp_path / "missing" / "side"
        message = "output parent must be an existing directory"
    else:
        parent = tmp_path / "not-a-directory"
        parent.write_text("occupied\n", encoding="utf-8")
        destination = parent / "side"
        message = "output parent must be an existing directory"

    with pytest.raises(RuntimeImportAuthoringError, match=message):
        _write_baseline(destination)


def test_side_writer_refuses_to_replace_existing_output(tmp_path: Path) -> None:
    destination = tmp_path / "baseline"
    sentinel = destination / "owner.txt"
    destination.mkdir()
    sentinel.write_text("original owner\n", encoding="utf-8")

    with pytest.raises(RuntimeImportAuthoringError, match="output already exists"):
        _write_baseline(destination)

    assert sentinel.read_text(encoding="utf-8") == "original owner\n"


def test_side_writer_removes_staging_after_atomic_publication_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "baseline"

    def fail_publication(_staging: Path, _output: Path, **_ownership) -> None:
        raise OSError("simulated no-replace publication failure")

    monkeypatch.setattr(
        "invarlock.runtime_import_authoring.publish_directory_no_replace",
        fail_publication,
    )

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="simulated no-replace publication failure",
    ):
        _write_baseline(destination)

    assert not destination.exists()
    assert not list(tmp_path.glob(".baseline.staging.*"))


def test_side_writer_does_not_publish_manifest_rejected_by_independent_verifier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "baseline"
    monkeypatch.setattr(
        "invarlock.runtime_import_authoring.verify_runtime_manifest_snapshot",
        lambda *_args, **_kwargs: SimpleNamespace(errors=("network enabled",)),
    )

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="runtime import manifest is invalid: network enabled",
    ):
        _write_baseline(destination)

    assert not destination.exists()
    assert not list(tmp_path.glob(".baseline.staging.*"))


@pytest.mark.parametrize("root_kind", ["missing", "file", "symlink"])
def test_reload_rejects_non_directory_or_indirect_side_roots(
    tmp_path: Path,
    root_kind: str,
) -> None:
    if root_kind == "missing":
        root = tmp_path / "missing"
    elif root_kind == "file":
        root = tmp_path / "side-file"
        root.write_text("not a side\n", encoding="utf-8")
    else:
        side = _write_baseline(tmp_path / "baseline")
        root = tmp_path / "side-link"
        root.symlink_to(side.directory, target_is_directory=True)

    with pytest.raises(RuntimeImportAuthoringError, match="must be a real directory"):
        load_runtime_import_side(
            root,
            role="baseline",
            schedule=_schedule(),
            policy_digest=_POLICY_DIGEST,
            expected_runtime_image_digest="sha256:" + "a" * 64,
        )


def test_reload_rejects_missing_provider_receipt(tmp_path: Path) -> None:
    side = _write_baseline(tmp_path / "baseline")
    side.provider_evidence.paths.receipt.unlink()

    with pytest.raises(RuntimeImportAuthoringError, match=r"runtime-provider\.receipt"):
        _reload_side(side)


def test_reload_rejects_observation_from_another_schedule(tmp_path: Path) -> None:
    side = _write_baseline(tmp_path / "baseline")

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="observation does not bind the supplied schedule",
    ):
        _reload_side(side, schedule=_schedule(("different", "B")))


@pytest.mark.parametrize("payload_kind", ["malformed", "array", "noncanonical"])
def test_reload_rejects_malformed_or_noncanonical_report(
    tmp_path: Path,
    payload_kind: str,
) -> None:
    side = _write_baseline(tmp_path / "baseline")
    if payload_kind == "malformed":
        side.report_path.write_bytes(b"{\n")
        message = "runtime import report"
    elif payload_kind == "array":
        side.report_path.write_bytes(b"[]\n")
        message = "must be a JSON object"
    else:
        report = json.loads(side.report_path.read_bytes())
        side.report_path.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        message = "must use canonical JSON"

    with pytest.raises(RuntimeImportAuthoringError, match=message):
        _reload_side(side)


def test_reload_rejects_config_for_another_role_or_policy(tmp_path: Path) -> None:
    side = _write_baseline(tmp_path / "baseline")
    config = json.loads(side.config_path.read_bytes())
    config["role"] = "subject"
    side.config_path.write_text(
        json.dumps(config, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="config does not bind role, schedule, artifact, and policy",
    ):
        _reload_side(side)


@pytest.mark.parametrize("payload", [b"{\n", b"[]\n"])
def test_reload_rejects_malformed_or_non_object_manifest(
    tmp_path: Path,
    payload: bytes,
) -> None:
    side = _write_baseline(tmp_path / "baseline")
    side.manifest_path.write_bytes(payload)

    with pytest.raises(RuntimeImportAuthoringError, match="runtime import manifest"):
        _reload_side(side)


def test_reload_rejects_manifest_that_enables_network(tmp_path: Path) -> None:
    side = _write_baseline(tmp_path / "baseline")
    manifest = json.loads(side.manifest_path.read_bytes())
    manifest["outer_container"]["allow_network"] = True
    side.manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeImportAuthoringError, match="manifest is invalid"):
        _reload_side(side)
