from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import asdict, replace
from functools import partial
from inspect import signature
from pathlib import Path

import pytest

import invarlock.runtime_provider_evidence as evidence_module
from invarlock.core.runtime_provider import (
    GGUFArtifactIdentity,
    HFSnapshotArtifactIdentity,
    TensorRTLLMArtifactIdentity,
    canonical_artifact_identity_json,
)
from invarlock.filesystem import atomic_file
from invarlock.public_contracts import (
    load_runtime_provider_receipt_schema,
    load_runtime_scoring_observation_schema,
)
from invarlock.runtime_provider_evidence import (
    ARTIFACT_IDENTITY_FILENAME,
    MAX_RUNTIME_PROVIDER_SIDECAR_BYTES,
    PROVIDER_RECEIPT_FILENAME,
    SCORING_OBSERVATION_FILENAME,
    PersistedRuntimeProviderEvidence,
    RuntimeProviderEvidenceError,
    RuntimeProviderEvidencePaths,
    decode_artifact_identity,
    decode_runtime_provider_capabilities,
    decode_runtime_provider_receipt,
    decode_scoring_observation,
    encode_artifact_identity,
    encode_runtime_provider_capabilities,
    encode_runtime_provider_receipt,
    encode_scoring_observation,
    load_runtime_provider_evidence,
    runtime_provider_evidence_errors,
    write_runtime_provider_evidence,
)
from tests.filesystem._support_atomic_file import fail_payload_fdopen
from tests.runtime._support_provider_evidence import (
    _IMAGE_DIGEST,
    _artifact,
    _bundle_values,
    _observation,
    _sha256,
)


def test_observation_rejects_log_probability_outside_float_range() -> None:
    payload = asdict(_observation(_artifact()))
    payload["records"][0].update(
        logprob_sum=-(10**400), token_count=1, utf8_byte_count=1
    )
    with pytest.raises(RuntimeProviderEvidenceError, match="finite"):
        decode_scoring_observation(json.dumps(payload).encode())


def test_closed_sidecar_fields_match_constructor_parameters() -> None:
    _, observation, receipt = _bundle_values()
    definitions = load_runtime_provider_receipt_schema()["$defs"]
    record = load_runtime_scoring_observation_schema()["$defs"]["record"]
    for schema, value in (
        (record, observation.records[0]),
        (definitions["backend"], receipt.backend),
        (definitions["executionSettings"], receipt.execution_settings),
        (definitions["device"], receipt.device),
    ):
        fields = schema["properties"].keys()
        assert schema["additionalProperties"] is False
        assert fields == set(schema["required"])
        assert fields == signature(type(value)).parameters.keys()


@pytest.mark.parametrize(
    "section", ["records", "backend", "execution_settings", "device", "plugin"]
)
def test_sidecar_decoder_rejects_missing_and_extra_fields(section: str) -> None:
    _, observation, receipt = _bundle_values()
    decode: Callable[[bytes], object]
    if section == "records":
        payload = asdict(observation)
        fields = payload["records"][0]
        decode = decode_scoring_observation
    else:
        payload = asdict(receipt)
        fields = payload[section]
        decode = decode_runtime_provider_receipt

    for name in tuple(fields):
        original = fields.pop(name)
        with pytest.raises(
            RuntimeProviderEvidenceError, match=f"schema validation failed.*{name}"
        ):
            decode(json.dumps(payload).encode())
        fields[name] = original

    fields["unexpected"] = True
    with pytest.raises(
        RuntimeProviderEvidenceError, match="schema validation failed.*unexpected"
    ):
        decode(json.dumps(payload).encode())


def test_typed_codecs_round_trip_canonical_contract_values() -> None:
    artifact, observation, receipt = _bundle_values()
    capabilities = receipt.capabilities

    artifact_bytes = encode_artifact_identity(artifact)

    assert artifact_bytes == canonical_artifact_identity_json(artifact)
    assert decode_artifact_identity(artifact_bytes) == artifact
    assert (
        decode_scoring_observation(encode_scoring_observation(observation))
        == observation
    )
    assert (
        decode_runtime_provider_capabilities(
            encode_runtime_provider_capabilities(capabilities)
        )
        == capabilities
    )
    assert (
        decode_runtime_provider_receipt(encode_runtime_provider_receipt(receipt))
        == receipt
    )


@pytest.mark.parametrize(
    "identity",
    [
        HFSnapshotArtifactIdentity(
            model_id="org/model",
            immutable_revision="a" * 40,
            checkpoint_tree_sha256=None,
            tokenizer_metadata_sha256="b" * 64,
        ),
        _artifact(),
        TensorRTLLMArtifactIdentity(
            bundle_name="engine-bundle",
            engine_bundle_tree_sha256="c" * 64,
            file_inventory_sha256="d" * 64,
            builder_config_sha256="e" * 64,
            tokenizer_metadata_sha256="a" * 64,
            engine_metadata_sha256="f" * 64,
            target_compute_capability="9.0",
        ),
    ],
    ids=("hf-snapshot", "gguf", "tensorrt-llm"),
)
def test_artifact_identity_codec_reconstructs_every_supported_type(
    identity: HFSnapshotArtifactIdentity
    | GGUFArtifactIdentity
    | TensorRTLLMArtifactIdentity,
) -> None:
    encoded = encode_artifact_identity(identity)

    assert encoded == canonical_artifact_identity_json(identity)
    assert decode_artifact_identity(encoded) == identity
    assert type(decode_artifact_identity(encoded)) is type(identity)


def test_artifact_identity_dispatch_rejects_unknown_internal_format() -> None:
    with pytest.raises(RuntimeProviderEvidenceError, match="unsupported artifact"):
        evidence_module._artifact_from_payload({"artifact_format": "future"})


def test_typed_decoder_enforces_sidecar_bound_before_json_parsing() -> None:
    oversized = b"{" + b" " * MAX_RUNTIME_PROVIDER_SIDECAR_BYTES + b"}"

    with pytest.raises(RuntimeProviderEvidenceError, match="size limit"):
        decode_artifact_identity(oversized)


def test_write_and_reload_produces_cross_bound_canonical_sidecars(
    tmp_path: Path,
) -> None:
    artifact, observation, receipt = _bundle_values()

    bundle = write_runtime_provider_evidence(
        tmp_path,
        artifact_identity=artifact,
        scoring_observation=observation,
        receipt=receipt,
        expected_outer_image_digest=_IMAGE_DIGEST,
    )

    assert bundle.artifact_identity == artifact
    assert bundle.scoring_observation == observation
    assert bundle.receipt == receipt
    assert bundle.capabilities == receipt.capabilities
    assert bundle.artifact_identity_bytes == encode_artifact_identity(artifact)
    assert bundle.scoring_observation_bytes == encode_scoring_observation(observation)
    assert bundle.receipt_bytes == encode_runtime_provider_receipt(receipt)
    assert bundle.artifact_identity_sha256 == _sha256(bundle.artifact_identity_bytes)
    assert bundle.scoring_observation_sha256 == receipt.scoring_observation_sha256
    assert bundle.receipt_sha256 == _sha256(bundle.receipt_bytes)
    assert {path.name for path in tmp_path.iterdir()} == {
        ARTIFACT_IDENTITY_FILENAME,
        SCORING_OBSERVATION_FILENAME,
        PROVIDER_RECEIPT_FILENAME,
    }


def test_write_rejects_cross_binding_drift_without_creating_sidecars(
    tmp_path: Path,
) -> None:
    artifact, observation, receipt = _bundle_values()
    mismatched = replace(receipt, scoring_observation_sha256="0" * 64)

    with pytest.raises(
        RuntimeProviderEvidenceError,
        match="scoring_observation_sha256 does not match",
    ):
        write_runtime_provider_evidence(
            tmp_path,
            artifact_identity=artifact,
            scoring_observation=observation,
            receipt=mismatched,
        )

    assert list(tmp_path.iterdir()) == []


def test_cross_binding_reports_provider_artifact_capability_and_image_drift() -> None:
    artifact, observation, receipt = _bundle_values()
    other_artifact = replace(artifact, sha256="0" * 64)
    other_observation = replace(
        observation,
        provider_name="other_provider",
        artifact_identity_sha256="d" * 64,
    )
    unsupported_capabilities = replace(
        receipt.capabilities,
        provider_name="llama_cpp",
        artifact_formats=("hf_snapshot",),
    )
    drifted_receipt = replace(
        receipt,
        artifact_identity=other_artifact,
        capabilities=unsupported_capabilities,
    )

    errors = runtime_provider_evidence_errors(
        artifact_identity=artifact,
        scoring_observation=other_observation,
        receipt=drifted_receipt,
        expected_outer_image_digest="sha256:" + "c" * 64,
    )

    assert errors == (
        "receipt artifact_identity does not match the bound artifact",
        "receipt scoring_observation_sha256 does not match observation bytes",
        "receipt and observation provider names do not agree",
        "observation artifact_identity_sha256 does not match bound artifact",
        "bound artifact format is not declared by provider capabilities",
        "receipt outer_image_digest does not match expected runtime image",
    )


def test_cross_binding_rejects_noncanonical_expected_image_digest() -> None:
    artifact, observation, receipt = _bundle_values()

    errors = runtime_provider_evidence_errors(
        artifact_identity=artifact,
        scoring_observation=observation,
        receipt=receipt,
        expected_outer_image_digest="a" * 64,
    )

    assert errors == ("expected outer image digest is not canonical",)


type _BundleWriter = Callable[[], PersistedRuntimeProviderEvidence]


@pytest.fixture
def write_bundle(tmp_path: Path) -> _BundleWriter:
    """Prepare fresh inputs before fault injection and defer only publication."""
    artifact, observation, receipt = _bundle_values()
    return partial(
        write_runtime_provider_evidence,
        tmp_path,
        artifact_identity=artifact,
        scoring_observation=observation,
        receipt=receipt,
    )


@pytest.mark.parametrize(
    ("filename", "payload", "message"),
    [
        (
            SCORING_OBSERVATION_FILENAME,
            b'{"provider_name":"a","provider_name":"b"}',
            "duplicate key",
        ),
        (PROVIDER_RECEIPT_FILENAME, b'{"value":NaN}', "non-standard constant"),
        (ARTIFACT_IDENTITY_FILENAME, b"[]", "must be a JSON object"),
    ],
)
def test_reload_rejects_ambiguous_or_nonobject_json(
    write_bundle: _BundleWriter,
    tmp_path: Path,
    filename: str,
    payload: bytes,
    message: str,
) -> None:
    write_bundle()
    (tmp_path / filename).write_bytes(payload)

    with pytest.raises(RuntimeProviderEvidenceError, match=message):
        load_runtime_provider_evidence(
            RuntimeProviderEvidencePaths.in_directory(tmp_path)
        )


def test_reload_rejects_schema_invalid_sidecar(
    write_bundle: _BundleWriter, tmp_path: Path
) -> None:
    write_bundle()
    (tmp_path / PROVIDER_RECEIPT_FILENAME).write_bytes(b"{}")

    with pytest.raises(RuntimeProviderEvidenceError, match="schema validation failed"):
        load_runtime_provider_evidence(
            RuntimeProviderEvidencePaths.in_directory(tmp_path)
        )


def test_reload_rejects_symlink_and_hardlink_role_aliases(tmp_path: Path) -> None:
    paths = RuntimeProviderEvidencePaths.in_directory(tmp_path)
    paths.artifact_identity.write_bytes(encode_artifact_identity(_artifact()))
    paths.receipt.write_bytes(b"{}")
    paths.scoring_observation.symlink_to(paths.artifact_identity)

    with pytest.raises(RuntimeProviderEvidenceError, match="regular file"):
        load_runtime_provider_evidence(paths)

    paths.scoring_observation.unlink()
    os.link(paths.artifact_identity, paths.scoring_observation)
    with pytest.raises(RuntimeProviderEvidenceError, match="must not alias"):
        load_runtime_provider_evidence(paths)


def test_reload_rejects_oversized_regular_sidecar(tmp_path: Path) -> None:
    paths = RuntimeProviderEvidencePaths.in_directory(tmp_path)
    paths.artifact_identity.write_bytes(b"{}")
    paths.scoring_observation.write_bytes(b"{}")
    paths.receipt.write_bytes(b"{}")
    with paths.artifact_identity.open("r+b") as handle:
        handle.truncate(MAX_RUNTIME_PROVIDER_SIDECAR_BYTES + 1)

    with pytest.raises(RuntimeProviderEvidenceError, match="exceeds"):
        load_runtime_provider_evidence(paths)


def test_atomic_write_failure_removes_temporary_file(
    write_bundle: _BundleWriter,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def _fail_rename(**_kwargs) -> int:
        raise OSError("injected link failure")

    monkeypatch.setattr(atomic_file, "_rename_no_replace", _fail_rename)

    with pytest.raises(RuntimeProviderEvidenceError, match="atomically write"):
        write_bundle()

    assert list(tmp_path.iterdir()) == []


def test_atomic_write_closes_descriptor_when_stream_creation_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    opened = fail_payload_fdopen(monkeypatch)

    with pytest.raises(RuntimeError, match="stream construction"):
        evidence_module._atomic_write_bytes(tmp_path / "sidecar.json", b"{}")

    assert len(opened) == 1
    with pytest.raises(OSError):
        os.fstat(opened[0])
    assert list(tmp_path.iterdir()) == []


def test_late_publication_failure_retains_completed_sidecars(
    write_bundle: _BundleWriter,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    real_rename = atomic_file._rename_no_replace
    calls = 0

    def _fail_second_rename(**kwargs) -> int:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected second-link failure")
        return real_rename(**kwargs)

    monkeypatch.setattr(atomic_file, "_rename_no_replace", _fail_second_rename)

    with pytest.raises(RuntimeProviderEvidenceError, match="atomically write"):
        write_bundle()

    assert [p.name for p in tmp_path.iterdir()] == [ARTIFACT_IDENTITY_FILENAME]


def test_publication_race_does_not_replace_existing_target(
    write_bundle: _BundleWriter,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    real_rename = atomic_file._rename_no_replace
    raced_target = tmp_path / ARTIFACT_IDENTITY_FILENAME

    def _race_rename(**kwargs) -> int:
        raced_target.write_text("created concurrently", encoding="utf-8")
        return real_rename(**kwargs)

    monkeypatch.setattr(atomic_file, "_rename_no_replace", _race_rename)

    with pytest.raises(RuntimeProviderEvidenceError, match="atomically write"):
        write_bundle()

    assert raced_target.read_text(encoding="utf-8") == "created concurrently"


def test_write_rejects_existing_canonical_sidecar(
    write_bundle: _BundleWriter, tmp_path: Path
) -> None:
    (tmp_path / ARTIFACT_IDENTITY_FILENAME).write_text("do not replace")

    with pytest.raises(RuntimeProviderEvidenceError, match="already exist"):
        write_bundle()

    assert (tmp_path / ARTIFACT_IDENTITY_FILENAME).read_text() == "do not replace"


def test_reload_rejects_noncanonical_sidecar_filenames(tmp_path: Path) -> None:
    paths = RuntimeProviderEvidencePaths(
        artifact_identity=tmp_path / "artifact.json",
        scoring_observation=tmp_path / "observation.json",
        receipt=tmp_path / "receipt.json",
    )

    with pytest.raises(RuntimeProviderEvidenceError, match="canonical filenames"):
        load_runtime_provider_evidence(paths)
