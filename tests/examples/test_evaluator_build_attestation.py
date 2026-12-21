from __future__ import annotations

import base64
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric import ed25519

from examples.integrations.evaluator_transaction.build_attestation import (
    EvaluatorBuildAttestationError,
    load_evaluator_build_attestation,
    make_evaluator_build_attestation,
    sign_evaluator_build_attestation,
    validate_evaluator_build_attestation,
    verify_evaluator_build_attestation,
    write_evaluator_build_attestation,
)
from invarlock.evidence_pack_contract import canonical_json_bytes

IMAGE = "sha256:" + "a" * 64
BASE = "sha256:" + "b" * 64
COMMIT = "c" * 40
SOURCE = "sha256:" + "d" * 64
LOCK = "sha256:" + "e" * 64
ENTRYPOINT = ("python", "/opt/evaluator.py", "worker")


def _expected_build() -> dict[str, str | tuple[str, ...]]:
    """Supply verifier-owned pins independently of the signed statement."""
    return {
        "evaluator": "inspect-ai",
        "evaluator_version": "0.3.263",
        "runtime_image_id": IMAGE,
        "base_image_id": BASE,
        "source_commit": COMMIT,
        "source_bundle_sha256": SOURCE,
        "lock_sha256": LOCK,
        "entrypoint": ENTRYPOINT,
    }


def _attestation(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "evaluator": "inspect-ai",
        "evaluator_version": "0.3.263",
        "runtime_image_id": IMAGE,
        "base_image_id": BASE,
        "source_commit": COMMIT,
        "source_bundle_sha256": SOURCE,
        "lock_sha256": LOCK,
        "entrypoint": list(ENTRYPOINT),
        "base_layers": [BASE],
        "image_layers": [BASE, "sha256:" + "f" * 64],
        "config": {"Entrypoint": list(ENTRYPOINT), "Labels": {}},
    }
    values.update(overrides)
    config = values.pop("config")
    return make_evaluator_build_attestation(
        **values,  # type: ignore[arg-type]
        config=config,  # type: ignore[arg-type]
    )


def test_build_attestation_is_canonical_and_bounded(tmp_path: Path) -> None:
    path = tmp_path / "build-attestation.json"
    payload = _attestation()
    signed = sign_evaluator_build_attestation(
        payload, ed25519.Ed25519PrivateKey.generate()
    )
    write_evaluator_build_attestation(path, signed)

    assert load_evaluator_build_attestation(path) == signed
    assert path.read_bytes() == canonical_json_bytes(signed)

    with pytest.raises(EvaluatorBuildAttestationError, match="destination exists"):
        write_evaluator_build_attestation(path, signed)


def test_retained_build_attestation_format_is_read_only_and_strict(
    tmp_path: Path,
) -> None:
    key = ed25519.Ed25519PrivateKey.generate()
    statement = {
        **_attestation(),
        "format_version": "invarlock/level3-build-attestation-v2",
    }
    current = sign_evaluator_build_attestation(_attestation(), key)
    signature = {
        **current["signature"],
        "value": base64.b64encode(
            key.sign(canonical_json_bytes(statement, newline=False))
        ).decode("ascii"),
    }
    retained = {
        "format_version": "invarlock/signed-level3-build-attestation-v1",
        "signature": signature,
        "statement": statement,
    }
    path = tmp_path / "retained.json"
    path.write_bytes(canonical_json_bytes(retained))

    loaded = load_evaluator_build_attestation(path)
    assert (
        verify_evaluator_build_attestation(
            loaded,
            builder_public_key=key.public_key(),
            **_expected_build(),
        )
        == statement
    )
    with pytest.raises(EvaluatorBuildAttestationError, match="only signed"):
        write_evaluator_build_attestation(tmp_path / "copy.json", retained)

    mismatched = {**retained, "format_version": current["format_version"]}
    with pytest.raises(EvaluatorBuildAttestationError, match="format is invalid"):
        verify_evaluator_build_attestation(
            mismatched,
            builder_public_key=key.public_key(),
            **_expected_build(),
        )


def test_builder_signature_binds_the_complete_build_statement() -> None:
    key = ed25519.Ed25519PrivateKey.generate()
    payload = _attestation()
    signed = sign_evaluator_build_attestation(payload, key)

    assert (
        verify_evaluator_build_attestation(
            signed,
            builder_public_key=key.public_key(),
            **_expected_build(),
        )
        == payload
    )

    tampered = dict(signed)
    tampered["statement"] = {**payload, "image_layers": [BASE]}
    with pytest.raises(EvaluatorBuildAttestationError, match="does not verify"):
        verify_evaluator_build_attestation(
            tampered,
            builder_public_key=key.public_key(),
            **_expected_build(),
        )

    with pytest.raises(EvaluatorBuildAttestationError, match="not trusted"):
        verify_evaluator_build_attestation(
            signed,
            builder_public_key=ed25519.Ed25519PrivateKey.generate().public_key(),
            **_expected_build(),
        )


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda value: "not-an-object", "must be an object"),
        (lambda value: {**value, "extra": True}, "unexpected fields"),
        (lambda value: {**value, "format_version": "wrong"}, "format is invalid"),
        (lambda value: {**value, "evaluator": "other"}, "evaluator is invalid"),
        (lambda value: {**value, "entrypoint": ["bad\x00"]}, "entrypoint must"),
        (lambda value: {**value, "base_layers": ["bad"]}, "base layer chain"),
        (lambda value: {**value, "config_sha256": "bad"}, "OCI config digest"),
    ],
)
def test_build_attestation_rejects_malformed_contract_fields(
    mutator: object, message: str
) -> None:
    payload = _attestation()
    invalid = mutator(payload)  # type: ignore[operator]
    with pytest.raises(EvaluatorBuildAttestationError, match=message):
        validate_evaluator_build_attestation(
            invalid,
            **_expected_build(),
        )


def test_signed_build_attestation_rejects_invalid_envelopes_and_files(
    tmp_path: Path,
) -> None:
    key = ed25519.Ed25519PrivateKey.generate()
    payload = _attestation()
    signed = sign_evaluator_build_attestation(payload, key)
    for invalid, message in (
        ([], "envelope is invalid"),
        ({**signed, "format_version": "wrong"}, "format is invalid"),
        ({**signed, "signature": {}}, "signature is invalid"),
        (
            {**signed, "signature": {**signed["signature"], "algorithm": "rsa"}},
            "algorithm is invalid",
        ),
        (
            {**signed, "signature": {**signed["signature"], "value": "%%%"}},
            "encoding is invalid",
        ),
    ):
        with pytest.raises(EvaluatorBuildAttestationError, match=message):
            verify_evaluator_build_attestation(
                invalid,
                builder_public_key=key.public_key(),
                **_expected_build(),
            )
    unsigned = tmp_path / "unsigned.json"
    unsigned.write_text("{}\n", encoding="utf-8")
    with pytest.raises(EvaluatorBuildAttestationError, match="unsigned"):
        load_evaluator_build_attestation(unsigned)
    with pytest.raises(EvaluatorBuildAttestationError, match="only signed"):
        write_evaluator_build_attestation(tmp_path / "invalid.json", payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("entrypoint", ["/bin/sh"]),
        ("runtime_image_id", "sha256:" + "f" * 64),
        ("image_layers", ["not-a-digest"]),
    ],
)
def test_build_attestation_rejects_profile_or_identity_tampering(
    field: str, value: object
) -> None:
    payload = _attestation()
    payload[field] = value

    with pytest.raises(EvaluatorBuildAttestationError):
        validate_evaluator_build_attestation(
            payload,
            **_expected_build(),
        )


def test_build_attestation_rejects_non_strings_and_version_mismatches() -> None:
    payload = _attestation()
    payload["config_sha256"] = None
    with pytest.raises(EvaluatorBuildAttestationError, match="OCI config digest"):
        validate_evaluator_build_attestation(
            payload,
            **_expected_build(),
        )
    payload = _attestation()
    payload["evaluator_version"] = "wrong"
    with pytest.raises(EvaluatorBuildAttestationError, match="version is invalid"):
        validate_evaluator_build_attestation(
            payload,
            **_expected_build(),
        )
