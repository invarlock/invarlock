"""Check signed GGUF live prefixes against the expected schedule and signer."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from invarlock.evidence_pack_integrity import public_key_fingerprint
from scripts import qualification_render_preflight as preflight
from tests.scripts._support_qualification_render import (
    _assert_self_authenticated,
    _gguf_statement,
    _schedule_cli_args,
    _text_schedule,
)


def test_gguf_live_prefix_is_signed_pinned_and_schedule_bound() -> None:
    schedule = _text_schedule(expected="A")
    statement = _gguf_statement(schedule)
    key = ed25519.Ed25519PrivateKey.generate()
    signature = key.sign(preflight._canonical_json(statement))

    result = preflight.verify_gguf_prefix(
        schedule,
        schedule_file_sha256="sha256:" + "d" * 64,
        statement=statement,
        signature=signature,
        public_key=key.public_key(),
        expected_signer_fingerprint=public_key_fingerprint(key.public_key()),
        minimum_exact_matches=1,
    )

    assert result["profile"] == "gguf_live_prefix"
    assert result["bindings"]["exact_matches"] == 1
    _assert_self_authenticated(result)


@pytest.mark.parametrize("attack", ["signature", "pairing", "output"])
def test_gguf_live_prefix_rejects_tampering(attack: str) -> None:
    schedule = _text_schedule(expected="A")
    statement = _gguf_statement(schedule)
    key = ed25519.Ed25519PrivateKey.generate()
    signature = key.sign(preflight._canonical_json(statement))
    if attack == "signature":
        signature = b"0" * len(signature)
        message = "signature"
    else:
        if attack == "pairing":
            statement["records"][0]["input_sha256"] = "0" * 64  # type: ignore[index]
            message = "pairing"
        else:
            statement["records"][0]["output_text"] = "B"  # type: ignore[index]
            message = "output digest"
        signature = key.sign(preflight._canonical_json(statement))

    with pytest.raises(preflight.QualificationRenderPreflightError, match=message):
        preflight.verify_gguf_prefix(
            schedule,
            schedule_file_sha256="sha256:" + "d" * 64,
            statement=statement,
            signature=signature,
            public_key=key.public_key(),
            expected_signer_fingerprint=public_key_fingerprint(key.public_key()),
            minimum_exact_matches=1,
        )


def test_gguf_cli_verifies_canonical_signed_statement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    schedule = _text_schedule(expected="A")
    statement = _gguf_statement(schedule)
    statement_payload = preflight._canonical_json(statement) + b"\n"
    statement_path = tmp_path / "gguf-prefix.json"
    statement_path.write_bytes(statement_payload)
    key = ed25519.Ed25519PrivateKey.generate()
    signature_path = tmp_path / "gguf-prefix.sig"
    signature_path.write_bytes(
        base64.b64encode(key.sign(preflight._canonical_json(statement))) + b"\n"
    )
    public_key_path = tmp_path / "gguf-prefix.pub.pem"
    public_key_path.write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )

    assert (
        preflight.main(
            [
                "gguf-prefix",
                *_schedule_cli_args(tmp_path, schedule),
                "--statement",
                str(statement_path),
                "--statement-sha256",
                "sha256:" + hashlib.sha256(statement_payload).hexdigest(),
                "--signature",
                str(signature_path),
                "--public-key",
                str(public_key_path),
                "--signer-fingerprint",
                public_key_fingerprint(key.public_key()),
                "--minimum-exact-matches",
                "1",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["profile"] == "gguf_live_prefix"
    _assert_self_authenticated(result)


def test_gguf_prefix_rejects_unpinned_or_insufficient_statements() -> None:
    schedule = _text_schedule(expected="A")
    key = ed25519.Ed25519PrivateKey.generate()
    statement = _gguf_statement(schedule)
    signature = key.sign(preflight._canonical_json(statement))
    common = {
        "schedule_file_sha256": "sha256:" + "d" * 64,
        "statement": statement,
        "signature": signature,
        "public_key": key.public_key(),
        "minimum_exact_matches": 1,
    }
    with pytest.raises(preflight.QualificationRenderPreflightError, match="not pinned"):
        preflight.verify_gguf_prefix(
            schedule,
            expected_signer_fingerprint="sha256:" + "0" * 64,
            **common,
        )
    altered = dict(statement)
    altered["schedule_sha256"] = "0" * 64
    with pytest.raises(preflight.QualificationRenderPreflightError, match="schedule"):
        preflight.verify_gguf_prefix(
            schedule,
            statement=altered,
            signature=key.sign(preflight._canonical_json(altered)),
            public_key=key.public_key(),
            expected_signer_fingerprint=public_key_fingerprint(key.public_key()),
            schedule_file_sha256="sha256:" + "d" * 64,
            minimum_exact_matches=1,
        )
    wrong = _gguf_statement(schedule)
    wrong["records"][0]["output_text"] = "B"  # type: ignore[index]
    wrong["records"][0]["output_sha256"] = hashlib.sha256(b"B").hexdigest()  # type: ignore[index]
    with pytest.raises(preflight.QualificationRenderPreflightError, match="minimum"):
        preflight.verify_gguf_prefix(
            schedule,
            statement=wrong,
            signature=key.sign(preflight._canonical_json(wrong)),
            public_key=key.public_key(),
            expected_signer_fingerprint=public_key_fingerprint(key.public_key()),
            schedule_file_sha256="sha256:" + "d" * 64,
            minimum_exact_matches=1,
        )


def test_gguf_statement_shape_and_thresholds_fail_closed() -> None:
    schedule = _text_schedule(expected="A")
    key = ed25519.Ed25519PrivateKey.generate()
    fingerprint = public_key_fingerprint(key.public_key())

    def verify(statement: Mapping[str, object], minimum: int = 1) -> None:
        preflight.verify_gguf_prefix(
            schedule,
            schedule_file_sha256="sha256:" + "d" * 64,
            statement=statement,
            signature=key.sign(preflight._canonical_json(statement)),
            public_key=key.public_key(),
            expected_signer_fingerprint=fingerprint,
            minimum_exact_matches=minimum,
        )

    invalid = _gguf_statement(schedule)
    invalid["format_version"] = "other"
    with pytest.raises(preflight.QualificationRenderPreflightError, match="invalid"):
        verify(invalid)
    invalid = _gguf_statement(schedule)
    invalid["prefix_record_count"] = 2
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="record count"
    ):
        verify(invalid)
    with pytest.raises(preflight.QualificationRenderPreflightError, match="exceeds"):
        verify(_gguf_statement(schedule), minimum=2)
    invalid = _gguf_statement(schedule)
    invalid["records"] = [{}]
    with pytest.raises(preflight.QualificationRenderPreflightError, match="record 0"):
        verify(invalid)
    invalid = _gguf_statement(schedule)
    invalid["records"][0]["output_text"] = None  # type: ignore[index]
    invalid["records"][0]["output_sha256"] = "0" * 64  # type: ignore[index]
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="output is invalid"
    ):
        verify(invalid)


def test_gguf_cli_rejects_noncanonical_or_digest_substituted_statement(
    tmp_path: Path,
) -> None:
    schedule = _text_schedule(expected="A")
    statement = _gguf_statement(schedule)
    statement_path = tmp_path / "statement.json"
    signature = tmp_path / "signature"
    public_key = tmp_path / "public.pem"
    common = [
        "gguf-prefix",
        *_schedule_cli_args(tmp_path, schedule),
        "--statement",
        str(statement_path),
        "--signature",
        str(signature),
        "--public-key",
        str(public_key),
        "--signer-fingerprint",
        "sha256:" + "a" * 64,
        "--minimum-exact-matches",
        "1",
    ]

    pretty = json.dumps(statement, indent=2).encode() + b"\n"
    statement_path.write_bytes(pretty)
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="canonical JSON"
    ):
        preflight.main(
            [
                *common,
                "--statement-sha256",
                "sha256:" + hashlib.sha256(pretty).hexdigest(),
            ]
        )

    canonical = preflight._canonical_json(statement) + b"\n"
    statement_path.write_bytes(canonical)
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="file digest mismatch"
    ):
        preflight.main([*common, "--statement-sha256", "sha256:" + "0" * 64])
