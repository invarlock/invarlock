"""Authenticate DSSE envelopes and embedded receipts with separate key sources.

The envelope uses a recipient-supplied key. A valid signature over the inner
receipt establishes its signer, whose authorization is checked by recipient policy.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from invarlock.ed25519 import verify_ed25519_signature
from invarlock.evidence_pack_integrity import public_key_fingerprint
from invarlock.evidence_pack_json import (
    StrictJsonError,
    parse_json_bytes,
    read_regular_file_bytes,
)
from invarlock.evidence_receipt import (
    SIGNED_RECEIPT_FORMAT_V1,
    SIGNED_RECEIPT_FORMAT_V2,
    SIGNED_RECEIPT_SIGNATURE_FORMAT,
    _validate_receipt_verdict,
)

DSSE_PAYLOAD_TYPE = "application/vnd.in-toto+json"
_DIGEST_RE = re.compile(r"sha256:[a-f0-9]{64}\Z")
_IDENTITY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}\Z")
_MAX_JSON_BYTES = 4 * 1024 * 1024
_NATIVE_RECEIPTS = (SIGNED_RECEIPT_FORMAT_V1, SIGNED_RECEIPT_FORMAT_V2)


class AcceptanceAttestationError(ValueError):
    """Raised when an attestation cannot be safely created."""


def _canonical_json_bytes(value: object) -> bytes:
    try:
        return (
            json.dumps(
                value,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise AcceptanceAttestationError(
            f"attestation value is not canonical JSON: {exc}"
        ) from exc


def _digest(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _normalized_digest(value: object, *, label: str) -> str:
    normalized = value.strip().lower() if isinstance(value, str) else ""
    if _DIGEST_RE.fullmatch(normalized) is None:
        raise AcceptanceAttestationError(f"{label} must be a sha256:... digest")
    return normalized


def _safe_identity(value: object, *, label: str) -> str:
    normalized = value.strip() if isinstance(value, str) else ""
    if _IDENTITY_RE.fullmatch(normalized) is None:
        raise AcceptanceAttestationError(f"{label} is invalid")
    return normalized


def _load_object(path: Path, *, label: str) -> tuple[bytes, dict[str, Any]]:
    try:
        raw = read_regular_file_bytes(path, label=label, max_bytes=_MAX_JSON_BYTES)
        value = parse_json_bytes(raw, label=label)
    except StrictJsonError as exc:
        raise AcceptanceAttestationError(str(exc)) from exc
    if not isinstance(value, dict):
        raise AcceptanceAttestationError(f"{label} must be a JSON object")
    return raw, value


def _load_private_key(path: Path) -> ed25519.Ed25519PrivateKey:
    try:
        raw = read_regular_file_bytes(
            path, max_bytes=64 * 1024, label="attestation signing key"
        )
        key = serialization.load_pem_private_key(raw, password=None)
    except (StrictJsonError, TypeError, ValueError) as exc:
        raise AcceptanceAttestationError(
            f"could not load attestation signing key: {exc}"
        ) from exc
    if not isinstance(key, ed25519.Ed25519PrivateKey):
        raise AcceptanceAttestationError("attestation signing key must be Ed25519")
    return key


def _load_public_key(
    value: Path | bytes | ed25519.Ed25519PublicKey,
) -> ed25519.Ed25519PublicKey:
    if isinstance(value, ed25519.Ed25519PublicKey):
        return value
    try:
        raw = (
            read_regular_file_bytes(
                value, max_bytes=64 * 1024, label="recipient public key"
            )
            if isinstance(value, Path)
            else value
        )
        key = serialization.load_pem_public_key(raw)
    except (StrictJsonError, TypeError, ValueError) as exc:
        raise AcceptanceAttestationError(
            f"could not load recipient public key: {exc}"
        ) from exc
    if not isinstance(key, ed25519.Ed25519PublicKey):
        raise AcceptanceAttestationError("recipient public key must be Ed25519")
    return key


def _dsse_pae(payload_type: str, payload: bytes) -> bytes:
    type_bytes = payload_type.encode("utf-8")
    return (
        b"DSSEv1 "
        + str(len(type_bytes)).encode("ascii")
        + b" "
        + type_bytes
        + b" "
        + str(len(payload)).encode("ascii")
        + b" "
        + payload
    )


def _receipt_public_key(signature: object) -> ed25519.Ed25519PublicKey:
    if not isinstance(signature, dict):
        raise AcceptanceAttestationError("receipt signature is invalid")
    if set(signature) != {"format", "algorithm", "public_key", "value"}:
        raise AcceptanceAttestationError("receipt signature fields are invalid")
    if signature.get("format") != SIGNED_RECEIPT_SIGNATURE_FORMAT:
        raise AcceptanceAttestationError("receipt signature format is invalid")
    if signature.get("algorithm") != "ed25519":
        raise AcceptanceAttestationError("receipt signature algorithm is invalid")
    public_block = signature.get("public_key")
    public_value = (
        public_block.get("value")
        if isinstance(public_block, dict) and public_block.get("encoding") == "pem"
        else None
    )
    try:
        if not isinstance(public_value, str):
            raise ValueError("missing PEM value")
        loaded = serialization.load_pem_public_key(public_value.encode("ascii"))
    except (TypeError, ValueError) as exc:
        raise AcceptanceAttestationError(
            f"receipt public key is invalid: {exc}"
        ) from exc
    if not isinstance(loaded, ed25519.Ed25519PublicKey):
        raise AcceptanceAttestationError("receipt public key must be Ed25519")
    return loaded


def _authenticate_receipt(
    receipt: object,
) -> tuple[dict[str, Any], str, str]:
    if not isinstance(receipt, dict) or set(receipt) != {"statement", "signature"}:
        raise AcceptanceAttestationError("embedded receipt fields are invalid")
    statement = receipt.get("statement")
    signature = receipt.get("signature")
    if not isinstance(statement, dict):
        raise AcceptanceAttestationError("embedded receipt statement is invalid")
    if set(statement) != {
        "format",
        "pack_manifest_digest",
        "anchors",
        "verifier",
        "verdict",
    }:
        raise AcceptanceAttestationError(
            "embedded receipt statement fields are invalid"
        )
    if statement.get("format") not in _NATIVE_RECEIPTS:
        raise AcceptanceAttestationError("embedded receipt format is unsupported")
    verifier = statement.get("verifier")
    if not isinstance(verifier, dict) or set(verifier) != {
        "identity",
        "signing_key_fingerprint",
        "trust_profile_digest",
    }:
        raise AcceptanceAttestationError("embedded receipt verifier is invalid")
    identity = _safe_identity(
        verifier.get("identity"), label="embedded receipt verifier identity"
    )
    recorded_fingerprint = _normalized_digest(
        verifier.get("signing_key_fingerprint"),
        label="embedded receipt verifier fingerprint",
    )
    trust_profile_digest = verifier.get("trust_profile_digest")
    if trust_profile_digest is not None:
        _normalized_digest(
            trust_profile_digest,
            label="embedded receipt trust-profile digest",
        )
    if errors := _validate_receipt_verdict(statement.get("verdict")):
        raise AcceptanceAttestationError("; ".join(errors))
    public_key = _receipt_public_key(signature)
    derived_fingerprint = public_key_fingerprint(public_key)
    if derived_fingerprint != recorded_fingerprint:
        raise AcceptanceAttestationError(
            "embedded receipt fingerprint does not match its public key"
        )
    encoded_signature = signature.get("value") if isinstance(signature, dict) else None
    try:
        if not isinstance(encoded_signature, str):
            raise ValueError("signature value is invalid")
        signature_bytes = base64.b64decode(encoded_signature, validate=True)
        verify_ed25519_signature(
            public_key, signature_bytes, _canonical_json_bytes(statement)
        )
    except (InvalidSignature, TypeError, ValueError) as exc:
        raise AcceptanceAttestationError(
            "embedded receipt signature verification failed"
        ) from exc
    return statement, identity, derived_fingerprint


def _authenticated_statement(
    envelope_path: Path,
    trusted_public_keys: Mapping[str, Path | bytes | ed25519.Ed25519PublicKey],
) -> tuple[dict[str, Any], str]:
    _raw, envelope = _load_object(Path(envelope_path), label="DSSE envelope")
    if set(envelope) != {"payloadType", "payload", "signatures"}:
        raise AcceptanceAttestationError("DSSE envelope fields are invalid")
    if envelope.get("payloadType") != DSSE_PAYLOAD_TYPE:
        raise AcceptanceAttestationError("DSSE payload type is invalid")
    signatures = envelope.get("signatures")
    if not isinstance(signatures, list) or len(signatures) != 1:
        raise AcceptanceAttestationError(
            "DSSE envelope must contain exactly one signature"
        )
    signature = signatures[0]
    if not isinstance(signature, dict) or set(signature) != {"keyid", "sig"}:
        raise AcceptanceAttestationError("DSSE signature fields are invalid")
    keyid = _normalized_digest(signature.get("keyid"), label="DSSE signer key ID")
    encoded_payload = envelope.get("payload")
    encoded_signature = signature.get("sig")
    if not isinstance(encoded_payload, str) or not isinstance(encoded_signature, str):
        raise AcceptanceAttestationError("DSSE base64 fields are invalid")
    try:
        payload = base64.b64decode(encoded_payload, validate=True)
        signature_bytes = base64.b64decode(encoded_signature, validate=True)
    except ValueError as exc:
        raise AcceptanceAttestationError("DSSE base64 fields are invalid") from exc
    parsed = parse_json_bytes(payload, label="in-toto Statement")
    if not isinstance(parsed, dict):
        raise AcceptanceAttestationError("in-toto Statement must be a JSON object")
    statement = parsed
    if payload != _canonical_json_bytes(statement):
        raise AcceptanceAttestationError("in-toto Statement must use canonical JSON")
    key_material = trusted_public_keys.get(keyid)
    if key_material is None:
        raise AcceptanceAttestationError(
            "DSSE signer key is unavailable from recipient trust anchors"
        )
    public_key = _load_public_key(key_material)
    if public_key_fingerprint(public_key) != keyid:
        raise AcceptanceAttestationError(
            "recipient public key does not match DSSE key ID"
        )
    try:
        verify_ed25519_signature(
            public_key,
            signature_bytes,
            _dsse_pae(DSSE_PAYLOAD_TYPE, payload),
        )
    except InvalidSignature as exc:
        raise AcceptanceAttestationError("DSSE signature verification failed") from exc
    return statement, keyid
