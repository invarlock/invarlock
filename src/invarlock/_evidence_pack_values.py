"""Scalar, digest and canonical JSON values shared by evidence-pack contracts."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from invarlock._numeric import finite_float
from invarlock.evidence_pack_json import _parse_object_bytes

_DIGEST_RE = re.compile(r"sha256:[a-f0-9]{64}\Z")
MAX_RECORDS = 10_000


class EvidencePackError(ValueError):
    """Raised when canonical evidence is malformed or inconsistent."""


def canonical_json_bytes(value: object, *, newline: bool = True) -> bytes:
    try:
        suffix = "\n" if newline else ""
        return (
            json.dumps(
                value,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            + suffix
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise EvidencePackError(f"value is not canonical JSON: {exc}") from exc


def sha256_digest(payload: bytes) -> str:
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def normalize_digest(value: str, *, label: str) -> str:
    normalized = value.strip().lower() if isinstance(value, str) else ""
    if _DIGEST_RE.fullmatch(normalized) is None:
        raise EvidencePackError(f"{label} must be a sha256:... digest")
    return normalized


def parse_json_object(payload: bytes, *, label: str) -> dict[str, Any]:
    return _parse_object_bytes(payload, EvidencePackError, label=label)


def _finite_number(value: object, *, label: str) -> float:
    result = finite_float(value)
    if result is None:
        raise EvidencePackError(f"{label} must be a finite number")
    return result
