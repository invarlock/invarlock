"""Scalar, digest and canonical JSON values shared by evidence-pack contracts."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable
from functools import cache
from typing import Any, cast

from invarlock._numeric import finite_float
from invarlock.evidence_pack_json import _parse_object_bytes

_DIGEST_RE = re.compile(r"sha256:[a-f0-9]{64}\Z")
MAX_RECORDS = 10_000


class EvidencePackError(ValueError):
    """Raised when canonical evidence is malformed or inconsistent."""


_NATIVE = os.environ.get("INVARLOCK_NATIVE_CANONICAL", "0")


class NativeEncoderError(RuntimeError):
    """An operational failure, distinct from a malformed model response."""


@cache
def _native_encoder() -> Callable[[object, bool], bytes | None]:
    from importlib import import_module
    from importlib.machinery import EXTENSION_SUFFIXES
    from importlib.util import find_spec

    if _NATIVE != "1":
        raise NativeEncoderError("INVARLOCK_NATIVE_CANONICAL must be 0 or 1")
    name = "_invarlock_canonical"
    try:
        spec = find_spec(name)
        if (
            not spec
            or not spec.origin
            or not spec.origin.endswith(tuple(EXTENSION_SUFFIXES))
        ):
            raise ImportError
        module = import_module(name)
        api = getattr(module, "API_VERSION", None)
        encode = getattr(module, "encode", None)
    except Exception:
        raise NativeEncoderError(
            "The requested native canonical encoder is unavailable"
        ) from None
    if type(api) is not int or api != 1 or not callable(encode):
        raise NativeEncoderError("Incompatible native canonical encoder")
    try:
        probe = encode({"z": 1.0, "a": [True, None]}, True)
    except Exception:
        raise NativeEncoderError("Native canonical encoder failed its probe") from None
    if type(probe) is not bytes or probe != b'{"a":[true,null],"z":1.0}\n':
        raise NativeEncoderError("Invalid native canonical encoder result")
    return cast(Callable[[object, bool], bytes | None], encode)


def canonical_json_bytes(value: object, *, newline: bool = True) -> bytes:
    if _NATIVE != "0":
        encode = _native_encoder()
        # Evaluate unusual truth-valued arguments only once in the reference path.
        if type(newline) is bool:
            try:
                payload = encode(value, newline)
            except UnicodeEncodeError:
                # Reproduce the reference error for invalid Unicode. If the
                # reference accepts it, the selected encoder itself failed.
                _reference_bytes(value, newline)
                raise NativeEncoderError("Native canonical encoder failed") from None
            except Exception:
                raise NativeEncoderError("Native canonical encoder failed") from None
            if payload is not None:
                if type(payload) is not bytes:
                    raise NativeEncoderError("Invalid native canonical encoder result")
                return payload
    return _reference_bytes(value, newline)


def _reference_bytes(value: object, newline: bool) -> bytes:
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
