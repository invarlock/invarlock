"""Bounded JSON encoding, schema checks and errors shared by judge validators."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from typing import Any, NoReturn

from jsonschema import Draft202012Validator

from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.public_contracts import (
    load_judge_measurement_plan_schema,
    load_judge_measurements_schema,
)

PLAN_MAX_BYTES = 64 * 1024 * 1024
MEASUREMENTS_MAX_BYTES = 384 * 1024 * 1024
JUDGE_REQUEST_MAX_BYTES = 1024 * 1024


class JudgeMeasurementContractError(ValueError):
    """A judge plan or retained-measurement relationship is invalid."""


def _fail(message: str) -> NoReturn:
    raise JudgeMeasurementContractError(message)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _text_sha256(text: str) -> str:
    return _sha256(text.encode("utf-8"))


def canonical_payload(value: object) -> bytes:
    """Return the compact canonical bytes used by judge contract digests."""

    return canonical_json_bytes(value, newline=False)


def _encode_bounded_canonical(
    value: object, maximum: int, label: str, output: bytearray | None
) -> None:
    """Check the byte limit as we encode, retaining chunks only when requested."""

    encoder = json.JSONEncoder(
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    size = 0
    try:
        for chunk in encoder.iterencode(value):
            encoded = chunk.encode("utf-8")
            size += len(encoded)
            if size > maximum:
                _fail(f"{label} exceeds the {maximum}-byte limit")
            if output is not None:
                output.extend(encoded)
    except JudgeMeasurementContractError:
        raise
    except (TypeError, ValueError) as exc:
        raise JudgeMeasurementContractError(f"{label} is not canonical JSON") from exc


def _bounded_canonical(value: object, maximum: int, label: str) -> None:
    _encode_bounded_canonical(value, maximum, label, None)


def _bounded_canonical_payload(value: object, maximum: int, label: str) -> bytes:
    result = bytearray()
    _encode_bounded_canonical(value, maximum, label, result)
    return bytes(result)


def _resolve_string_fields(schema: dict[str, Any]) -> None:
    """Expand plain local string references in a freshly loaded validator copy.

    Visit only schema positions, never instance data such as const or enum.
    Leave other reference scopes, siblings and complex definitions to jsonschema.
    """
    fields = {
        f"#/$defs/{name}": field
        for name, field in schema["$defs"].items()
        if name in {"identifier", "sha256", "artifact_digest"}
        and isinstance(field, dict)
        and field.get("type") == "string"
        and field.keys() <= {"type", "pattern", "minLength", "maxLength"}
    }

    def visit(node: Any) -> None:
        if not isinstance(node, dict) or "$id" in node or "$schema" in node:
            return
        if node.keys() == {"$ref"} and node["$ref"] in fields:
            field = fields[node["$ref"]]
            node.clear()
            node.update(field)
            return
        for child in node.get("properties", {}).values():
            visit(child)
        if "items" in node:
            visit(node["items"])
        for option in node.get("oneOf", ()):
            visit(option)

    for child in schema["properties"].values():
        visit(child)


@lru_cache(maxsize=2)
def _validator(kind: str) -> Draft202012Validator:
    if kind == "plan":
        schema = load_judge_measurement_plan_schema()
    elif kind == "measurements":
        schema = load_judge_measurements_schema()
    else:
        raise AssertionError(f"unknown validator kind: {kind}")
    _resolve_string_fields(schema)
    return Draft202012Validator(schema)


def _validate_schema(value: dict[str, Any], kind: str) -> None:
    error = next(_validator(kind).iter_errors(value), None)
    if error is not None:
        path = "/".join(str(part) for part in error.absolute_path)
        location = f" at {path}" if path else ""
        _fail(f"judge {kind} contract is invalid{location}: {error.message[:240]}")


def _require_integer(value: Any, label: str) -> None:
    if type(value) is not int:
        _fail(f"{label} must be an integer")
