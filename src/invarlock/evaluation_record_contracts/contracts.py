"""Closed contracts and bounded I/O for captured evaluation records."""

from __future__ import annotations

import hashlib
import importlib.resources
import json
import math
from collections.abc import Iterator
from functools import lru_cache
from itertools import repeat
from operator import is_
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jsonschema import Draft202012Validator

from invarlock.evaluation_record_contracts.record_items import RecordValidator
from invarlock.evaluation_record_contracts.validation_limits import (
    check_record_counts,
    format_validation_error,
)
from invarlock.evidence_pack_json import parse_json_bytes, read_regular_file_bytes

if TYPE_CHECKING:
    from jsonschema.protocols import Validator

MAX_INPUT_BYTES = 128 * 1024 * 1024
MAX_RECORDS = 50000
_CANONICAL_BUFFER_BYTES = 65536


class EvaluationRecordsError(ValueError):
    """Expected record validation, capacity, adapter, or safe I/O failure."""


def _integer_vector_budget(items: list[Any], remaining: int) -> int | None:
    """Bound a token ID array using the widest possible signed integer."""
    if len(items) < 16 or not all(map(is_, map(type, items), repeat(int))):
        return None
    if remaining < 2 * len(items):
        return -1
    bits: int = max(min(items).bit_length(), max(items).bit_length())
    return remaining - len(items) * ((bits * 30103) // 100000 + 2)


def _fits_canonical_buffer(value: Any, remaining: int) -> bool:
    """Conservatively size a plain JSON subtree, stopping at the buffer bound."""
    # Each active container owns the iterator to resume after its children.
    # Popping the most recent entry also clears its cycle guard.
    parents: dict[int, tuple[Iterator[tuple[Any, Any]], bool]] = {}
    entries: Iterator[tuple[Any, Any]] = iter(((None, value),))
    keyed = False
    while True:
        for key, item in entries:
            if keyed:
                if type(key) is not str:
                    return False
                remaining -= 6 * len(key) + 3
            kind = type(item)
            if kind is str:
                # Control characters require six bytes; other Unicode uses at most
                # four UTF-8 bytes. Quotes add two bytes.
                remaining -= 6 * len(item) + 2
            elif item is None or kind is bool:
                remaining -= 5 if item is False else 4
            elif kind is int:
                # 30103 / 100000 is an upper bound on log10(2).
                remaining -= (item.bit_length() * 30103) // 100000 + 1 + (item < 0)
            elif kind is float and math.isfinite(item):
                remaining -= 32
            elif kind is dict or kind is list:
                count = len(item)
                remaining -= 2 + count
                identity = id(item)
                # Even before keys, each child needs at least one byte.
                if remaining < count or identity in parents:
                    return False
                if (
                    kind is list
                    and (budget := _integer_vector_budget(item, remaining)) is not None
                ):
                    remaining = budget
                elif count:
                    parents[identity] = entries, keyed
                    keyed = kind is dict
                    entries = iter(item.items()) if keyed else enumerate(item)
                    break
            else:
                return False
            if remaining < 0:
                return False
        else:
            if not parents:
                return True
            _, (entries, keyed) = parents.popitem()


def _container_parts(
    item: Any, encoder: json.JSONEncoder
) -> Iterator[tuple[bool, Any]]:
    if type(item) is dict:
        yield True, b"{"
        for index, key in enumerate(sorted(item)):
            if index:
                yield True, b","
            yield True, encoder.encode(key).encode("utf-8")
            yield True, b":"
            yield False, item[key]
        yield True, b"}"
    else:
        yield True, b"["
        for index, child in enumerate(item):
            if index:
                yield True, b","
            yield False, child
        yield True, b"]"


def _canonical_chunks(value: Any, *, newline: bool = True) -> Iterator[bytes]:
    """Encode bounded subtrees quickly and stream larger plain JSON containers.

    Composite buffers use a conservative 64 KiB bound. Large individual strings
    and unusual Python types retain the standard encoder's allocation behavior.
    """
    encoder = json.JSONEncoder(
        allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )

    parents: dict[int, Iterator[tuple[bool, Any]]] = {}
    parts: Iterator[tuple[bool, Any]] = iter(((False, value),))
    try:
        while True:
            for raw, item in parts:
                if raw:
                    yield item
                    continue
                kind = type(item)
                # Exact integers use decimal JSON spelling, including streamed token
                # IDs. Booleans and integer subclasses stay with the JSON encoder.
                if kind is int:
                    yield str(item).encode("ascii")
                    continue
                # Plain scalars already encode as one chunk. Keep iterencode's
                # diagnostics for nonfinite floats and unusual Python types.
                if (
                    kind is str
                    or kind is bool
                    or item is None
                    or (kind is float and math.isfinite(item))
                    or _fits_canonical_buffer(item, _CANONICAL_BUFFER_BYTES)
                ):
                    yield encoder.encode(item).encode("utf-8")
                    continue
                if kind not in (dict, list) or (
                    kind is dict and any(type(key) is not str for key in item)
                ):
                    for chunk in encoder.iterencode(item):
                        yield chunk.encode("utf-8")
                    continue
                identity = id(item)
                if identity in parents:
                    raise ValueError("Circular reference detected")
                parents[identity] = parts
                parts = _container_parts(item, encoder)
                break
            else:
                if not parents:
                    break
                _, parts = parents.popitem()
        if newline:
            yield b"\n"
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise EvaluationRecordsError(f"value is not canonical JSON: {exc}") from exc


def digest(value: Any) -> str:
    hasher = hashlib.sha256()
    for chunk in _canonical_chunks(value):
        hasher.update(chunk)
    return "sha256:" + hasher.hexdigest()


@lru_cache(maxsize=6)
def _validator(name: str) -> Validator:
    schema = parse_json_bytes(
        importlib.resources.files("invarlock")
        .joinpath(
            "_data",
            "contracts",
            {
                "run": "evaluation_run.schema.json",
                "case_set": "evaluation_case_set.schema.json",
                "policy": "comparison_policy.schema.json",
                "comparison": "multi_metric_comparison.schema.json",
                "evaluator_export": "evaluator_export.schema.json",
            }[name],
        )
        .read_bytes(),
        label="evaluation record schema",
    )
    if name in {"run", "case_set"}:
        return RecordValidator(schema)
    return Draft202012Validator(schema)


def validate(value: Any, name: str) -> None:
    """Always encode caller-owned data afresh, including after mutation."""
    _validate_document(value, name, canonical=None)


def _validate_document(value: Any, name: str, *, canonical: bytes | None) -> None:
    """Use the current canonical encoding when the reader just produced it."""
    try:
        check_record_counts(value, name, max_records=MAX_RECORDS)
        limit = MAX_INPUT_BYTES
        size = 0
        chunks = _canonical_chunks(value) if canonical is None else (canonical,)
        for chunk in chunks:
            size += len(chunk)
            if size > limit:
                raise EvaluationRecordsError(f"{name} exceeds the {limit} byte limit")
        error = next(_validator(name).iter_errors(value), None)
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise EvaluationRecordsError(f"invalid {name}: {exc}") from exc
    if error is not None:
        raise EvaluationRecordsError(format_validation_error(error, name))


def read_json(path: str | Path, *, max_bytes: int = MAX_INPUT_BYTES) -> Any:
    try:
        return parse_json_bytes(
            read_regular_file_bytes(
                Path(path), label="evaluation input", max_bytes=max_bytes
            ),
            label="evaluation input",
        )
    except (ValueError, OSError, RecursionError) as exc:
        raise EvaluationRecordsError(str(exc)) from exc


__all__ = [
    "EvaluationRecordsError",
    "MAX_INPUT_BYTES",
    "MAX_RECORDS",
    "digest",
    "read_json",
    "validate",
]
