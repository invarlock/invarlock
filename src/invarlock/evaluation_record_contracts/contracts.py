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


def _container_budget(
    item: Any, remaining: int, ancestors: set[int]
) -> tuple[int, int | None]:
    """Return a negative budget on rejection and an ID only for pending children."""
    kind = type(item)
    if kind not in (dict, list):
        return -1, None
    count = len(item)
    remaining -= 2 + count
    # Every child needs at least one byte, even before dictionary keys.
    if remaining < count:
        return -1, None
    if not count:
        return remaining, None
    identity = id(item)
    if identity in ancestors:
        return -1, None
    if kind is list and count >= 16 and all(map(is_, map(type, item), repeat(int))):
        # Token ID arrays have a common upper bound. Charge each position
        # at the widest possible signed width.
        if remaining < 2 * count:
            return -1, None
        bits = max(min(item).bit_length(), max(item).bit_length())
        return remaining - count * ((bits * 30103) // 100000 + 2), None
    return remaining, identity


def _fits_canonical_buffer(value: Any, remaining: int) -> bool:
    """Conservatively size a plain JSON subtree, stopping at the buffer bound."""
    # A record can start directly on its entries. Count each key with its value.
    ancestors: set[int] = set()
    stack: list[tuple[Iterator[tuple[Any, Any]], bool, int]] = []
    entries: Iterator[tuple[Any, Any]]
    keyed = type(value) is dict
    if keyed:
        remaining -= 2 + len(value)
        if remaining < len(value):
            return False
        ancestors.add(id(value))
        entries = iter(value.items())
    else:
        entries = iter(((None, value),))
    while True:
        for key, item in entries:
            if keyed:
                if type(key) is not str:
                    return False
                remaining -= 6 * len(key) + 3
                if remaining < 0:
                    return False
            kind = type(item)
            if kind is str:
                # Control characters require six bytes; other Unicode uses at most
                # four UTF-8 bytes. Quotes add two bytes.
                remaining -= 6 * len(item) + 2
            elif item is None or kind is bool:
                # Only false needs five bytes. Both true and null need four.
                remaining -= 5 if item is False else 4
            elif kind is int:
                # 30103 / 100000 is an upper bound on log10(2).
                remaining -= (item.bit_length() * 30103) // 100000 + 1 + (item < 0)
            elif kind is float and math.isfinite(item):
                remaining -= 32
            else:
                remaining, identity = _container_budget(item, remaining, ancestors)
                if identity is not None:
                    # Resume this iterator after the child is exhausted.
                    ancestors.add(identity)
                    stack.append((entries, keyed, identity))
                    keyed = kind is dict
                    entries = iter(item.items()) if keyed else enumerate(item)
                    break
            if remaining < 0:
                return False
        else:
            if not stack:
                return True
            entries, keyed, identity = stack.pop()
            ancestors.remove(identity)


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


def _canonical_chunks(value: Any) -> Iterator[bytes]:
    """Encode bounded subtrees quickly and stream larger plain JSON containers.

    Composite buffers use a conservative 64 KiB bound. Large individual strings
    and unusual Python types retain the standard encoder's allocation behavior.
    """
    encoder = json.JSONEncoder(
        allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )

    active: set[int] = set()
    stack: list[tuple[Iterator[tuple[bool, Any]], int | None]] = [
        (iter(((False, value),)), None)
    ]
    try:
        while stack:
            iterator, parent = stack[-1]
            try:
                raw, item = next(iterator)
            except StopIteration:
                stack.pop()
                if parent is not None:
                    active.remove(parent)
                continue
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
            if identity in active:
                raise ValueError("Circular reference detected")
            active.add(identity)
            stack.append((_container_parts(item, encoder), identity))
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
