"""Lossless native values and per-case evidence for batch evaluator mappings."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from datetime import date, datetime, timedelta
from enum import Enum
from typing import Any, cast
from uuid import UUID

from invarlock.evaluation_record_contracts.contracts import EvaluationRecordsError
from invarlock.evaluation_records.capture_facts import (
    capture_tags,
    merge_capture_scores,
    optional_native_object,
)


def native_json(value: Any, *, depth: int, max_records: int) -> Any:
    if depth > 64:
        raise EvaluationRecordsError("evaluator value exceeds maximum nesting")

    def convert(item: Any) -> Any:
        return native_json(item, depth=depth + 1, max_records=max_records)

    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise EvaluationRecordsError("evaluator values must be finite")
        return value
    if isinstance(value, Enum):
        return convert(value.value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise EvaluationRecordsError("evaluator objects require string keys")
        return {key: convert(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) > max_records:
            raise EvaluationRecordsError("evaluator array exceeds record limit")
        return [convert(item) for item in value]
    return _sdk_value(value, convert)


def _sdk_value(value: Any, convert: Callable[[Any], Any]) -> Any:
    """Use only supported serialization protocols, in native precedence order."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: convert(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if type(value).__module__.startswith("trulens.") and isinstance(
        getattr(type(value), "model_fields", None), dict
    ):
        # TruLens overrides model_dump with a JSON utility whose kwargs differ
        # from Pydantic's. Read its declared serializable fields directly; its
        # excluded runtime futures are deliberately not evidence.
        return {
            name: convert(getattr(value, name))
            for name, field in type(value).model_fields.items()
            if field.exclude is not True
        }
    if callable(getattr(value, "model_dump", None)):
        return convert(value.model_dump(mode="python"))
    # Scalar numpy values occur in pandas tables; preserve their scalar type.
    if type(value).__module__.startswith("numpy") and callable(
        getattr(value, "item", None)
    ):
        return convert(value.item())
    raise EvaluationRecordsError(
        f"unsupported evaluator value type: {type(value).__name__}"
    )


def _obj(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvaluationRecordsError(f"{label} requires an object")
    return value


def _id(value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > 4096:
        raise EvaluationRecordsError(
            "evaluator row requires an independent nonempty string ID"
        )
    return value


def _number(value: Any, label: str) -> float:
    try:
        valid = type(value) in (int, float, bool) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise EvaluationRecordsError(
            f"{label} requires a finite numeric or boolean score"
        )
    return float(value)


def _scores(value: Any) -> dict[str, float]:
    return {_id(key): _number(item, key) for key, item in _obj(value, "scores").items()}


def _error(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str) and value:
        return value
    if isinstance(value, dict):
        for key in ("message", "error_message", "msg"):
            if isinstance(value.get(key), str) and value[key]:
                return cast(str, value[key])
    raise EvaluationRecordsError("native error requires a nonempty message")


def _same_json(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's bool/integer equivalence."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _same_json(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _same_json(a, b) for a, b in zip(left, right, strict=True)
        )
    return bool(left == right)


def _alias(value: Mapping[str, Any], names: tuple[str, ...], label: str) -> Any:
    """Select equivalent source fields only when their recorded values agree."""
    present = [value[name] for name in names if name in value]
    if not present:
        return None
    selected = present[0]
    if any(not _same_json(item, selected) for item in present[1:]):
        raise EvaluationRecordsError(f"{label} aliases conflict")
    return selected


def _record(
    native: dict[str, Any],
    *,
    ident: Any,
    input_value: Any,
    output: Any,
    expected: Any = None,
    scores: dict[str, float] | None = None,
    error: Any = None,
    summary: Any = None,
) -> dict[str, Any]:
    metadata = optional_native_object(native.get("metadata"), "native metadata")
    record = {
        "id": _id(ident),
        "input": input_value,
        "expected": expected,
        "output": output,
        "scores": scores if scores is not None else {},
        "error": _error(error),
        "metadata": capture_tags(metadata),
        "context": {"upstream_record": native},
    }
    record["scores"] = merge_capture_scores(record["scores"], metadata)
    if summary:
        record["context"]["upstream_summary"] = summary
    for owner in (native, metadata):
        for key in ("likelihood", "invarlock_likelihood"):
            if key in owner:
                if "likelihood" in record and not _same_json(
                    record["likelihood"], owner[key]
                ):
                    raise EvaluationRecordsError(
                        "conflicting explicit likelihood evidence"
                    )
                record["likelihood"] = owner[key]
    return record
