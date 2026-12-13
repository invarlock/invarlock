"""Select deterministic JSON Schema errors and bound user-facing diagnostics."""

from __future__ import annotations

from collections.abc import Mapping

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

MAX_DIAGNOSTIC_CHARS = 2400


def first_schema_error(
    value: object, schema: Mapping[str, object]
) -> ValidationError | None:
    """Select the lexically first path, retaining validator order for ties."""
    return min(
        Draft202012Validator(schema).iter_errors(value),
        key=lambda error: tuple(str(part) for part in error.absolute_path),
        default=None,
    )


def abbreviate(text: str, limit: int = MAX_DIAGNOSTIC_CHARS) -> str:
    if len(text) <= limit:
        return text
    marker = " ... [truncated] ... "
    head = (limit - len(marker)) // 2
    tail = limit - len(marker) - head
    return text[:head] + marker + text[-tail:]


def format_schema_error(
    error: ValidationError, prefix: str, *, root: str = "<root>"
) -> str:
    """Bound the returned diagnostic, including long property names and reasons."""
    path_limit = MAX_DIAGNOSTIC_CHARS // 3
    location = ""
    for part in error.absolute_path:
        separator = "." if location else ""
        location = abbreviate(
            location + separator + abbreviate(str(part), path_limit), path_limit
        )
    heading = abbreviate(f"{prefix} {location or root}: ", MAX_DIAGNOSTIC_CHARS // 2)
    return heading + abbreviate(error.message, MAX_DIAGNOSTIC_CHARS - len(heading))


def schema_issue(value: object, schema: Mapping[str, object], label: str) -> str | None:
    error = first_schema_error(value, schema)
    return format_schema_error(error, f"{label} at") if error is not None else None


def field_issue(error: ValidationError, label: str) -> str:
    """For closed profiles show the field and rule, never the rejected value."""
    location = ".".join(map(str, error.absolute_path)) or "<root>"
    # Missing field names come from the schema. Other reasons can quote input.
    reason = (
        error.message
        if error.validator == "required"
        else f"{error.validator} constraint"
    )
    return abbreviate(f"{label} at {location}: {reason}")
