"""Small validation preflights and bounded diagnostics; no contract dependencies."""

from __future__ import annotations

from typing import Any

from jsonschema.exceptions import ValidationError

from invarlock._schema_diagnostics import field_issue, format_schema_error


def check_record_counts(value: Any, name: str, *, max_records: int) -> None:
    """Reject excessive known schedule lists without encoding their contents.

    Missing or malformed containers remain the closed schema's responsibility.
    The caller supplies the current record ceiling; this adds no separate limit.
    """
    if not isinstance(value, dict):
        return
    field = {"run": "records", "case_set": "cases"}.get(name)
    if field is None:
        return
    records = value.get(field)
    if isinstance(records, list) and len(records) > max_records:
        raise ValueError(
            f"{field} is too long: {len(records)} records; maximum {max_records}"
        )


def format_validation_error(error: ValidationError, name: str) -> str:
    if "service_identity" in error.absolute_path:
        return field_issue(error, f"invalid {name}")
    return format_schema_error(error, f"invalid {name}", root="")
