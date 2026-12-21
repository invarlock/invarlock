"""Reuse field checks across a closed array of evaluation records or cases."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from jsonschema.validators import extend

if TYPE_CHECKING:
    from jsonschema.protocols import Validator

_Check = Callable[[Any], bool]


def _scalar_check(rule: Any) -> _Check | None:
    if not isinstance(rule, dict):
        return None
    if rule == {"type": "number"}:
        # Booleans and numeric subclasses need Draft's type checker.
        return lambda x: type(x) is int or type(x) is float
    if rule.get("type") != "string":
        return None
    if rule.keys() == {"type", "maxLength"}:
        maximum = rule["maxLength"]
        return lambda x: type(x) is str and len(x) <= maximum
    if rule.keys() == {"type", "minLength", "maxLength", "pattern"}:
        minimum, maximum = rule["minLength"], rule["maxLength"]
        pattern = re.compile(rule["pattern"])
        return lambda x: (
            type(x) is str
            and minimum <= len(x) <= maximum
            and pattern.search(x) is not None
        )
    return None


def _field_check(rule: Any) -> _Check | None:
    if not isinstance(rule, dict):
        return None
    if rule.keys() == {"anyOf"}:
        choices = rule["anyOf"]
        if len(choices) == 2 and choices[1] == {"type": "null"}:
            non_null = _scalar_check(choices[0])
            if non_null is not None:
                return lambda x: x is None or non_null(x)
        return None
    if (
        rule.keys() != {"type", "additionalProperties", "maxProperties"}
        or rule["type"] != "object"
    ):
        return _scalar_check(rule)

    member = _scalar_check(rule["additionalProperties"])
    if member is None:
        return None
    maximum = rule["maxProperties"]
    return lambda values: (
        type(values) is dict
        and len(values) <= maximum
        and all(type(key) is str and member(value) for key, value in values.items())
    )


def _row_check(items: Any) -> _Check | None:
    """Only the exact required shape qualifies. Optional fields use full descent."""
    if (
        not isinstance(items, dict)
        or items.keys() != {"type", "properties", "required", "additionalProperties"}
        or items["type"] != "object"
        or items["additionalProperties"] is not False
    ):
        return None
    required = frozenset(items["required"])
    properties = items["properties"]
    if not required <= properties.keys():
        return None
    fields = []
    for key, rule in properties.items():
        if key not in required or rule == {}:
            continue
        check = _field_check(rule)
        if check is None:
            return None
        fields.append((key, check))
    return lambda row: (
        type(row) is dict
        and len(row) == len(required)
        and all(type(key) is str for key in row)
        and row.keys() == required
        and all(check(row[key]) for key, check in fields)
    )


def _items(
    validator: Draft202012Validator,
    items: Any,
    rows: Any,
    schema: dict[str, Any],
) -> Iterator[ValidationError]:
    """Check each row afresh. Draft owns all diagnostics and unsupported shapes."""
    if (
        type(rows) is list
        and schema.get("type") == "array"
        and schema.keys() == {"type", "items", "minItems", "maxItems"}
    ):
        check = _row_check(items)
        if check is not None:
            for index in range(len(rows)):
                row = rows[index]
                if not check(row):
                    yield from validator.descend(row, items, path=index)
            return
    yield from Draft202012Validator.VALIDATORS["items"](validator, items, rows, schema)


RecordValidator: type[Validator] = extend(Draft202012Validator, {"items": _items})
