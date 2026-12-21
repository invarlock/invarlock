"""Strict YAML decoding and schema validation for evaluation requests."""

from __future__ import annotations

import math
import re
from collections import deque
from typing import Any, cast

import jsonschema
import yaml

from invarlock._schema_diagnostics import (
    MAX_DIAGNOSTIC_CHARS,
    abbreviate,
    field_issue,
    first_schema_error,
)
from invarlock.public_contracts import (
    CAPTURED_EVALUATION_REQUEST_FORMAT_VERSION,
    load_captured_evaluation_request_schema,
    load_evaluation_request_schema,
)

MAX_EVALUATION_REQUEST_NODES = 10_000
MAX_EVALUATION_REQUEST_DEPTH = 64

_JSON_INTEGER_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)$")
_JSON_FLOAT_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_FORBIDDEN_INCLUDE_KEYS = frozenset(
    {"include", "includes", "include_file", "include_files", "extends", "ref"}
)


class EvaluationRequestError(ValueError):
    """Raised when an evaluation request is ambiguous, unsafe, or invalid."""


class _StrictRequestYamlLoader(yaml.SafeLoader):
    """Safe YAML loader with unambiguous JSON-compatible scalar semantics."""


def _construct_mapping(
    loader: _StrictRequestYamlLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key_node, value_node in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge" or key_node.value == "<<":
            raise EvaluationRequestError("request YAML merge keys are not allowed")
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str) or not key:
            raise EvaluationRequestError(
                "request YAML object keys must be non-empty strings"
            )
        if key in result:
            raise EvaluationRequestError(f"request YAML has duplicate key {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


def _construct_bool(_loader: _StrictRequestYamlLoader, node: yaml.ScalarNode) -> bool:
    if node.value not in {"true", "false"}:
        raise EvaluationRequestError(
            "request YAML booleans must use lowercase true or false"
        )
    return bool(node.value == "true")


def _construct_int(_loader: _StrictRequestYamlLoader, node: yaml.ScalarNode) -> int:
    if _JSON_INTEGER_RE.fullmatch(node.value) is None:
        raise EvaluationRequestError(
            "request YAML integers must use canonical JSON syntax"
        )
    return int(node.value)


def _construct_float(_loader: _StrictRequestYamlLoader, node: yaml.ScalarNode) -> float:
    if _JSON_FLOAT_RE.fullmatch(node.value) is None:
        raise EvaluationRequestError("request YAML numbers must use finite JSON syntax")
    value = float(node.value)
    if not math.isfinite(value):
        raise EvaluationRequestError("request YAML numbers must be finite")
    return value


def _construct_null(_loader: _StrictRequestYamlLoader, node: yaml.ScalarNode) -> None:
    if node.value != "null":
        raise EvaluationRequestError("request YAML nulls must use lowercase null")
    return None


_StrictRequestYamlLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping,
)
for _tag, _constructor in (
    ("tag:yaml.org,2002:bool", _construct_bool),
    ("tag:yaml.org,2002:int", _construct_int),
    ("tag:yaml.org,2002:float", _construct_float),
    ("tag:yaml.org,2002:null", _construct_null),
):
    _StrictRequestYamlLoader.add_constructor(_tag, _constructor)


def _scan_yaml_limits_and_features(text: str) -> None:
    collection_starts = (
        yaml.tokens.BlockMappingStartToken,
        yaml.tokens.BlockSequenceStartToken,
        yaml.tokens.FlowMappingStartToken,
        yaml.tokens.FlowSequenceStartToken,
    )
    collection_ends = (
        yaml.tokens.BlockEndToken,
        yaml.tokens.FlowMappingEndToken,
        yaml.tokens.FlowSequenceEndToken,
    )
    node_count = 0
    depth = 0
    try:
        for token in yaml.scan(text):
            if isinstance(token, (yaml.tokens.AliasToken, yaml.tokens.AnchorToken)):
                raise EvaluationRequestError(
                    "request YAML aliases and anchors are not allowed"
                )
            if isinstance(token, (yaml.tokens.TagToken, yaml.tokens.DirectiveToken)):
                raise EvaluationRequestError(
                    "request YAML explicit tags and directives are not allowed"
                )
            if isinstance(token, collection_starts):
                node_count += 1
                depth += 1
                if depth > MAX_EVALUATION_REQUEST_DEPTH:
                    raise EvaluationRequestError(
                        "request exceeds the 64-level nesting limit"
                    )
            elif isinstance(token, collection_ends):
                depth = max(0, depth - 1)
            elif isinstance(token, yaml.tokens.ScalarToken):
                node_count += 1
            if node_count > MAX_EVALUATION_REQUEST_NODES:
                raise EvaluationRequestError("request exceeds the 10,000-node limit")
    except EvaluationRequestError:
        raise
    except (RecursionError, yaml.YAMLError) as exc:
        raise EvaluationRequestError(
            f"request YAML could not be scanned: {exc}"
        ) from exc


def _load_yaml(payload: bytes) -> Any:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EvaluationRequestError("request must be UTF-8 encoded") from exc
    _scan_yaml_limits_and_features(text)
    try:
        return yaml.load(text, Loader=_StrictRequestYamlLoader)
    except EvaluationRequestError:
        raise
    except (RecursionError, yaml.YAMLError) as exc:
        raise EvaluationRequestError(
            f"request YAML could not be decoded: {exc}"
        ) from exc


def _reject_include_directives(value: Any) -> None:
    captured = isinstance(value, dict) and (
        value.get("format_version") == CAPTURED_EVALUATION_REQUEST_FORMAT_VERSION
    )
    pending: list[tuple[tuple[str, ...], Any]] = [((), value)]
    while pending:
        path, current = pending.pop()
        # Hosted configuration is retained declaration data. These fields never
        # resolve files or extend the surrounding request.
        if captured and path in {
            ("comparison", "baseline", "service_identity", "configuration"),
            ("comparison", "subject", "service_identity", "configuration"),
        }:
            continue
        if isinstance(current, dict):
            for key, child in current.items():
                if isinstance(key, str) and key.lower() in _FORBIDDEN_INCLUDE_KEYS:
                    raise EvaluationRequestError(
                        "request YAML include directives are not allowed"
                    )
                pending.append(((*path, key), child))
        elif isinstance(current, list):
            pending.extend((path, child) for child in current)


def _schema_error_message(error: jsonschema.ValidationError, filename: str) -> str:
    label = f"request does not match {filename}"
    if "service_identity" in error.absolute_path:
        return field_issue(error, label)
    pending = deque([error])
    details: dict[str, None] = {}
    prefix = f"{label}: "
    length = len(prefix)
    while pending:
        candidate = pending.popleft()
        path = ".".join(map(str, candidate.absolute_path))
        # Report the rule instead of reproducing a whole comparison object.
        match candidate.validator, candidate.validator_value:
            case ("anyOf" | "oneOf", _) if candidate.context:
                reason = "not valid under any of the allowed alternatives"
            case ("not", {"required": fields}):
                reason = "incompatible fields: " + ", ".join(fields)
            case _:
                reason = abbreviate(candidate.message)
        detail = f"{path}: {reason}" if path else reason
        if detail not in details:
            length += len(detail) + (2 if details else 0)
            details[detail] = None
            if length > MAX_DIAGNOSTIC_CHARS:
                break
        pending.extend(candidate.context)
    return abbreviate(prefix + "; ".join(details))


def _validate_schema(value: Any, *, captured: bool = False) -> dict[str, Any]:
    if captured:
        schema = load_captured_evaluation_request_schema()
        filename = "evaluation_request_v2.schema.json"
    else:
        schema = load_evaluation_request_schema()
        filename = "evaluation_request.schema.json"
    error = first_schema_error(value, schema)
    if error is not None:
        raise EvaluationRequestError(_schema_error_message(error, filename))
    return cast(dict[str, Any], value)
