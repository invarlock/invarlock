"""Small, versioned deterministic scorers shared by evaluation paths."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from decimal import Context, Decimal, InvalidOperation, localcontext
from typing import Any

from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.evidence_pack_json import parse_json_bytes

KINDS = (
    "exact_match",
    "normalized_match",
    "numeric_tolerance",
    "json_fields",
    "json_exact",
    "token_f1",
)
SCORER_VERSION = "1.0.0"
UNICODE_VERSION = unicodedata.unidata_version


class MetricError(ValueError):
    """Invalid scoring configuration or unusable reference material."""


class UnsupportedScoringEnvironment(MetricError):
    """Valid scoring intent cannot execute on this host."""

    reason = "unsupported_scoring_environment"


class InvalidScoringReference(MetricError):
    """A deterministic scorer cannot use the submitted reference."""


def require_scoring_environment(
    kind: str, configuration: dict[str, Any], *, unicode_version: str | None = None
) -> None:
    version = (
        unicodedata.unidata_version if unicode_version is None else unicode_version
    )
    if (
        kind in ("normalized_match", "token_f1")
        and configuration["unicode_version"] != version
    ):
        raise UnsupportedScoringEnvironment(
            f"{kind} requires Unicode {configuration['unicode_version']!r}; "
            f"this runtime provides {version}. "
            "Use a runtime with the policy's Unicode version."
        )


def validate_configuration(
    kind: str, configuration: dict[str, Any], *, portable: bool = False
) -> None:
    allowed = {
        "exact_match": set(),
        "normalized_match": {"casefold", "unicode_version"},
        "token_f1": {"casefold", "unicode_version"},
        "numeric_tolerance": {"absolute", "relative"},
        "json_fields": {"fields"},
        "json_exact": set(),
    }
    if kind not in allowed or set(configuration) - allowed[kind]:
        raise MetricError(f"unsupported configuration for {kind!r}")
    if kind in ("normalized_match", "token_f1"):
        if "unicode_version" not in configuration:
            raise MetricError(f"{kind} requires an explicit unicode_version")
        if portable:
            version = configuration["unicode_version"]
            if (
                not isinstance(version, str)
                or re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version) is None
            ):
                raise MetricError("invalid portable Unicode scoring configuration")
        else:
            require_scoring_environment(kind, configuration)
    if "casefold" in configuration and not isinstance(configuration["casefold"], bool):
        raise MetricError("casefold must be a boolean")
    if kind == "numeric_tolerance":
        _validate_tolerances(configuration)
    if kind == "json_fields":
        _validate_json_fields(configuration.get("fields"))


def _validate_tolerances(configuration: dict[str, Any]) -> None:
    for key in ("absolute", "relative"):
        if key in configuration:
            value = configuration[key]
            try:
                valid = isinstance(value, (int, float)) and _number(value) >= 0
            except (ValueError, OverflowError):
                valid = False
            if not valid:
                raise MetricError(
                    f"{key} tolerance must be a finite nonnegative number"
                )


def _validate_json_fields(fields: object) -> None:
    if (
        not isinstance(fields, list)
        or not fields
        or len(fields) > 100
        or any(not isinstance(p, str) or not p.startswith("/") for p in fields)
    ):
        raise MetricError("json_fields requires 1–100 JSON pointer fields")
    if len(set(fields)) != len(fields):
        raise MetricError("JSON pointer fields must be unique")
    for pointer in fields:
        for component in pointer.split("/")[1:]:
            if "~" in component.replace("~0", "").replace("~1", ""):
                raise MetricError("invalid JSON pointer escape")


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise InvalidScoringReference(
            "text scorer requires string expected and output values"
        )
    return value


def _normalize(value: str, configuration: dict[str, Any]) -> str:
    result = unicodedata.normalize("NFKC", value)
    if configuration.get("casefold", True):
        result = result.casefold()
    return " ".join(result.split())


def _number(value: Any) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError("not a numeric value")
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("not a decimal number") from exc
    if (
        not result.is_finite()
        or len(result.as_tuple().digits) > 256
        or abs(result.adjusted()) > 1000
    ):
        raise ValueError(
            "numeric values require at most 256 digits and an adjusted exponent within ±1000"
        )
    return result


def _json(value: Any) -> Any:
    return (
        parse_json_bytes(value.encode(), label="structured output")
        if isinstance(value, str)
        else value
    )


def _pointer(value: Any, pointer: str) -> Any:
    for component in pointer.split("/")[1:]:
        key = component.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict):
            value = value[key]
        elif isinstance(value, list) and key.isdecimal() and str(int(key)) == key:
            value = value[int(key)]
        else:
            raise KeyError(pointer)
    return value


def score(
    kind: str, expected: Any, output: Any, configuration: dict[str, Any] | None = None
) -> float:
    """Return one bounded score; invalid references fail, invalid answers score zero."""
    return agreement(kind, expected, output, configuration or {})


def agreement(
    kind: str, expected: Any, output: Any, configuration: dict[str, Any]
) -> float:
    """Pure built-in agreement on one reference and one retained value.

    Shared by scoring and descriptive tallies. No registry, extensions, execution
    provider, thresholds, aggregation or policy decision are involved.
    """
    validate_configuration(kind, configuration)
    if kind == "numeric_tolerance":
        return _numeric_agreement(expected, output, configuration)
    if kind == "json_exact":
        return _json_agreement(expected, output)
    if kind == "json_fields":
        return _field_agreement(expected, output, configuration["fields"])
    target = _text(expected)
    if not isinstance(output, str):
        return 0.0
    if kind == "exact_match":
        return float(target == output)
    target, output = (
        _normalize(target, configuration),
        _normalize(output, configuration),
    )
    if kind == "normalized_match":
        return float(target == output)
    wanted, observed = Counter(target.split()), Counter(output.split())
    denominator = sum(wanted.values()) + sum(observed.values())
    return 2 * sum((wanted & observed).values()) / denominator if denominator else 1.0


def _numeric_agreement(
    expected: Any, output: Any, configuration: dict[str, Any]
) -> float:
    try:
        numeric_target = _number(expected)
    except (ValueError, OverflowError) as exc:
        raise InvalidScoringReference("numeric reference must be finite") from exc
    try:
        numeric_output = _number(output)
    except (ValueError, OverflowError):
        return 0.0
    with localcontext(Context(prec=4096)):
        return float(
            abs(numeric_output - numeric_target)
            <= max(
                _number(configuration.get("absolute", 0)),
                _number(configuration.get("relative", 0)) * abs(numeric_target),
            )
        )


def _json_agreement(expected: Any, output: Any) -> float:
    try:
        reference_bytes = canonical_json_bytes(_json(expected))
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise InvalidScoringReference(
            "JSON reference must be a valid finite JSON value"
        ) from exc
    try:
        return float(canonical_json_bytes(_json(output)) == reference_bytes)
    except (ValueError, TypeError, OverflowError, RecursionError):
        return 0.0


def _field_agreement(expected: Any, output: Any, fields: list[str]) -> float:
    try:
        reference = _json(expected)
        targets = [_pointer(reference, p) for p in fields]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise InvalidScoringReference(
            "reference must contain every configured JSON field"
        ) from exc
    try:
        structured_output = _json(output)
    except (ValueError, TypeError):
        return 0.0
    matches = 0
    for pointer, field_target in zip(fields, targets, strict=True):
        try:
            answer = _pointer(structured_output, pointer)
        except (KeyError, IndexError, TypeError):
            continue
        # A JSON escape can parse into a lone surrogate. Keep failures of
        # the reference separate from an unencodable answer field.
        try:
            target_bytes = canonical_json_bytes(field_target)
        except (ValueError, TypeError, OverflowError, RecursionError) as exc:
            raise InvalidScoringReference(
                "JSON reference field must be a valid finite JSON value"
            ) from exc
        try:
            matches += canonical_json_bytes(answer) == target_bytes
        except (ValueError, TypeError, OverflowError, RecursionError):
            continue
    return matches / len(targets)


def captured_output_available(kind: str, output: Any) -> bool:
    """Whether a captured answer supplies the facts required by this scorer.

    This is availability, not correctness: empty text and malformed numeric/JSON
    answers still reach the scorer. JSON null is itself a valid JSON value.
    Keep the pure scorer's zero-for-invalid-answer contract separate from the
    captured comparison's requirement to account for unavailable observations.
    """
    if kind in ("exact_match", "normalized_match", "token_f1"):
        return isinstance(output, str)
    if kind == "numeric_tolerance":
        return output is not None
    return True


__all__ = [
    "KINDS",
    "SCORER_VERSION",
    "UNICODE_VERSION",
    "MetricError",
    "InvalidScoringReference",
    "UnsupportedScoringEnvironment",
    "require_scoring_environment",
    "score",
    "validate_configuration",
]
