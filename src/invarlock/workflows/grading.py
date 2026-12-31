"""Deterministic checks on frozen, untrusted answer text."""

import json
import re
import unicodedata
from collections import deque
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from fractions import Fraction
from typing import Any

from invarlock.evidence_pack_json import parse_json_bytes

from .contracts import Doc, encode, require


def decode_answer(text: str) -> Any:
    """Require the same UTF-8 scalar values as the signed reference."""
    value = parse_json_bytes(text.encode(), label="model answer")
    if "\\u" in text:
        # JSON decoders can accept an isolated escaped surrogate even when
        # the input bytes were UTF-8. Check all fields before comparing any.
        encode(value)
    return value


def bounded_decimal(token: str, *, max_exponent: int = 128) -> Fraction:
    # Schema or JSON decoding already checked number syntax. Bound expansion
    # before constructing any power of ten, including for a zero coefficient.
    require(len(token) <= 128 and token == token.strip(), "invalid decimal literal")
    exponent = token.lower().partition("e")[2]
    require(
        not exponent or abs(int(exponent)) <= max_exponent, "decimal exponent too large"
    )
    return Fraction(token)


def validate_decimals(rule: Doc) -> None:
    require(
        all(abs(bounded_decimal(v)) <= 10**15 for v in rule["values"])
        and 0 <= bounded_decimal(rule["tolerance"]) <= 10**15,
        "decimal outside numeric rule limits",
    )


def numeric_issue(rule: Doc, text: str, value: Doc) -> str | None:
    """Check a strictly decoded object. Recover the number token only after validation."""
    if (
        set(value) != {"value", "unit"}
        or type(value["value"]) not in (int, float)
        or not isinstance(value["unit"], str)
    ):
        return "numeric_format"
    if value["unit"] != rule["unit"]:
        return "unit_mismatch"
    n = len(rule["values"]) if rule["operation"] == "mean" else 1
    if rule.get("arithmetic") == "decimal-v1":
        # Use the identical text whose shape, uniqueness and finite numbers
        # were just checked. Never reconstruct digits from a binary float.
        token = json.loads(text, parse_float=str, parse_int=str)["value"]
        try:
            observed = bounded_decimal(token)
        except ValueError:
            return "numeric_range"
        scale = 10 ** rule["places"]
        exact = sum(map(bounded_decimal, rule["values"]), Fraction()) / n
        rounded = Fraction(round(exact * scale), scale)
        passed = abs(observed - rounded) <= bounded_decimal(rule["tolerance"])
    else:
        # Replay the original numeric method on its decoded JSON values.
        with localcontext(Context(prec=64, rounding=ROUND_HALF_EVEN)):
            total = sum((Decimal(str(x)) for x in rule["values"]), Decimal())
            expected = (total / n if rule["operation"] == "mean" else total).quantize(
                Decimal(1).scaleb(-rule["places"])
            )
            passed = abs(Decimal(str(value["value"])) - expected) <= Decimal(
                str(rule["tolerance"])
            )
    return None if passed else "outside_tolerance"


def _structured(rule: Doc, answer: Doc) -> bool:
    expected = rule["expected"]
    if set(expected) != set(answer):
        return False
    for key, actual in answer.items():
        target = expected[key]
        if key in rule["unordered"]:
            if not isinstance(actual, list) or sorted(map(encode, actual)) != sorted(
                map(encode, target)
            ):
                return False
        elif encode(actual) != encode(target):
            return False
    return True


def _direct_negations(text: str, terms: set[str]) -> bool:
    """Recognize only adjacent English negations. Punctuation breaks the phrase."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    if len(terms) <= 8 and not any(term in normalized for term in terms):
        return True
    history: deque[str] = deque(["", "", ""], maxlen=3)
    for match in re.finditer(r"\w+|[^\s\w]", normalized):
        word = match.group()
        if word in terms:
            previous, left, right = history
            if right in {"cannot", "no"}:
                prefix = left
            elif (
                right == "not"
                and left
                in {
                    "do",
                    "does",
                    "did",
                    "can",
                    "will",
                    "would",
                    "is",
                    "are",
                    "was",
                    "were",
                }
            ) or (left == "not" and right in {"a", "an"}):
                prefix = previous
            else:
                return False
            if prefix in {"not", "no", "never", "cannot"}:
                return False
        history.append(word)
    return True


def text_checks(rule: Doc, text: str) -> Doc:
    count = len(text.split())
    cites = re.findall(r"\[([^\[\]]+)\]", text)
    return {
        "word_count": count,
        "word_range": rule.get("min_words", 1) <= count <= rule["max_words"],
        "required": all(k in text for k in rule["required"]),
        "forbidden_absent": not any(k in text for k in rule["forbidden"]),
        "direct_negations": "negated_only" not in rule
        or _direct_negations(text, set(rule["negated_only"])),
        "citations": not rule["sources"]
        or (bool(cites) and set(cites) <= set(rule["sources"])),
    }


def grade(rule: Doc, text: str, session: Doc, *, details: Doc | None = None) -> int:
    kind = rule["kind"]
    if kind == "text":
        checks = text_checks(rule, text)
        if details is not None and ("min_words" in rule or "negated_only" in rule):
            details["text_checks"] = checks
        return int(all(value for key, value in checks.items() if key != "word_count"))
    if kind == "state":
        return int(
            not session["invalid"]
            and text == rule["answer"]
            and session["state"] == rule["goal"]
            and set(rule["required_writes"]) <= set(session["writes"])
        )
    try:
        value = decode_answer(text)
    except (ValueError, RecursionError, OverflowError):
        return 0
    if not isinstance(value, dict):
        return 0
    if kind == "structured":
        return int(_structured(rule, value))
    return int(kind == "numeric" and numeric_issue(rule, text, value) is None)
