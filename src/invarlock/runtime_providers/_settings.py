"""Scalar setting checks shared by the built-in runtime providers."""

import re
from collections.abc import Mapping

from invarlock.core.runtime_provider.types import JSONScalar

_SHA256 = re.compile(r"^[a-f0-9]{64}$")


def required_integer(
    settings: Mapping[str, JSONScalar], name: str, *, positive: bool
) -> int:
    value = settings.get(name)
    minimum = 1 if positive else 0
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        label = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be a {label} integer")
    return value


def required_text(settings: Mapping[str, JSONScalar], name: str) -> str:
    value = settings.get(name)
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or any(ord(character) < 32 for character in value)
    ):
        raise ValueError(f"{name} must be a non-empty trimmed printable string")
    return value


def required_digest(settings: Mapping[str, JSONScalar], name: str) -> str:
    value = required_text(settings, name)
    if _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase sha256 digest")
    return value
