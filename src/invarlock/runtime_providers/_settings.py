"""Scalar setting checks shared by the built-in runtime providers."""

from collections.abc import Mapping

from invarlock.core.runtime_provider.types import JSONScalar


def required_integer(
    settings: Mapping[str, JSONScalar], name: str, *, positive: bool
) -> int:
    value = settings.get(name)
    minimum = 1 if positive else 0
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        label = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be a {label} integer")
    return value
