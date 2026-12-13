"""Checked conversion of numeric evidence and policy values."""

import math


def finite_float(value: object) -> float | None:
    """Accept JSON numbers representable as finite floats, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        result = float(value)
    except OverflowError:  # An integer may be wider than a runtime measurement.
        return None
    return result if math.isfinite(result) else None
