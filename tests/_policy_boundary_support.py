"""Acceptance properties over legal neighboring policies on fixed evidence."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from decimal import Decimal

import pytest

type Boundary = int | float | Decimal


def check_boundaries(
    centers: Mapping[str, Boundary],
    accepts: Callable[[dict[str, Boundary]], bool],
    *,
    relaxing_down: set[str],
) -> None:
    single = {}
    for key, center in centers.items():
        points: list[Boundary]
        if isinstance(center, Decimal):
            quantum = Decimal("0.000000000000001")
            points = [center - quantum, center, center + quantum]
        elif isinstance(center, int):
            points = [center - 1, center, center + 1]
        else:
            points = [
                math.nextafter(center, -math.inf),
                center,
                math.nextafter(center, math.inf),
            ]
        outcomes = [accepts({key: point}) for point in points]
        # Monotonicity alone also permits an always-accepting, disabled gate.
        # These centers are exact active boundaries with all other gates relaxed.
        expected = [True, True, False] if key in relaxing_down else [False, True, True]
        assert outcomes == expected, (key, "boundary enforcement", outcomes, expected)
        relaxed = list(reversed(outcomes)) if key in relaxing_down else outcomes
        assert all(not a or b for a, b in zip(relaxed, relaxed[1:], strict=False)), key
        single[key] = points, outcomes
    for left, right in itertools.combinations(single, 2):
        left_values, left_outcomes = single[left]
        right_values, right_outcomes = single[right]
        for i, j in itertools.product(range(3), repeat=2):
            changes = {left: left_values[i], right: right_values[j]}
            if changes.get("subject_minimum", -math.inf) > changes.get(
                "subject_maximum", math.inf
            ):
                with pytest.raises(ValueError, match="minimum exceeds maximum"):
                    accepts(changes)
                continue
            assert accepts(changes) == (left_outcomes[i] and right_outcomes[j]), changes
