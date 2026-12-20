"""Local contrasts for matched cases, independent of scoring and acceptance."""

from collections.abc import Iterable
from fractions import Fraction
from math import isfinite
from typing import TypedDict

_Rows = Iterable[tuple[str, str, int | float]]


class _Contrast(TypedDict):
    joint_only: bool
    interaction: Fraction


def _number(value: int | float) -> Fraction:
    if type(value) is int:
        return Fraction(value)
    if type(value) is not float or not isfinite(value):
        raise ValueError("Expected a finite integer or float for each loss and limit")
    return Fraction(str(value))


def _index(rows: _Rows) -> dict[str, tuple[str, Fraction]]:
    if not isinstance(rows, Iterable):
        raise ValueError("Each setting needs an iterable of cases")
    cases = {}
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError("Expected a (case ID, target, loss) row")
        case_id, target, loss = row
        if not all(isinstance(s, str) and s.strip() for s in (case_id, target)):
            raise ValueError("Each case needs a nonempty ID and target")
        if case_id in cases:
            raise ValueError(f"Duplicate case {case_id}")
        cases[case_id] = target, _number(loss)
    return cases


def paired_settings(
    control: _Rows,
    a_only: _Rows,
    b_only: _Rows,
    joint: _Rows,
    *,
    limit: int | float,
) -> dict[str, _Contrast]:
    """Compare four sets of (case ID, target, loss) rows by exact ID and target.

    Use one loss scale and one shared reference across all settings. A case
    crosses the limit only jointly if the other three losses are strictly
    below it. Interaction is joint minus A minus B plus control, calculated
    exactly from decimal spellings. This local result has no decision authority.
    """
    threshold = _number(limit)
    settings = [_index(rows) for rows in (control, a_only, b_only, joint)]
    ids = settings[0].keys()
    if not ids or any(cases.keys() != ids for cases in settings[1:]):
        raise ValueError("All four settings need the same nonempty case set")

    result: dict[str, _Contrast] = {}
    for key in sorted(ids):
        if len({cases[key][0] for cases in settings}) != 1:
            raise ValueError(f"Target differs for case {key}")
        base, a, b, both = (cases[key][1] for cases in settings)
        result[key] = {
            "joint_only": max(base, a, b) < threshold <= both,
            "interaction": (both - a) - (b - base),
        }
    return result
