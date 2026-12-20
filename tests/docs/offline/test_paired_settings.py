"""Execute the four-setting recipe exactly as published."""

from fractions import Fraction

import pytest

from tests.docs.offline.commands import block


@pytest.fixture(scope="module")
def compare():
    source = block("docs/user-guide/diagnostics.md", "def paired_settings(", "python")
    scope = {}
    exec(source, scope)
    return scope["paired_settings"]


def test_crossing_includes_equality_and_is_distinct_from_interaction(compare):
    result = compare(
        [("a", "yes", -0.1), ("b", "no", 0)],
        [("b", "no", 0.2), ("a", "yes", 0)],
        [("a", "yes", 0.1), ("b", "no", 0.1)],
        [("a", "yes", 0.2), ("b", "no", 0.4)],
        limit=0.2,
    )
    assert result == {
        "a": {"joint_only": True, "interaction": 0},
        "b": {"joint_only": False, "interaction": Fraction(1, 10)},
    }


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [("x", "yes", 0), ("x", "yes", 1)],
        [("X", "yes", 0)],
        [("x", "Yes", 0)],
        [("", "yes", 0)],
        [("x", " ", 0)],
        [("x", "yes", None)],
        [("x", "yes", True)],
        [("x", "yes", float("nan"))],
        [("x", "yes", float("-inf"))],
    ],
)
def test_incomplete_or_mismatched_cases_stop_the_recipe(compare, rows):
    arm = [("x", "yes", 0)]
    with pytest.raises(ValueError):
        compare(arm, arm, rows, arm, limit=1)


def test_empty_schedule_or_infinite_limit_cannot_hide_a_crossing(compare):
    with pytest.raises(ValueError):
        compare([], [], [], [], limit=1)
    arm = [("x", "yes", 0)]
    with pytest.raises(ValueError):
        compare(arm, arm, arm, arm, limit=float("inf"))
