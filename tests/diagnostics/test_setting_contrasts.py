"""Four matched settings describe case changes without changing policy."""

from fractions import Fraction

import pytest

from invarlock.diagnostics import paired_settings


def test_match_by_id_and_keep_threshold_crossings_separate_from_interactions():
    result = paired_settings(
        iter([("b", "no", 0), ("a", "yes", -0.1)]),
        [("a", "yes", 0), ("b", "no", 0.2)],
        [("b", "no", 0.1), ("a", "yes", 0.1)],
        [("a", "yes", 0.2), ("b", "no", 0.4)],
        limit=0.2,
    )
    assert list(result) == ["a", "b"]
    assert result == {
        "a": {"joint_only": True, "interaction": Fraction(0)},
        "b": {"joint_only": False, "interaction": Fraction(1, 10)},
    }


def test_large_shared_loss_cancels_exactly_and_preserves_negative_interaction():
    base = 2**60
    control = [("x", "yes", base)]
    a = [("x", "yes", base + 2)]
    b = [("x", "yes", base + 3)]
    joint = [("x", "yes", base + 4)]
    result = paired_settings(control, a, b, joint, limit=base + 4)
    assert result["x"]["joint_only"] is True
    assert result["x"]["interaction"] == -1
    assert isinstance(result["x"]["interaction"], Fraction)
    for limit in (base, base + 2, base + 3, base + 5):
        assert not paired_settings(control, a, b, joint, limit=limit)["x"]["joint_only"]


@pytest.mark.parametrize(
    "rows",
    [
        None,
        [],
        [None],
        [("x", "yes")],
        [("x", "yes", 0), ("x", "yes", 1)],
        [("x", "yes", 0), ("extra", "yes", 0)],
        [("X", "yes", 0)],
        [("x", "Yes", 0)],
        [("", "yes", 0)],
        [("x", " ", 0)],
        [(1, "yes", 0)],
        [("x", None, 0)],
    ],
)
def test_incomplete_or_mismatched_cases_are_rejected(rows):
    arm = [("x", "yes", 0)]
    with pytest.raises(ValueError):
        paired_settings(arm, arm, rows, arm, limit=1)


@pytest.mark.parametrize("value", [None, True, "1", float("nan"), float("-inf")])
def test_loss_and_limit_require_finite_python_numbers(value):
    arm = [("x", "yes", 0)]
    with pytest.raises(ValueError):
        paired_settings(arm, arm, arm, [("x", "yes", value)], limit=1)
    with pytest.raises(ValueError):
        paired_settings(arm, arm, arm, arm, limit=value)


def test_empty_schedule_cannot_hide_a_crossing():
    with pytest.raises(ValueError):
        paired_settings([], [], [], [], limit=1)
