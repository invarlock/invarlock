"""Synthetic opening lengths, independent of signing or model execution."""

from collections import Counter

from examples.workflow_review.generate import _opening_padding


def _profile(size):
    return Counter(_opening_padding(i, size, True) for i in range(size))


def test_quickstart_remains_single_long_opening():
    for size in (14, 8736):
        assert _opening_padding(0, size, False) == ("context ", 20899)
        assert all(_opening_padding(i, size, False)[1] == 0 for i in range(1, size))


def test_full_original_openings_unchanged():
    expected = [686] * 1010 + [1600] * 892 + [5300] * 108 + [17000] * 5 + [20899]
    assert [_opening_padding(i, 2016, True) for i in range(2016)] == [
        ("context ", words) for words in expected
    ]


def test_full_override_scales_both_middle_and_tail():
    assert _profile(8736) == {
        ("ctx ", 686): 4377,
        ("ctx ", 1600): 3865,
        ("ctx ", 5300): 468,
        ("ctx ", 17000): 22,
        ("ctx ", 20899): 4,
    }


def test_small_full_override_includes_largest_opening():
    assert _profile(1) == {("context ", 20899): 1}
    assert _profile(2) == {("context ", 686): 1, ("context ", 20899): 1}
    assert _profile(14) == {
        ("context ", 686): 7,
        ("context ", 1600): 6,
        ("context ", 20899): 1,
    }
