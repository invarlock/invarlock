"""Opening reservations bound initial concurrency independently of later turns."""

import pytest

from invarlock.workflows.opening_capacity import opening_capacity


@pytest.mark.parametrize("bad", [True, 0, -1, 1.5])
def test_invalid_rendered_counts_are_not_free_slots(bad):
    model = {"batch_size": 2, "output": 10, "batch_tokens": 32}
    with pytest.raises(ValueError, match="opening"):
        opening_capacity([1, bad], model, 2)


def test_invalid_frame_limit_cannot_report_negative_concurrency():
    model = {"batch_size": 2, "output": 10, "batch_tokens": 32}
    with pytest.raises(ValueError, match="frame"):
        opening_capacity([1], model, -1)
    assert opening_capacity([1], model, 0)["max_opening_concurrency"] == 0


def test_cap_demand_survives_frame_and_token_limits():
    counts = [21, 8, 3, 1, 4]
    model = {"batch_size": 4, "output": 10, "batch_tokens": 38}
    assert opening_capacity(counts, model, 4) == {
        "max_opening_concurrency": 3,
        "shortest_opening_tokens_at_cap": 56,
    }
    assert opening_capacity(counts, model, 2) == {
        "max_opening_concurrency": 2,
        "shortest_opening_tokens_at_cap": 56,
    }
    assert counts == [21, 8, 3, 1, 4]


@pytest.mark.parametrize("count", [0, 1, 127])
def test_short_queue_has_no_full_width_estimate(count):
    model = {"batch_size": 128, "output": 2048, "batch_tokens": 262144}
    assert opening_capacity([1] * count, model, 128) == {
        "max_opening_concurrency": count,
        "shortest_opening_tokens_at_cap": None,
    }


def test_wide_queue_reserves_output_for_every_session():
    counts = [30000] * 30000 + [2048] * 512
    model = {"batch_size": 512, "output": 2048, "batch_tokens": 1048576}
    assert opening_capacity(counts, model, 512) == {
        "max_opening_concurrency": 256,
        "shortest_opening_tokens_at_cap": 2097152,
    }
    model["batch_tokens"] -= 1
    assert opening_capacity(counts, model, 512)["max_opening_concurrency"] == 255
    model["batch_tokens"] = 4194304
    assert opening_capacity(counts, model, 512)["max_opening_concurrency"] == 512
