import math

import numpy as np
import pytest

from invarlock.diagnostics import (
    DiagnosticInputError,
    canonical_observation_bytes,
    moe_drop_observation,
)


def test_drop_only_mass_and_magnitude():
    before = [[0.5, 0.25], [0.0, 0.75]]
    after = [[0.5, 0.0], [0.0, 0.0]]
    obs = moe_drop_observation(before, after, expert_output_l2=[[100, 4], [0, 2]])
    assert obs["dropped_assignments"] == 2
    assert obs["lost_gate_mass"] == {
        "total": 1,
        "mean": 0.5,
        "maximum": 0.75,
        "last": 0.75,
    }
    assert obs["dropped_output_l2"] == {"total": 6, "mean": 3, "maximum": 4, "last": 2}
    assert obs["weighted_output_l2"] == {
        "total": 2.5,
        "mean": 1.25,
        "maximum": 1.5,
        "last": 1.5,
    }
    assert canonical_observation_bytes(obs).endswith(b"\n")
    missing = moe_drop_observation(before, after)
    assert missing["lost_gate_mass"] == obs["lost_gate_mass"]
    assert missing["weighted_output_l2"] is missing["dropped_output_l2"] is None
    assert missing["input_sha256"] != obs["input_sha256"]


@pytest.mark.parametrize(
    ("a", "b", "c"),
    [
        ([1], [1], None),
        ([[0.5]], [[0.3]], None),
        ([[1]], [[0, 1]], None),
        ([[-1]], [[0]], None),
        ([[1.1]], [[0]], None),
        ([[1]], [[0]], [[-1]]),
        ([[1]], [[0]], [[np.nan]]),
        ([[1]], [[0]], [[1, 2]]),
        ([[0.5, 0.5]], [[0, 0]], [[1e308, 1e308]]),
    ],
)
def test_invalid_drop(a, b, c):
    with pytest.raises(DiagnosticInputError):
        moe_drop_observation(a, b, expert_output_l2=c)


def test_all_kept_or_multiple_drops():
    z = moe_drop_observation([[0, 0.5]], [[0, 0.5]], expert_output_l2=[[0, 20]])
    assert z["dropped_assignments"] == z["weighted_output_l2"]["total"] == 0
    z = moe_drop_observation([[0.2, 0.3]], [[0, 0]], expert_output_l2=[[10, 10]])
    assert z["lost_gate_mass"]["last"] == 0.5
    assert z["weighted_output_l2"]["mean"] == 5


def test_weighted_drops_round_after_summing_across_slots_and_tokens():
    tiny = math.ulp(0.0)
    with np.errstate(all="raise"):
        settings = np.geterr()
        result = moe_drop_observation(
            [[0.25] * 4, [0.25, 0.25, 0.5, 1.0]],
            np.zeros((2, 4)),
            expert_output_l2=np.full((2, 4), tiny),
        )
        assert np.geterr() == settings
    assert result["weighted_output_l2"] == {
        "total": 3 * tiny,
        "mean": 2 * tiny,
        "maximum": 2 * tiny,
        "last": 2 * tiny,
    }


def test_weighted_drop_total_keeps_subnormal_contributions_from_separate_tokens():
    tiny = math.ulp(0.0)
    # A large retained expert must contribute nothing, even on the exact path.
    result = moe_drop_observation(
        [[0.25, 0.75]] * 4,
        [[0, 0.75]] * 4,
        expert_output_l2=[[tiny, 1e308]] * 4,
    )
    assert result["weighted_output_l2"] == {
        "total": tiny,
        "mean": 0.0,
        "maximum": 0.0,
        "last": 0.0,
    }


@pytest.mark.parametrize("order", ["C", "F"])
def test_smallest_gate_product_breaks_ties_before_each_summary_rounds(order):
    tiny = math.ulp(0.0)
    # The middle token and the total each exceed a rounding midpoint only by
    # products of the smallest subnormals. Dividing the rounded total by three
    # would incorrectly round the mean up as well.
    gates = np.array([[1, 0.5, tiny], [1, 1, tiny], [1, 0.5, 0]], order=order)
    norms = np.array([[1, 2.0**-53, tiny]] * 3, order=order)
    with np.errstate(all="raise"):
        result = moe_drop_observation(
            gates, np.zeros_like(gates), expert_output_l2=norms
        )
    assert result["weighted_output_l2"] == {
        "total": math.nextafter(3.0, math.inf),
        "mean": 1.0,
        "maximum": math.nextafter(1.0, math.inf),
        "last": 1.0,
    }


def test_weighted_drop_underflow_does_not_hide_an_overflowing_total():
    upper = np.finfo(float).max
    # The small additions round away separately but add up to half a step.
    with (
        np.errstate(all="raise"),
        pytest.raises(DiagnosticInputError, match="drop total"),
    ):
        moe_drop_observation(
            [[1, 1, 1, 0.25]],
            [[0, 0, 0, 0]],
            expert_output_l2=[[upper, 2.0**969, 2.0**969, math.ulp(0.0)]],
        )


def test_mixed_expert_norms_reject_inexact_integers():
    gates = [[1.0, 0.0]]
    sent = [[0.0, 0.0]]
    with pytest.raises(DiagnosticInputError, match="exact float64"):
        moe_drop_observation(gates, sent, expert_output_l2=[[2**53 + 1, 0.0]])
    result = moe_drop_observation(gates, sent, expert_output_l2=[[2**53, 0.0]])
    assert result["weighted_output_l2"]["total"] == 2**53
