"""Sparse dispatch compared by token position and expert identity."""

import numpy as np
import pytest

from invarlock.diagnostics import (
    DiagnosticInputError,
    canonical_observation_bytes,
    moe_routing_observation,
)


def test_slot_order_is_irrelevant_but_inputs_remain_bound():
    ids = np.array([[0, 2], [2, 1]], dtype=">i4")
    gates = np.array([[0.25, 0.75], [0.5, 0.5]])

    def compare(a, b, cap=None):
        return moe_routing_observation(ids, gates, a, b, num_experts=3, capacity=cap)

    same = compare(ids, gates)
    assert same == compare(ids.tolist(), gates.tolist())
    reordered = compare(ids[:, ::-1], gates[:, ::-1])
    assert same["status"] == "observation" and same["kind"] == "moe_routing"
    assert (
        reordered["changed_assignment_tokens"] == reordered["weight_only_tokens"] == 0
    )
    assert reordered["max_weight_l1"] == 0
    assert same["reference_excess_assignments"] is None
    assert (
        len({r["input_sha256"] for r in (same, reordered, compare(ids, gates, 1))}) == 3
    )
    assert canonical_observation_bytes(same).endswith(b"\n")
    changed = compare(ids, gates[:, ::-1])
    assert (
        changed["weight_only_tokens"] == 1 and changed["changed_assignment_tokens"] == 0
    )
    assert changed["mean_weight_l1"] == 0.5 and changed["last_token_weight_l1"] == 0
    assert changed["input_sha256"] != same["input_sha256"]


def test_mixed_integer_expert_ids_preserve_shape_and_padding():
    ids = [[0, 1], [1, -1]]
    gates = [[0.25, 0.75], [1, 0]]
    mixed = [[np.uint64(0), 1], [np.uint64(1), -1]]
    rows = [np.array(ids[0], dtype=np.uint64), np.array(ids[1], dtype=np.int64)]
    assert moe_routing_observation(
        mixed, gates, rows, gates, num_experts=2
    ) == moe_routing_observation(ids, gates, ids, gates, num_experts=2)


def test_changes_in_width_assignment_capacity_and_empty_rows():
    result = moe_routing_observation(
        [[0, 1], [1, 0], [2, -1]],
        [[0.75, 0.25], [0.25, 0.75], [0.5, 0]],
        [[0], [2], [-1]],
        [[1], [0.5], [0]],
        num_experts=3,
        capacity=1,
    )
    assert result["reference_assignments"] == 5 and result["subject_assignments"] == 2
    assert result["removed_assignments"] == 4 and result["added_assignments"] == 1
    assert (
        result["missing_fraction"] == 0.8 and result["last_token_missing_fraction"] == 1
    )
    assert (
        result["changed_assignment_tokens"] == 3 and result["weight_only_tokens"] == 0
    )
    assert result["newly_unrouted_tokens"] == result["subject_unrouted_tokens"] == 1
    assert result["reference_excess_assignments"] == 2
    assert result["subject_excess_assignments"] == 0
    assert result["expert_load_l1"] == 3
    assert result["max_weight_l1"] == 1.5
    assert result["mean_weight_l1"] == pytest.approx(2.5 / 3)
    assert result["last_token_weight_l1"] == 0.5


def test_absent_reference_and_zero_capacity():
    obs = moe_routing_observation(
        [[-1, -1]], [[0, 0]], [[1, 1]], [[0, 1]], num_experts=2, capacity=0
    )
    assert (
        obs["missing_fraction"] is None and obs["last_token_missing_fraction"] is None
    )
    assert (
        obs["subject_excess_assignments"] == 1 and obs["reference_unrouted_tokens"] == 1
    )
    empty = moe_routing_observation([[0]], [[0]], [[0]], [[0]], num_experts=1)
    assert empty["newly_unrouted_tokens"] == 0 and empty["mean_weight_l1"] == 0


@pytest.mark.parametrize(
    "ids,weights",
    [
        ([], []),
        ([0], [1]),
        ([[np.uint64(0), 1.0]], [[0.25, 0.75]]),
        ([[np.uint64(0), 2]], [[0.25, 0.75]]),
        ([[0, 0]], [[1, 2]]),
        ([[0.0]], [[1]]),
        ([[True]], [[1]]),
        ([[0, 1]], [[1]]),
        ([[0], [1]], [[1], [1]]),
        ([[0]], [[float("nan")]]),
        ([[1]], [[-1]]),
        ([[-1]], [[1]]),
        ([[-2]], [[0]]),
        ([[2]], [[1]]),
        ([[2**63]], [[0]]),
        ([[0], [1, 2]], [[0]]),
        ([[0]], [[2**53 + 1]]),
        ([[0, 1]], [[1.7e308, 1.7e308]]),
    ],
)
def test_invalid_dispatch(ids, weights):
    with pytest.raises(DiagnosticInputError):
        moe_routing_observation([[0]], [[1]], ids, weights, num_experts=2)


@pytest.mark.parametrize(
    "n,cap", [(0, 1), (True, 1), (5_000_001, None), (1, True), (1, -1), (1, 0.1)]
)
def test_invalid_metadata(n, cap):
    with pytest.raises(DiagnosticInputError):
        moe_routing_observation([[0]], [[1]], [[0]], [[1]], num_experts=n, capacity=cap)


def test_sparse_batches_match_independent_dense_calculation():
    rng = np.random.default_rng(16)
    n, experts = 39, 12

    def sample(width):
        ids = rng.random((n, experts)).argsort(1)[:, :width]
        w = rng.integers(0, 5, size=ids.shape) / 4
        dense = np.zeros((n, experts))
        np.put_along_axis(dense, ids, w, axis=1)
        return ids, w, dense

    for before, after in [(1, 1), (2, 1), (3, 5), (8, 4)]:
        a, x, left = sample(before)
        b, y, right = sample(after)
        z = moe_routing_observation(a, x, b, y, num_experts=experts, capacity=5)
        original = left > 0
        changed = right > 0
        different = np.any(original != changed, axis=1)
        distance = abs(left - right).sum(1)
        assert z["reference_assignments"] == original.sum()
        assert z["subject_assignments"] == changed.sum()
        assert z["removed_assignments"] == (original & ~changed).sum()
        assert z["added_assignments"] == (changed & ~original).sum()
        assert z["weight_only_tokens"] == ((distance > 0) & ~different).sum()
        assert z["changed_assignment_tokens"] == different.sum()
        assert z["mean_weight_l1"] == pytest.approx(distance.mean())
        assert z["last_token_weight_l1"] == distance[-1]
        assert z["expert_load_l1"] == abs(original.sum(0) - changed.sum(0)).sum()
        assert (
            z["subject_excess_assignments"] == np.maximum(changed.sum(0) - 5, 0).sum()
        )


def test_sparse_expert_space_and_bounded_inputs():
    ids = np.arange(10000, dtype=np.int32)[:, None]
    weights = np.ones_like(ids)
    s = moe_routing_observation(ids, weights, ids[::-1], weights, num_experts=100000)
    assert s["changed_assignment_tokens"] == 10000
    assert s["expert_load_l1"] == 0
    with pytest.raises(DiagnosticInputError):
        moe_routing_observation(
            np.broadcast_to(0, (5_000_001, 1)), weights, ids, weights, num_experts=2
        )


def test_mean_drift_preserves_strict_error_settings_for_mixed_scales():
    ids = [[0], [0]]
    with np.errstate(all="raise"):
        settings = np.geterr()
        result = moe_routing_observation(
            ids, [[2.0**260], [2.0**-1000]], ids, [[0], [0]], num_experts=1
        )
        assert result["mean_weight_l1"] == 2.0**259
        assert result["last_token_weight_l1"] == 2.0**-1000
        assert np.geterr() == settings


def test_mixed_routing_weights_cannot_hide_a_unit_change():
    ids = [[0, 1]]
    weights = [[2**53, 0.0]]
    mixed = [[np.int64(2**53 + 1), np.uint64(0)]]
    for left, right in ((mixed, weights), (weights, mixed)):
        with pytest.raises(DiagnosticInputError, match="exact float64"):
            moe_routing_observation(ids, left, ids, right, num_experts=2)
