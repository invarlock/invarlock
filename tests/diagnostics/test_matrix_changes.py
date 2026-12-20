"""Check declared channel order and the error scale of a linear bottleneck."""

import math

import numpy as np
import pytest

import invarlock.diagnostics.observations as observations
from invarlock.diagnostics import (
    DiagnosticInputError,
    canonical_observation_bytes,
    rounding_observation,
    spectral_observation,
)


def test_linear_bottleneck_uses_the_discarded_spectrum_once(monkeypatch):
    matrix = np.diag([8.0, 4.0, 3.0])[:, ::-1]
    matrix.flags.writeable = False
    plain = spectral_observation(matrix)
    assert "minimum_frobenius_error" not in plain and "rank_limit" not in plain
    assert (
        spectral_observation(matrix, rank_limit=0)["minimum_frobenius_error"]
        == plain["frobenius_norm"]
    )
    assert spectral_observation(matrix, rank_limit=3)["minimum_frobenius_error"] == 0.0
    two = spectral_observation(matrix, rank_limit=2)
    assert two["minimum_frobenius_error"] == 3.0
    svd = np.linalg.svd
    calls = []

    def values_only(array, **options):
        calls.append(options["compute_uv"])
        return svd(array, **options)

    monkeypatch.setattr(np.linalg, "svd", values_only)
    one = spectral_observation(matrix, rank_limit=1)
    assert calls == [False]
    assert one["rank_limit"] == 1 and one["minimum_frobenius_error"] == 5.0
    assert len({entry["input_sha256"] for entry in (plain, one, two)}) == 3
    assert one["status"] == "observation"
    np.testing.assert_array_equal(matrix, np.diag([8.0, 4.0, 3.0])[:, ::-1])


def test_linear_bottleneck_preserves_small_modes_and_original_units():
    tiny = math.ulp(0.0)
    with np.errstate(all="raise"):
        small = spectral_observation(np.diag([8.0, 4e-190, 3e-190]), rank_limit=1)
        assert small["rank"] == 1
        assert math.isclose(small["minimum_frobenius_error"], 5e-190)
        subnormal = spectral_observation(
            np.diag([8 * tiny, 4 * tiny, 3 * tiny]), rank_limit=1
        )
        assert subnormal["minimum_frobenius_error"] == 5 * tiny
        large = spectral_observation(np.diag([8e190, 4e190, 3e190]), rank_limit=1)
        assert math.isclose(large["minimum_frobenius_error"], 5e190)
        assert np.geterr()["over"] == "raise"


@pytest.mark.parametrize("rank_limit", [True, 1.0, -1, 3, "1"])
def test_invalid_rank_rejected_before_decomposition(rank_limit, monkeypatch):
    monkeypatch.setattr(np.linalg, "svd", lambda *a, **kw: pytest.fail("SVD called"))
    with pytest.raises(DiagnosticInputError, match="rank_limit"):
        spectral_observation(np.ones((3, 2)), rank_limit=rank_limit)


def test_rank_estimate_rejects_lossy_integer_conversion():
    with pytest.raises(DiagnosticInputError, match="exact"):
        spectral_observation([[2**53, 2**53 + 1]], rank_limit=1)


def test_known_channel_order_distinguishes_matching_and_missed_wiring():
    hidden = np.array([[2.0, 3.0, 5.0], [-1.0, 0.0, 4.0]])
    weights = np.array([[3.0], [1.0], [-2.0]])
    order = [2, 0, 1]
    candidate = hidden[:, order]
    rewired = weights[order]
    aligned = rounding_observation(weights, rewired, axis=0, permutation=order)
    assert aligned["axis"] == 0
    assert (aligned["unaligned_changed"], aligned["changed"]) == (3, 0)
    assert aligned["rmse"] == aligned["max_abs_error"] == 0.0
    np.testing.assert_array_equal(candidate @ rewired, hidden @ weights)
    missed = rounding_observation(weights, weights, axis=0, permutation=order)
    assert (missed["unaligned_changed"], missed["changed"]) == (0, 3)
    assert not np.array_equal(candidate @ weights, hidden @ weights)
    assert missed["input_sha256"] != aligned["input_sha256"]
    assert missed["permutation_sha256"] == aligned["permutation_sha256"]


def test_declared_order_binds_original_arrays_axis_and_map():
    repeated = np.ones((2, 2, 2))
    plain = rounding_observation(repeated, repeated)
    assert "axis" not in plain and "unaligned_changed" not in plain

    def observed(axis, order):
        return rounding_observation(repeated, repeated, axis=axis, permutation=order)

    aligned = observed(1, [1, 0])
    assert aligned["changed"] == 0
    variants = (plain, aligned, observed(0, [1, 0]), observed(1, [0, 1]))
    assert len({result["input_sha256"] for result in variants}) == len(variants)
    assert canonical_observation_bytes(
        observed(1, [np.uint64(1), 0])
    ) == canonical_observation_bytes(aligned)
    assert canonical_observation_bytes(
        observed(1, np.array([1, 0], dtype=">i4"))
    ) == canonical_observation_bytes(aligned)


def test_alignment_precedes_subtraction_and_keeps_the_residual_sign():
    # Subtracting the unaligned values would overflow.
    values = np.array([1e308, -1e308, 0.0]).reshape(1, 3, 1)
    candidate = values[:, [1, 0, 2], :].copy()
    candidate[0, 2, 0] = -0.75
    with np.errstate(all="raise"):
        result = rounding_observation(values, candidate, axis=1, permutation=[1, 0, 2])
    assert result["unaligned_changed"] == 3 and result["changed"] == 1
    assert result["mean_error"] == -0.25 and result["max_abs_error"] == 0.75


@pytest.mark.parametrize(
    ("axis", "order"),
    [
        (None, [1, 0]),
        (1, None),
        (-1, [1, 0]),
        (2, [1, 0]),
        (True, [1, 0]),
        (1, [True, 0]),
        (1, [0, 0]),
        (1, [1]),
        (1, [0.0, 1.0]),
        (1, [-1, 0]),
        (1, [0, 2]),
        (1, range(10**30)),
        (1, [[0], [1]]),
        (1, [[0], 1]),
        (1, np.array([2**64 - 1, 0], dtype=np.uint64)),
        (1, np.ma.array([1, 0], mask=[False, True])),
    ],
)
def test_invalid_axis_or_mapping_is_not_inferred(axis, order):
    with pytest.raises(DiagnosticInputError):
        rounding_observation([[1, 2]], [[2, 1]], axis=axis, permutation=order)


def test_permutation_checks_original_shape_precision_and_size(monkeypatch):
    def compare(a, b):
        return rounding_observation(a, b, axis=0, permutation=[1, 0])

    with pytest.raises(DiagnosticInputError, match="identical"):
        compare([1, 2, 3], [2, 1])
    with pytest.raises(DiagnosticInputError, match="exact"):
        compare([1, 2**53 + 1], [2**53, 1])
    monkeypatch.setattr(observations, "_MAX_ELEMENTS", 2)
    with pytest.raises(DiagnosticInputError, match="diagnostic limit"):
        compare([1, 2, 3], [2, 1])
