import math

import numpy as np
import pytest

from invarlock.diagnostics import (
    DiagnosticInputError,
    canonical_observation_bytes,
    overflow_observation,
    rounding_observation,
)


def test_rounding_measures_paired_errors_and_binds_both_arrays():
    ref = [[1.25, -1.5], [0.0, 2.0]]
    rounded = [[1, -2], [0, 2]]
    result = rounding_observation(ref, rounded)
    assert result["kind"] == "rounding" and result["status"] == "observation"
    assert result["count"] == 4 and result["changed"] == 2
    assert result["shape"] == [2, 2]
    assert result["max_abs_error"] == 0.5
    assert result["rmse"] == pytest.approx(math.sqrt(0.3125 / 4))
    assert result["mean_error"] == -0.1875
    exact = rounding_observation(ref, ref)
    assert exact["rmse"] == exact["changed"] == 0
    assert exact["input_sha256"] != result["input_sha256"]
    assert rounding_observation(rounded, ref)["input_sha256"] != result["input_sha256"]
    assert canonical_observation_bytes(result) == canonical_observation_bytes(
        rounding_observation(np.array(ref, dtype=">f4"), rounded)
    )


def test_rounding_mean_keeps_the_sign_after_cancellation():
    values = np.array([-0.5, -(2.0**-55), 0.5, 2.0**-56])
    for reference in (values, values[[0, 2, 1, 3]]):
        result = rounding_observation(reference, np.rint(reference))
        assert result["mean_error"] == 2.0**-58
        assert result["changed"] == 4 and result["max_abs_error"] == 0.5


@pytest.mark.parametrize("residual", [2.0**-79, 2.0**-80])
def test_rounding_mean_preserves_a_residual_in_the_last_block(residual):
    # One residual fits the exact block reduction. The next is half a step
    # smaller and requires summing the original values, including prior blocks.
    half = np.full(16_384, 0.5)
    values = np.concatenate([half, -half, [-0.25, residual]])
    values[half.size] = -0.25  # Leave +0.25 for the last block to cancel.
    with np.errstate(all="raise"):
        for reference in (values, values[::-1]):
            result = rounding_observation(reference, np.rint(reference))
            assert result["mean_error"] == -residual / values.size


@pytest.mark.parametrize("large", [2.0**500, np.finfo(float).max])
def test_rounding_mean_retains_subnormal_residuals_and_finite_extremes(large):
    tiny = math.ulp(0.0)
    errors = [large, large, -large, -large, 5 * tiny]
    with np.errstate(all="raise"):
        result = rounding_observation(np.zeros(5), errors)
        same = rounding_observation([0, 0], [large, large])
    assert result["mean_error"] == tiny
    assert result["rmse"] == large * math.sqrt(4 / 5)
    assert same["mean_error"] == same["rmse"] == large


@pytest.mark.parametrize("value", [2.0**100, 2.0**-1000])
def test_large_rounding_inputs_outside_the_block_scale_range(value):
    errors = np.tile([value, -value], 2048)
    errors[-1] = -value / 2
    with np.errstate(all="raise"):
        result = rounding_observation(np.zeros_like(errors), errors)
    assert result["mean_error"] == value / (2 * errors.size)


def test_overflow_distinguishes_wrapping_adds_from_final_overflow():
    # First two rows cross a boundary twice and return. Third crosses
    # several moduli in a single addition. Last stays in range.
    terms = [[127, 1, -1], [-128, -1, 1], [800, 0, 0], [-128, 127, 0]]
    result = overflow_observation(terms, bits=8)
    assert result["kind"] == "overflow" and result["status"] == "observation"
    assert result["additions"] == 12 and result["accumulators"] == 4
    assert result["overflow_additions"] == 5
    assert result["overflow_rate"] == 5 / 12
    assert result["net_wrapped"] == 1 and result["net_wrap_rate"] == 0.25
    wide = overflow_observation(terms, bits=16)
    assert wide["overflow_additions"] == wide["net_wrapped"] == 0
    assert wide["input_sha256"] != result["input_sha256"]
    assert overflow_observation(np.array(terms, dtype=">i4"), bits=8) == result


def test_integer_prefixes_do_not_wrap_in_the_observer():
    x = 2**63 - 1
    assert overflow_observation([x, 1, -1], bits=64)["overflow_additions"] == 2
    assert overflow_observation([-(2**63), -1], bits=64)["net_wrapped"] == 1
    assert (
        overflow_observation([2**53 + 1, -(2**53)], bits=8)["input_sha256"]
        != (overflow_observation([2**53, -(2**53)], bits=8)["input_sha256"])
    )


def test_overflow_mixed_integer_terms_preserve_the_low_bits():
    # Float promotion would change the first term from 127 to 128 modulo 256.
    value = 2**53 + 127
    result = overflow_observation([np.uint64(value), 1], bits=8)
    assert result == overflow_observation([value, 1], bits=8)
    assert result["overflow_additions"] == 2
    bounds = [-(2**63), 2**63 - 1]
    assert overflow_observation(
        (bounds[0], np.uint64(bounds[1])), bits=64
    ) == overflow_observation(bounds, bits=64)


@pytest.mark.parametrize("bits", [True, 1, 65, 8.0])
def test_reject_invalid_width(bits):
    with pytest.raises(DiagnosticInputError):
        overflow_observation([1], bits=bits)


@pytest.mark.parametrize(
    "terms",
    [
        [],
        1,
        [True],
        [1.5],
        [2**63],
        [[1], [1, 2]],
        [np.uint64(127), 1.0],
        [np.uint64(127), True],
        [np.uint64(2**63), 1],
    ],
)
def test_overflow_requires_signed_representable_terms(terms):
    with pytest.raises(DiagnosticInputError):
        overflow_observation(terms, bits=8)


def test_rounding_validation_and_extreme_scales():
    for a, b in (([1], [1, 2]), (1, 1), ([np.nan], [0]), ([1e308], [-1e308])):
        with pytest.raises(DiagnosticInputError):
            rounding_observation(a, b)
    for value in (1e-250, 1e250):
        assert rounding_observation([value], [0])["rmse"] == value


def test_no_rounding_from_automatic_float_coercion():
    with pytest.raises(DiagnosticInputError, match="exact float64"):
        rounding_observation([2**53], [2**53 + 1])


@pytest.mark.parametrize("bits", [2, 8, 16, 32, 63, 64])
def test_against_exact_stepwise_recurrence(bits):
    rows = np.random.default_rng(171).integers(-70000, 70001, (15, 3, 22))
    result = overflow_observation(rows, bits=bits)
    half = 2 ** (bits - 1)
    count = net = 0
    for seq in rows.reshape(-1, 22).tolist():
        state = 0
        for x in seq:
            raw = state + x
            state = (raw + half) % (2 * half) - half
            count += state != raw
        net += state != sum(seq)
    assert result["overflow_additions"] == count and result["net_wrapped"] == net


@pytest.mark.parametrize(
    "large", [2**53 + 1, -(2**53 + 1), np.uint64(2**63), np.array(2**53 + 1)]
)
def test_mixed_rounding_inputs_reject_inexact_integers_on_either_side(large):
    mixed = [large, 0.0]
    control = [2**53, 0.0]
    with pytest.raises(DiagnosticInputError, match="exact float64"):
        rounding_observation(mixed, control)
    with pytest.raises(DiagnosticInputError, match="exact float64"):
        rounding_observation(control, mixed)


def test_nested_integer_arrays_cannot_hide_precision_loss_in_float_promotion():
    rows = [np.array([2**53 + 1]), np.array([0.0])]
    with pytest.raises(DiagnosticInputError, match="exact float64"):
        rounding_observation(rows, [[2**53], [0]])


def test_mixed_rounding_preserves_boundaries_and_large_floats():
    values = [(2**53, -(2**53)), (0.5, 1e250)]
    floats = np.asarray(values)
    assert rounding_observation(values, floats) == rounding_observation(floats, floats)
    assert rounding_observation([1, 0.5], [0, 0.5])["changed"] == 1


def test_small_float_sequences_do_not_cast_the_limit_to_float16():
    values = [np.float16(0.5), np.float16(1.0)]
    with np.errstate(over="raise"):
        assert rounding_observation(values, values)["changed"] == 0


def test_scalar_array_like_preserves_integer_range_check():
    class Scalar:
        def __init__(self, value):
            self.value = value

        def __array__(self, dtype=None, copy=None):
            return np.array(self.value, dtype=dtype)

        def __float__(self):
            return float(self.value)

    for value in (2**53 + 1, -(2**53 + 1), np.uint64(2**63)):
        mixed = [Scalar(value), 0.0]
        control = [float(value), 0.0]
        for left, right in ((mixed, control), (control, mixed)):
            with pytest.raises(DiagnosticInputError, match="exact float64"):
                rounding_observation(left, right)
    for value in (2**53, -(2**53), 1e250):
        mixed = [Scalar(value), 0.0]
        assert rounding_observation(mixed, [float(value), 0.0])["changed"] == 0
