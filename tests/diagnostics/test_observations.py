from __future__ import annotations

import json
import math
import statistics
from collections.abc import Mapping
from fractions import Fraction
from typing import Literal

import numpy as np
import numpy.typing as npt
import pytest

import invarlock.diagnostics.observations as observations
from invarlock.diagnostics import (
    DiagnosticInputError,
    canonical_observation_bytes,
    rmt_observation,
    spectral_observation,
    variance_observation,
)


def _assert_observation_only(payload: Mapping[str, object], *, kind: str) -> None:
    assert payload["format"] == "invarlock/diagnostic-observation-v1"
    assert payload["kind"] == kind
    assert payload["status"] == "observation"
    assert len(str(payload["input_sha256"])) == 64
    forbidden = {"pass", "fail", "verdict", "threshold", "calibrated"}
    assert forbidden.isdisjoint(payload)
    json.dumps(payload, allow_nan=False, sort_keys=True)


def test_spectral_observation_matches_known_diagonal_matrix() -> None:
    result = spectral_observation(np.diag([3.0, 1.0]))

    _assert_observation_only(result, kind="spectral")
    assert result["method"] == "exact_svd"
    assert (result["rows"], result["columns"], result["rank"]) == (2, 2, 2)
    assert result["singular_value_max"] == pytest.approx(3.0)
    assert result["singular_value_min"] == pytest.approx(1.0)
    assert result["frobenius_norm"] == pytest.approx(math.sqrt(10.0))
    assert result["stable_rank"] == pytest.approx(10.0 / 9.0)
    assert result["condition_number"] == pytest.approx(3.0)


@pytest.mark.parametrize("size", [2, 3])
def test_spectral_stable_rank_of_tiny_identity(size: int) -> None:
    unit = math.ulp(0.0)
    matrix = np.eye(size) * unit

    result = spectral_observation(matrix)

    assert result["rank"] == size
    assert result["stable_rank"] == pytest.approx(size)
    assert result["condition_number"] == pytest.approx(1.0)
    assert result["singular_value_max"] == result["singular_value_min"] == unit
    assert result["frobenius_norm"] == math.sqrt(size) * unit


def test_spectral_rank_before_rounding_singular_values_to_input_units() -> None:
    unit = math.ulp(0.0)
    matrix = np.array([[unit, 2 * unit], [0.0, unit]]).T
    original = matrix.copy()
    matrix.setflags(write=False)

    result = spectral_observation(matrix)

    # The singular values are (sqrt(2) +/- 1) times the input unit.
    assert result["rank"] == 2
    assert result["condition_number"] == pytest.approx(3 + 2 * math.sqrt(2))
    assert result["stable_rank"] == pytest.approx(6 / (3 + 2 * math.sqrt(2)))
    assert result["singular_value_min"] == 0.0
    assert result["singular_value_max"] == result["frobenius_norm"] == 2 * unit
    assert result["input_sha256"] == observations._input_sha256(original)
    np.testing.assert_array_equal(matrix, original)


def test_spectral_tiny_diagonal_respects_strict_underflow_mode() -> None:
    unit = math.ulp(0.0)
    matrix = np.diag([2 * unit, unit])
    with np.errstate(all="raise"):
        result = spectral_observation(matrix)
        assert np.geterr()["under"] == "raise"

    assert result["rank"] == 2
    assert result["stable_rank"] == pytest.approx(1.25)
    assert result["condition_number"] == pytest.approx(2.0)


@pytest.mark.parametrize(("steps", "rank"), [(1, 1), (2, 1), (3, 2)])
def test_spectral_tiny_diagonal_keeps_strict_rank_cutoff(steps: int, rank: int) -> None:
    # Twice machine epsilon times the smallest normal is two subnormal steps.
    matrix = np.diag([np.finfo(np.float64).tiny, steps * math.ulp(0.0)])
    result = spectral_observation(matrix)

    assert result["rank"] == rank
    assert (result["condition_number"] is None) == (rank == 1)


def test_spectral_norm_preserves_strict_error_settings() -> None:
    with np.errstate(all="raise"):
        settings = np.geterr()
        assert spectral_observation([[0.0]])["frobenius_norm"] == 0.0
        result = spectral_observation(np.diag([2.0**260, 2.0**-1000]))
        assert result["frobenius_norm"] == 2.0**260
        assert result["rank"] == 1
        with pytest.raises(DiagnosticInputError, match="Frobenius norm"):
            spectral_observation(np.eye(2) * np.finfo(float).max)
        assert np.geterr() == settings


def test_spectral_observation_reports_rank_deficiency_without_infinite_json() -> None:
    result = spectral_observation([[1.0, 2.0], [2.0, 4.0]])

    assert result["rank"] == 1
    assert result["condition_number"] is None
    json.dumps(result, allow_nan=False)


def test_rmt_observation_matches_identity_covariance_and_excludes_constant() -> None:
    samples = np.array(
        [
            [-1.0, -1.0, 7.0],
            [1.0, 1.0, 7.0],
            [-1.0, 1.0, 7.0],
            [1.0, -1.0, 7.0],
        ]
    )

    result = rmt_observation(samples)

    _assert_observation_only(result, kind="rmt")
    assert result["sample_count"] == 4
    assert result["feature_count"] == 3
    assert result["varying_feature_count"] == 2
    assert result["constant_feature_count"] == 1
    assert result["aspect_ratio"] == pytest.approx(0.5)
    assert result["marchenko_pastur_lower_edge"] == pytest.approx(
        (1.0 - math.sqrt(0.5)) ** 2
    )
    assert result["marchenko_pastur_upper_edge"] == pytest.approx(
        (1.0 + math.sqrt(0.5)) ** 2
    )
    assert result["empirical_eigenvalue_min"] == pytest.approx(1.0)
    assert result["empirical_eigenvalue_max"] == pytest.approx(1.0)
    assert result["eigenvalues_above_upper_edge"] == 0
    assert result["fraction_above_upper_edge"] == 0.0


@pytest.mark.parametrize("method", ["covariance", "smaller_gram"])
@pytest.mark.parametrize("constant", [0.1, 1e308])
def test_rmt_rejects_all_constant_columns(
    method: Literal["covariance", "smaller_gram"], constant: float
) -> None:
    with pytest.raises(DiagnosticInputError, match="no varying feature"):
        rmt_observation(np.full((3, 12), constant), method=method)


@pytest.mark.parametrize("method", ["covariance", "smaller_gram"])
@pytest.mark.parametrize("constant", [0.1, 1e308])
def test_constant_columns_cannot_create_a_spike_or_inflate_the_gram_budget(
    method: Literal["covariance", "smaller_gram"], constant: float
) -> None:
    constants = np.full((3, 12), constant)
    samples = np.column_stack(([-1.0, 0.0, 1.0], constants))
    result = rmt_observation(samples, method=method, max_gram_bytes=8)
    assert result["feature_count"] == 13
    assert result["constant_feature_count"] == 12
    assert result["varying_feature_count"] == 1
    assert result["empirical_eigenvalue_max"] == pytest.approx(1.0)
    assert result["eigenvalues_above_upper_edge"] == 0


@pytest.mark.parametrize("method", ["covariance", "smaller_gram"])
def test_rmt_does_not_drop_a_small_difference(
    method: Literal["covariance", "smaller_gram"],
) -> None:
    column = np.array([-1.0, 0.0, 1.0])
    adjacent = [0.1, 0.1, np.nextafter(0.1, 1.0)]
    result = rmt_observation(np.column_stack((column, adjacent)), method=method)
    assert result["varying_feature_count"] == 2
    with pytest.raises(
        DiagnosticInputError, match="normalization is not representable"
    ):
        rmt_observation(np.column_stack((column, column * 1e-200)), method=method)


@pytest.mark.parametrize("method", ["covariance", "smaller_gram"])
@pytest.mark.parametrize("copies", [2, 6])
@pytest.mark.parametrize("sign", [-1, 1])
def test_rmt_adjacent_columns_preserve_the_correlated_spike(
    method: Literal["covariance", "smaller_gram"], copies: int, sign: int
) -> None:
    # These columns are perfectly anticorrelated. Their midpoints round to
    # an endpoint, so centering directly on the rounded mean loses the spike.
    pattern = np.tile([[0.0, 1.0], [1.0, 0.0]], (4, copies))
    values = sign * (1.0 + pattern * math.ulp(1.0))
    result = rmt_observation(values, method=method)
    assert result["empirical_eigenvalue_max"] == pytest.approx(2 * copies)
    assert result["eigenvalues_above_upper_edge"] == 1
    assert result["input_sha256"] == variance_observation(values)["input_sha256"]


@pytest.mark.parametrize("method", ["covariance", "smaller_gram"])
def test_rmt_standardizes_columns_with_subnormal_squares(
    method: Literal["covariance", "smaller_gram"],
) -> None:
    # The square rounds to one subnormal step, distorting a correlation
    # even though the original values and their deviations are representable.
    tiny = 1.125 * 2.0**-537
    values = np.array([[-tiny, -1.0, 1.0], [tiny, 1.0, -1.0]])
    with np.errstate(all="raise"):
        single = rmt_observation(values[:, :1], method=method)
        combined = rmt_observation(values, method=method)
    assert single["empirical_eigenvalue_max"] == pytest.approx(1.0)
    assert combined["empirical_eigenvalue_max"] == pytest.approx(3.0)


def test_rmt_preserves_strict_error_settings_for_mixed_scales() -> None:
    with np.errstate(all="raise"):
        settings = np.geterr()
        result = rmt_observation([[-(2.0**260)], [2.0**260], [2.0**-1000]])
        assert result["empirical_eigenvalue_max"] == pytest.approx(1.0)
        assert np.geterr() == settings


@pytest.mark.parametrize("writable", [False, True])
@pytest.mark.parametrize("step", [1, 2])
def test_rmt_preserves_original_values_and_digest(writable: bool, step: int) -> None:
    backing = np.arange(36, dtype=np.float64).reshape(3, 12)
    backing[:, 2] = 0.1
    original = backing.copy()
    samples = backing[:, ::step]
    samples.flags.writeable = writable
    digest = variance_observation(original[:, ::step])["input_sha256"]

    result = rmt_observation(samples, method="smaller_gram")
    assert result["gram_dimension"] == 3
    assert result["input_sha256"] == digest
    np.testing.assert_array_equal(backing, original)
    with pytest.raises(DiagnosticInputError, match="Gram matrix"):
        rmt_observation(samples, max_gram_bytes=1)
    np.testing.assert_array_equal(backing, original)
    assert samples.flags.writeable == writable


def test_rmt_observation_describes_correlated_spike_without_a_verdict() -> None:
    column = np.tile(np.array([-1.0, 1.0]), 50)
    samples = np.column_stack([column, column])

    result = rmt_observation(samples)

    _assert_observation_only(result, kind="rmt")
    assert result["empirical_eigenvalue_max"] == pytest.approx(2.0)
    assert result["eigenvalues_above_upper_edge"] == 1
    assert result["fraction_above_upper_edge"] == pytest.approx(0.5)


def test_variance_mean_preserves_a_residual_between_opposite_values() -> None:
    for values in ([1e16, 1.0, -1e16], [-1e16, 1e16, 1.0]):
        result = variance_observation(values)
        assert result["mean"] == statistics.mean(values) == 1 / 3
        assert result["population_variance"] == pytest.approx(
            statistics.pvariance(values)
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_large_variance_mean_preserves_cancellation_across_blocks(dtype) -> None:
    # For float64 the first block's high parts sum to exactly 2**53.
    # The last pair then differs only in the low part.
    value = np.nextafter(dtype(1), dtype(0))
    neighbor = np.nextafter(value, dtype(0))
    block = np.full(16_384, value, dtype=dtype)
    values = np.concatenate([block, -block, np.array([value, -neighbor])])
    expected = (float(value) - float(neighbor)) / values.size
    for sample in (values, values[::-1], values.reshape(2, -1).T):
        assert variance_observation(sample)["mean"] == expected


def test_variance_observation_matches_population_and_sample_definitions() -> None:
    result = variance_observation(np.array([[1.0, 2.0], [3.0, 4.0]]))

    _assert_observation_only(result, kind="variance")
    assert result["method"] == "float64_two_pass"
    assert result["shape"] == [2, 2]
    assert result["count"] == 4
    assert result["mean"] == pytest.approx(2.5)
    assert result["minimum"] == 1.0
    assert result["maximum"] == 4.0
    assert result["population_variance"] == pytest.approx(1.25)
    assert result["population_standard_deviation"] == pytest.approx(math.sqrt(1.25))
    assert result["sample_variance"] == pytest.approx(5.0 / 3.0)


@pytest.mark.parametrize("value", [0.1, 1.0, -0.1, -1.0, 2.0**52])
@pytest.mark.parametrize("copies", [1, 2, 16])
def test_variance_retains_differences_between_adjacent_values(
    value: float, copies: int
) -> None:
    neighbor = math.nextafter(value, math.inf)
    values = [value] * copies + [neighbor]
    result = variance_observation(values)

    # The exact mean lies between two floats. Rounding it before squaring
    # residuals can even exceed the maximum variance for this range.
    population = statistics.pvariance(values)
    assert result["mean"] == float(np.mean(values, dtype=np.float64))
    assert 0.0 < result["population_variance"] <= (neighbor - value) ** 2 / 4
    assert result["population_variance"] == pytest.approx(population, rel=1e-14, abs=0)
    assert result["population_standard_deviation"] == pytest.approx(
        math.sqrt(population), rel=1e-14, abs=0
    )
    assert result["sample_variance"] == pytest.approx(
        statistics.variance(values), rel=1e-14, abs=0
    )


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize(
    "values",
    [
        [math.nextafter(0.1, 0.0), 0.1, 0.1],
        [0.1] * 5 + [math.nextafter(0.1, 1.0)],
        [0.1] * 30 + [math.nextafter(0.1, 1.0)],
    ],
)
def test_variance_recovers_a_mean_outside_the_input_range(
    values: list[float], sign: float
) -> None:
    # In the last case even clipping to the nearer endpoint can be wrong.
    view = np.full(2 * len(values), 9.0)[::2]
    view[:] = np.array(values) * sign
    view.flags.writeable = False
    with np.errstate(all="raise"):
        result = variance_observation(view)

    assert result["minimum"] <= result["mean"] <= result["maximum"]
    assert result["mean"] == statistics.mean(view.tolist())
    assert result["population_variance"] == pytest.approx(
        statistics.pvariance(view.tolist()), rel=1e-14, abs=0
    )


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_variance_restores_input_units_for_the_mean_and_deviation(sign: float) -> None:
    value = math.ldexp(sign * 0.1, -544)
    values = [value] * 30 + [math.nextafter(value, sign)]

    with np.errstate(all="raise"):
        result = variance_observation(values)

    assert result["mean"] == statistics.mean(values)
    assert result["sample_variance"] == result["population_variance"] == 0.0
    assert result["population_standard_deviation"] == pytest.approx(
        statistics.pstdev(values), rel=1e-14, abs=0
    )


def test_variance_retains_small_contributions_after_one_large_residual() -> None:
    count = 250_000
    values = np.full(count, -1.0)
    values[0] = math.nextafter(-1.0, math.inf)
    result = variance_observation(values)

    # One observation differs by a single step. The other residuals are
    # small individually, but together contribute 1/count of the total.
    step_squared = (float(values[0]) + 1.0) ** 2
    assert result["population_variance"] == pytest.approx(
        step_squared * (count - 1) / count**2, rel=1e-14, abs=0
    )
    assert result["sample_variance"] == pytest.approx(
        step_squared / count, rel=1e-14, abs=0
    )


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([-(2.0**511), 2.0**511] * 4, id="sum"),
        pytest.param([-(2.0**512), 0.0, 0.0, 2.0**512], id="square"),
        pytest.param([2.0**514] * 4 + [1.5 * 2.0**514], id="positive-offsets"),
        pytest.param([-(2.0**514)] * 4 + [-1.5 * 2.0**514], id="negative-offsets"),
    ],
)
def test_variance_survives_intermediate_overflow(values: list[float]) -> None:
    view = np.array(values)[::-1]
    view.flags.writeable = False
    with np.errstate(all="raise"):
        result = variance_observation(view)
        assert np.geterr()["over"] == "raise"

    population = statistics.pvariance(values)
    assert result["population_variance"] == pytest.approx(population, rel=1e-14)
    assert result["population_standard_deviation"] == pytest.approx(
        math.sqrt(population), rel=1e-14
    )
    assert result["sample_variance"] == pytest.approx(
        statistics.variance(values), rel=1e-14
    )
    assert result["input_sha256"] == observations._input_sha256(view)
    np.testing.assert_array_equal(view, values[::-1])


def test_variance_preserves_a_sample_just_below_overflow() -> None:
    value = 2.6332412032453335e154
    values = [value] * 14 + [0.0] * 14
    with np.errstate(all="raise"):
        result = variance_observation(values)
    # The mean is value / 2. All 28 deviations have that same magnitude.
    expected = Fraction(value) ** 2 / 4
    assert result["population_variance"] == pytest.approx(float(expected), rel=1e-14)
    assert result["sample_variance"] == float(expected * 28 / 27)


@pytest.mark.parametrize(
    "values",
    [
        [-1.5 * 2.0**511, 1.5 * 2.0**511],
        [2.447919616642069e154] * 2 + [0.0] * 3,
    ],
)
def test_variance_rejects_only_the_unrepresentable_sample_variance(
    values: list[float],
) -> None:
    assert math.isfinite(statistics.pvariance(values))
    with pytest.raises(OverflowError):
        statistics.variance(values)
    with (
        np.errstate(all="raise"),
        pytest.raises(
            DiagnosticInputError, match="sample variance is not representable"
        ),
    ):
        variance_observation(values)


@pytest.mark.parametrize(
    "value",
    [
        math.ulp(0.0),
        3 * math.ulp(0.0),
        2.0**-1022,
        2.0**-600,
        1.25 * 2.0**-537,
        1.5 * 2.0**-537,
        2.0**-511,
    ],
)
def test_variance_scales_tiny_pairs_before_squaring(value: float) -> None:
    values = np.array([value, 0.0])
    values.flags.writeable = False
    with np.errstate(all="raise"):
        result = variance_observation(values[::-1])
        assert np.geterr()["under"] == "raise"

    # The variance may round to zero even when the deviation is normal.
    square = Fraction(value) ** 2
    assert result["population_variance"] == float(square / 4)
    assert result["sample_variance"] == float(square / 2)
    assert result["population_standard_deviation"] == value / 2
    assert result["mean"] == value / 2
    assert result["input_sha256"] == observations._input_sha256(values[::-1])
    np.testing.assert_array_equal(values, [value, 0.0])


@pytest.mark.parametrize(
    "value",
    [
        1.5 * 2.0**-537,
        math.nextafter(1.5 * 2.0**-537, math.inf),
        math.nextafter(math.sqrt(1.5) * 2.0**-537, math.inf),
    ],
)
def test_tiny_variance_rounds_once_near_a_half_step(value: float) -> None:
    result = variance_observation([value, 0.0, 0.0])
    square = Fraction(value) ** 2
    assert result["population_variance"] == float(2 * square / 9)
    assert result["sample_variance"] == float(square / 3)


@pytest.mark.parametrize(
    ("count", "first", "second", "expected"),
    [(50, 6, 9, 2), (98, 3, 4, 0)],
)
def test_variance_rounds_tiny_standard_deviation_ties_to_even(
    count: int, first: int, second: int, expected: int
) -> None:
    # In units of the smallest step, the deviations are exactly 1.5 and 0.5.
    step = math.ulp(0.0)
    values = [0.0] * (count - 2) + [first * step, second * step]
    for order in (values, values[::-1], values[::2] + values[1::2]):
        with np.errstate(all="raise"):
            result = variance_observation(order)
        assert result["population_standard_deviation"] == expected * step
        assert result["population_variance"] == result["sample_variance"] == 0.0


def test_variance_preserves_tiny_offsets_with_a_large_common_component() -> None:
    value = 2.0**-500
    step = math.ulp(value)
    result = variance_observation([value, value, value + step])

    assert result["population_variance"] == result["sample_variance"] == 0.0
    assert result["population_standard_deviation"] == pytest.approx(
        step * math.sqrt(2) / 3, rel=1e-14, abs=0
    )


def test_variance_of_small_offsets_preserves_caller_error_settings() -> None:
    value = 2.0**-1021
    with np.errstate(all="raise"):
        result = variance_observation([value, value, math.nextafter(value, math.inf)])
        assert np.geterr()["under"] == "raise"

    # Even the square of the entire range rounds to zero in float64.
    assert result["population_variance"] == result["sample_variance"] == 0.0


def test_variance_of_read_only_view_matches_exact_offsets() -> None:
    offsets = np.array([[0, 1, 6], [7, 2, 2]], dtype=np.float64)
    values = 2.0**52 + offsets
    view = values[:, ::-1]
    view.flags.writeable = False
    result = variance_observation(view)
    assert result["population_variance"] == pytest.approx(
        statistics.pvariance(offsets.ravel().tolist()), rel=1e-14
    )
    assert result["input_sha256"] == observations._input_sha256(view)
    np.testing.assert_array_equal(values, 2.0**52 + offsets)


@pytest.mark.parametrize("value", [0.1, 1e308])
def test_constant_variance_is_exact_even_when_the_sum_rounds_or_overflows(
    value: float,
) -> None:
    result = variance_observation([value] * 3)
    assert result["mean"] == result["minimum"] == result["maximum"] == value
    assert result["population_variance"] == result["sample_variance"] == 0.0
    assert result["population_standard_deviation"] == 0.0


def test_constant_signed_zero_preserves_the_mean_in_canonical_json() -> None:
    result = variance_observation([-0.0, 0.0, -0.0])
    assert b'"mean":0.0,' in canonical_observation_bytes(result)
    assert result["population_variance"] == 0.0


def test_variance_singleton_has_no_sample_variance() -> None:
    result = variance_observation([12.0])

    assert result["population_variance"] == 0.0
    assert result["sample_variance"] is None


class _TensorLike:
    def __init__(self, values: list[list[float]]) -> None:
        self._values = np.asarray(values)
        self.calls: list[str] = []

    def detach(self) -> _TensorLike:
        self.calls.append("detach")
        return self

    def cpu(self) -> _TensorLike:
        self.calls.append("cpu")
        return self

    def numpy(self) -> npt.NDArray[np.float64]:
        self.calls.append("numpy")
        return self._values


def test_tensor_protocol_is_supported_without_a_torch_dependency() -> None:
    tensor = _TensorLike([[2.0, 0.0], [0.0, 1.0]])

    result = spectral_observation(tensor)

    assert tensor.calls == ["detach", "cpu", "numpy"]
    assert result["singular_value_max"] == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("function", "values", "message"),
    [
        (spectral_observation, [], "must not be empty"),
        (spectral_observation, [1.0, 2.0], "two-dimensional"),
        (spectral_observation, [[True, False]], "real numbers"),
        (spectral_observation, [[1.0 + 2.0j]], "real numbers"),
        (variance_observation, [1.0, float("nan")], "finite"),
        (variance_observation, 1.0, "at least one dimension"),
        (rmt_observation, [[1.0, 2.0]], "at least two sample rows"),
        (rmt_observation, [[1.0], [1.0]], "no varying feature"),
    ],
)
def test_invalid_or_mathematically_undefined_inputs_fail_closed(
    function: object, values: object, message: str
) -> None:
    with pytest.raises(DiagnosticInputError, match=message):
        function(values)  # type: ignore[operator]


def test_observations_are_repeatable_and_do_not_mutate_inputs() -> None:
    values = np.arange(12, dtype=np.float64).reshape(4, 3)
    original = values.copy()

    first = (
        spectral_observation(values),
        rmt_observation(values),
        variance_observation(values),
    )
    second = (
        spectral_observation(values),
        rmt_observation(values),
        variance_observation(values),
    )

    assert first == second
    assert first[0]["input_sha256"] != spectral_observation(values + 1)["input_sha256"]
    np.testing.assert_array_equal(values, original)


def test_canonical_observation_bytes_are_ready_for_evidence_input() -> None:
    observation = variance_observation([1.0, 2.0, 3.0])

    encoded = canonical_observation_bytes(observation)

    assert encoded.endswith(b"\n")
    assert json.loads(encoded) == observation
    assert b" " not in encoded


@pytest.mark.parametrize(
    "values",
    [
        [1e308, -1e308],
        [1e308, math.nextafter(1e308, 0.0)],
        [1e308, 1e308, 0.0],
        [-1e308, -1e308, 0.0],
        [1e308, 1e308, -1e308, -1e308],
    ],
)
def test_unrepresentable_population_variance_with_finite_mean(
    values: list[float],
) -> None:
    assert math.isfinite(statistics.mean(values))
    with pytest.raises(OverflowError):
        statistics.pvariance(values)
    with (
        np.errstate(all="raise"),
        pytest.raises(
            DiagnosticInputError, match="population variance is not representable"
        ),
    ):
        variance_observation(values)


@pytest.mark.parametrize("method_name", ["detach", "cpu", "numpy"])
def test_tensor_protocol_failures_are_reported(method_name: str) -> None:
    class BrokenTensor:
        def detach(self) -> BrokenTensor:
            if method_name == "detach":
                raise RuntimeError("broken")
            return self

        def cpu(self) -> BrokenTensor:
            if method_name == "cpu":
                raise RuntimeError("broken")
            return self

        def numpy(self) -> object:
            if method_name == "numpy":
                raise RuntimeError("broken")
            return [[1.0]]

    with pytest.raises(DiagnosticInputError, match=rf"{method_name}\(\) failed"):
        variance_observation(BrokenTensor())


def test_numeric_conversion_and_size_limits_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class InvalidArray:
        def __array__(self) -> object:
            raise TypeError("invalid")

    with pytest.raises(DiagnosticInputError, match="numeric array"):
        variance_observation(InvalidArray())

    monkeypatch.setattr(observations, "_MAX_ELEMENTS", 1)
    with pytest.raises(DiagnosticInputError, match="diagnostic limit"):
        variance_observation([1.0, 2.0])


def test_canonical_and_decomposition_failures_are_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(DiagnosticInputError, match="canonical JSON"):
        canonical_observation_bytes({"invalid": {1, 2}})

    monkeypatch.setattr(
        observations.np.linalg,
        "svd",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            np.linalg.LinAlgError("no convergence")
        ),
    )
    with pytest.raises(DiagnosticInputError, match="SVD did not converge"):
        spectral_observation([[1.0]])


def test_rmt_decomposition_failures_are_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        observations.np.linalg,
        "eigvalsh",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            np.linalg.LinAlgError("no convergence")
        ),
    )
    with pytest.raises(DiagnosticInputError, match="did not converge"):
        rmt_observation([[0.0], [1.0]])


def test_decompositions_reject_nonfinite_library_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        observations.np.linalg,
        "svd",
        lambda *_args, **_kwargs: np.asarray([math.nan]),
    )
    with pytest.raises(DiagnosticInputError, match="non-finite singular values"):
        spectral_observation([[1.0]])

    monkeypatch.setattr(
        observations.np.linalg,
        "eigvalsh",
        lambda *_args, **_kwargs: np.asarray([math.nan]),
    )
    with pytest.raises(DiagnosticInputError, match="non-finite eigenvalues"):
        rmt_observation([[0.0], [1.0]])


def test_rmt_rejects_nonrepresentable_normalization() -> None:
    with pytest.raises(
        DiagnosticInputError, match="normalization is not representable"
    ):
        rmt_observation([[1e308], [-1e308]])
