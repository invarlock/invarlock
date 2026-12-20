"""Deterministic descriptive summaries with no decision authority."""

from __future__ import annotations

import hashlib
import json
import math
import operator
import statistics
import sys
from collections.abc import Mapping, Sequence
from typing import Any, Literal, NotRequired, TypedDict

import numpy as np
import numpy.typing as npt

_FORMAT: Literal["invarlock/diagnostic-observation-v1"] = (
    "invarlock/diagnostic-observation-v1"
)
_MAX_ELEMENTS = 5_000_000


class DiagnosticInputError(ValueError):
    """Raised when a caller-supplied numeric input cannot be summarized."""


class SpectralObservation(TypedDict):
    format: Literal["invarlock/diagnostic-observation-v1"]
    kind: Literal["spectral"]
    status: Literal["observation"]
    method: Literal["exact_svd"]
    input_sha256: str
    rows: int
    columns: int
    rank: int
    singular_value_max: float
    singular_value_min: float
    frobenius_norm: float
    stable_rank: float
    condition_number: float | None
    rank_limit: NotRequired[int]
    minimum_frobenius_error: NotRequired[float]


class RmtObservation(TypedDict):
    format: Literal["invarlock/diagnostic-observation-v1"]
    kind: Literal["rmt"]
    status: Literal["observation"]
    method: Literal[
        "column_standardized_covariance_eigh", "column_standardized_smaller_gram_eigh"
    ]
    gram_dimension: NotRequired[int]
    gram_matrix_bytes: NotRequired[int]
    minimum_upper_edge_distance: NotRequired[float]
    input_sha256: str
    sample_count: int
    feature_count: int
    varying_feature_count: int
    constant_feature_count: int
    aspect_ratio: float
    marchenko_pastur_lower_edge: float
    marchenko_pastur_upper_edge: float
    empirical_eigenvalue_min: float
    empirical_eigenvalue_max: float
    eigenvalues_above_upper_edge: int
    fraction_above_upper_edge: float


class VarianceObservation(TypedDict):
    format: Literal["invarlock/diagnostic-observation-v1"]
    kind: Literal["variance"]
    status: Literal["observation"]
    method: Literal["float64_two_pass"]
    input_sha256: str
    shape: list[int]
    count: int
    mean: float
    minimum: float
    maximum: float
    population_variance: float
    population_standard_deviation: float
    sample_variance: float | None


def _tensor_to_array_candidate(values: object) -> object:
    """Convert torch-like values without importing or depending on torch."""

    candidate = values
    for method_name in ("detach", "cpu"):
        method = getattr(candidate, method_name, None)
        if callable(method):
            try:
                candidate = method()
            except (RuntimeError, TypeError, ValueError) as exc:
                raise DiagnosticInputError(
                    f"tensor-like input {method_name}() failed: {exc}"
                ) from exc
    to_numpy = getattr(candidate, "numpy", None)
    if callable(to_numpy):
        try:
            candidate = to_numpy()
        except (RuntimeError, TypeError, ValueError) as exc:
            raise DiagnosticInputError(
                f"tensor-like input numpy() failed: {exc}"
            ) from exc
    try:
        _check_numeric_entries(candidate)
    except RecursionError as exc:
        raise DiagnosticInputError("input is nested too deeply") from exc
    return candidate


def _check_numeric_entries(candidate: object, *, nested: bool = False) -> None:
    # np.asarray discards masks and can turn booleans into numbers when
    # combining differently typed values or rows.
    if isinstance(candidate, np.ma.MaskedArray) and np.ma.is_masked(candidate):
        raise DiagnosticInputError("diagnostics cannot use masked entries")
    if isinstance(candidate, Sequence) and not isinstance(
        candidate, (str, bytes, bytearray, memoryview, range)
    ):
        kinds = set(map(type, candidate))
        if kinds == {np.ndarray}:
            # An exact type check excludes masked subclasses.
            boolean = any(row.dtype.kind == "b" for row in candidate)
        else:
            boolean = bool in kinds or np.bool_ in kinds
            # Avoid a Python call per value for rows of ordinary numbers.
            if not boolean and not all(
                issubclass(kind, (int, float, np.generic)) for kind in kinds
            ):
                for item in candidate:
                    _check_numeric_entries(item, nested=True)
    else:
        # Top-level dtypes are checked by the caller. Inspect array-like
        # rows before their dtype is lost to promotion.
        boolean = (
            nested
            and not isinstance(candidate, range)
            and np.asarray(candidate).dtype.kind == "b"
        )
    if boolean:
        raise DiagnosticInputError("diagnostics require real numbers, not booleans")


def _integer_array(values: object) -> npt.NDArray[Any]:
    candidate = _tensor_to_array_candidate(values)
    source = np.asarray(candidate)
    if (
        source.dtype.kind == "f"
        and isinstance(candidate, Sequence)
        and 0 < source.size <= _MAX_ELEMENTS
    ):
        # NumPy can promote uint64 mixed with signed integers to float64.
        # Read the original scalars, never the potentially rounded floats.
        original = np.asarray(candidate, dtype=object)
        try:
            return np.fromiter(
                map(operator.index, original.flat), dtype=np.int64, count=original.size
            ).reshape(source.shape)
        except (TypeError, OverflowError):
            # Leave actual floats and out-of-range integers for the caller's
            # existing input-specific error.
            pass
    return source


def _has_inexact_integer(candidate: object, source: npt.NDArray[Any]) -> bool:
    limit = 1 << 53
    if source.dtype.kind in "iu":
        return int(source.min()) < -limit or int(source.max()) > limit
    if isinstance(candidate, np.ndarray):
        return False

    # A mixed sequence can promote to float and round ±(2**53 + 1) to
    # the boundary itself. Only revisit the original values near that limit.
    if float(source.min()) > -limit and float(source.max()) < limit:
        return False
    for value in np.asarray(candidate, dtype=object).flat:
        # An object array can retain a scalar tensor as a single element.
        if not isinstance(value, (int, float, np.generic)):
            scalar = np.asarray(value)
            if scalar.ndim == 0:
                value = scalar.item()
        if isinstance(value, (int, np.integer)) and abs(int(value)) > limit:
            return True
    return False


def _numeric_array(
    values: object, *, label: str, exact_integers: bool = False
) -> npt.NDArray[np.float64]:
    try:
        candidate = _tensor_to_array_candidate(values)
        source = np.asarray(candidate)
    except DiagnosticInputError:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise DiagnosticInputError(
            f"{label} must be a numeric array or tensor"
        ) from exc
    if source.dtype.kind not in {"i", "u", "f"}:
        raise DiagnosticInputError(
            f"{label} must contain real numbers, not {source.dtype}"
        )
    if source.size == 0:
        raise DiagnosticInputError(f"{label} must not be empty")
    if source.size > _MAX_ELEMENTS:
        raise DiagnosticInputError(
            f"{label} exceeds the {_MAX_ELEMENTS}-element diagnostic limit"
        )
    if exact_integers and _has_inexact_integer(candidate, source):
        raise DiagnosticInputError(f"{label} exceeds the exact float64 integer range")
    try:
        array = np.array(source, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise DiagnosticInputError(f"{label} cannot be represented as float64") from exc
    if not bool(np.isfinite(array).all()):
        raise DiagnosticInputError(f"{label} must contain only finite values")
    return array


def _matrix(
    values: object, *, label: str, exact_integers: bool = False
) -> npt.NDArray[np.float64]:
    matrix = _numeric_array(values, label=label, exact_integers=exact_integers)
    if matrix.ndim != 2 or min(matrix.shape) < 1:
        raise DiagnosticInputError(
            f"{label} must be a non-empty two-dimensional matrix"
        )
    return matrix


def _finite_float(value: float | np.floating[Any], *, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise DiagnosticInputError(f"{label} is not representable as finite float64")
    return result


def _input_sha256(array: npt.NDArray[np.float64] | npt.NDArray[np.int64]) -> str:
    """Bind the exact normalized material summarized by a diagnostic."""

    integer = array.dtype.kind == "i"
    little_endian = np.ascontiguousarray(array, dtype="<i8" if integer else "<f8")
    header = json.dumps(
        {
            "dtype": "int64-le" if integer else "float64-le",
            "shape": list(little_endian.shape),
        },
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(len(header).to_bytes(8, "big"))
    digest.update(header)
    digest.update(memoryview(little_endian).cast("B"))
    return digest.hexdigest()


def canonical_observation_bytes(observation: Mapping[str, object]) -> bytes:
    """Serialize one diagnostic result for an evidence-request observation input."""

    try:
        return (
            json.dumps(
                dict(observation),
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise DiagnosticInputError(
            f"diagnostic observation is not canonical JSON: {exc}"
        ) from exc


def spectral_observation(
    values: object, *, rank_limit: int | None = None
) -> SpectralObservation:
    """Summarize a matrix and optionally estimate its best rank-limited approximation.

    The error is an absolute Frobenius norm for unrestricted linear factors.
    """

    matrix = _matrix(
        values, label="spectral input", exact_integers=rank_limit is not None
    )
    if rank_limit is not None and (
        type(rank_limit) is not int or not 0 <= rank_limit <= min(matrix.shape)
    ):
        raise DiagnosticInputError(
            "rank_limit must be an integer from zero to the smaller matrix dimension"
        )
    input_sha256 = _input_sha256(matrix)
    scale = float(np.max(np.abs(matrix)))
    unit = 1.0
    if 0.0 < scale < sys.float_info.min / sys.float_info.epsilon:
        # Keep even the rank cutoff in the normal range. This exact power
        # of two rescales our private copy before SVD can round away a mode.
        unit = sys.float_info.min
        matrix /= unit
        scale /= unit

    try:
        singular_values = np.linalg.svd(matrix, compute_uv=False, hermitian=False)
    except np.linalg.LinAlgError as exc:
        raise DiagnosticInputError(f"exact SVD did not converge: {exc}") from exc
    if not bool(np.isfinite(singular_values).all()):
        raise DiagnosticInputError("exact SVD produced non-finite singular values")
    sigma_max = _finite_float(singular_values[0], label="maximum singular value")
    sigma_min = _finite_float(singular_values[-1], label="minimum singular value")
    frobenius = 0.0
    if scale:
        with np.errstate(under="ignore"):
            normalized_norm = float(np.linalg.norm(matrix / scale))
        frobenius = _finite_float(scale * normalized_norm, label="Frobenius norm")
    stable_rank = (
        0.0
        if sigma_max == 0.0
        else _finite_float((frobenius / sigma_max) ** 2, label="stable rank")
    )
    tolerance = max(matrix.shape) * np.finfo(np.float64).eps * sigma_max
    rank = int(np.count_nonzero(singular_values > tolerance))
    condition_number = (
        _finite_float(sigma_max / sigma_min, label="condition number")
        if sigma_min > tolerance
        else None
    )
    result: SpectralObservation = {
        "format": _FORMAT,
        "kind": "spectral",
        "status": "observation",
        "method": "exact_svd",
        "input_sha256": input_sha256,
        "rows": int(matrix.shape[0]),
        "columns": int(matrix.shape[1]),
        "rank": rank,
        "singular_value_max": sigma_max * unit,
        "singular_value_min": sigma_min * unit,
        "frobenius_norm": frobenius * unit,
        "stable_rank": stable_rank,
        "condition_number": condition_number,
    }
    if rank_limit is not None:
        # Use every discarded mode, including those below the numerical
        # rank cutoff. hypot avoids overflow or underflow from squaring.
        tail = math.hypot(*singular_values[rank_limit:]) if rank_limit else frobenius
        result["rank_limit"] = rank_limit
        result["minimum_frobenius_error"] = _finite_float(
            tail * unit, label="minimum Frobenius error"
        )
        result["input_sha256"] = hashlib.sha256(
            f"rank_limit={rank_limit}:{input_sha256}".encode()
        ).hexdigest()
    return result


def rmt_observation(
    values: object,
    *,
    method: Literal["covariance", "smaller_gram"] = "covariance",
    max_gram_bytes: int = 128 * 1024 * 1024,
) -> RmtObservation:
    """Return standardized covariance eigenvalues relative to MP edges.

    Rows are samples and columns are features. Constant columns are reported and
    excluded before column standardization. The MP edges are theoretical
    references only; the function does not classify the observation.

    ``method="smaller_gram"`` uses the sample Gram matrix for wide input and
    reports its dimension, byte size and distance from the upper reference edge.
    Rounding can change strict edge counts between methods. Both methods reject
    a square allocation above ``max_gram_bytes`` (128 MiB by default); this
    budget does not bound total process memory or decomposition workspace.
    """

    if not isinstance(method, str) or method not in {"covariance", "smaller_gram"}:
        raise DiagnosticInputError("RMT method must be covariance or smaller_gram")
    if type(max_gram_bytes) is not int or max_gram_bytes < 1:
        raise DiagnosticInputError("max_gram_bytes must be a positive integer")
    matrix = _matrix(values, label="RMT input")
    sample_count, feature_count = (int(value) for value in matrix.shape)
    if sample_count < 2:
        raise DiagnosticInputError("RMT input requires at least two sample rows")
    # Rounding the mean of identical values can produce a nonzero deviation.
    minimum = np.min(matrix, axis=0)
    maximum = np.max(matrix, axis=0)
    varying = minimum != maximum
    varying_count = int(np.count_nonzero(varying))
    if varying_count == 0:
        raise DiagnosticInputError("RMT input has no varying feature columns")
    # Hash the private float64 copy before using it as the centering workspace.
    input_sha256 = _input_sha256(matrix)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        # Subtraction is exact for same-sign values within a factor of two.
        # Center their offsets so a rounded mean cannot hide a correlation.
        # This also zeros large constants before they enter the column sums.
        offsets = ((minimum > 0) & (maximum / 2 <= minimum)) | (
            (maximum < 0) & (minimum / 2 >= maximum)
        )
        if np.any(offsets):
            np.subtract(matrix, minimum, out=matrix, where=offsets)
        del minimum, maximum, offsets
        matrix -= np.mean(matrix, axis=0, dtype=np.float64)
        variances = np.mean(matrix * matrix, axis=0, dtype=np.float64)
        # Recompute nonzero subnormal variances in larger units. The power
        # of two cancels during standardization. Keep rejecting zero scales.
        tiny = (variances > 0) & (variances < sys.float_info.min)
        if np.any(tiny):
            np.multiply(matrix, 2.0**512, out=matrix, where=tiny)
            variances = np.mean(matrix * matrix, axis=0, dtype=np.float64)
    scales = np.sqrt(variances)[varying]
    if not np.isfinite(scales).all() or np.any(scales == 0.0):
        raise DiagnosticInputError("RMT normalization is not representable as float64")
    use_dual = method == "smaller_gram" and varying_count > sample_count
    gram_dimension = sample_count if use_dual else varying_count
    gram_bytes = gram_dimension * gram_dimension * np.dtype(np.float64).itemsize
    if gram_bytes > max_gram_bytes:
        raise DiagnosticInputError(
            f"RMT Gram matrix requires {gram_bytes} bytes, exceeding "
            f"max_gram_bytes={max_gram_bytes}; select smaller_gram, a smaller "
            "input, or an explicit larger budget"
        )
    standardized = matrix[:, varying]
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        standardized /= scales
        covariance = (
            standardized @ standardized.T if use_dual else standardized.T @ standardized
        ) / float(sample_count)
    if not bool(np.isfinite(covariance).all()):
        raise DiagnosticInputError("RMT Gram matrix is not representable as float64")
    try:
        eigenvalues = np.linalg.eigvalsh(covariance)
    except np.linalg.LinAlgError as exc:
        raise DiagnosticInputError(
            f"standardized covariance eigendecomposition did not converge: {exc}"
        ) from exc
    if not bool(np.isfinite(eigenvalues).all()):
        raise DiagnosticInputError(
            "standardized covariance produced non-finite eigenvalues"
        )
    # Numerical roundoff can make positive-semidefinite eigenvalues minutely
    # negative. Clamp only that representational artifact for the summary.
    eigenvalues = np.maximum(eigenvalues, 0.0)
    aspect_ratio = varying_count / float(sample_count)
    root_ratio = math.sqrt(aspect_ratio)
    lower_edge = (1.0 - root_ratio) ** 2
    upper_edge = (1.0 + root_ratio) ** 2
    above = int(np.count_nonzero(eigenvalues > upper_edge))
    result: RmtObservation = {
        "format": _FORMAT,
        "kind": "rmt",
        "status": "observation",
        "method": "column_standardized_covariance_eigh",
        "input_sha256": input_sha256,
        "sample_count": sample_count,
        "feature_count": feature_count,
        "varying_feature_count": varying_count,
        "constant_feature_count": feature_count - varying_count,
        "aspect_ratio": _finite_float(aspect_ratio, label="aspect ratio"),
        "marchenko_pastur_lower_edge": _finite_float(
            lower_edge, label="Marchenko-Pastur lower edge"
        ),
        "marchenko_pastur_upper_edge": _finite_float(
            upper_edge, label="Marchenko-Pastur upper edge"
        ),
        "empirical_eigenvalue_min": _finite_float(
            0.0 if use_dual else eigenvalues[0], label="minimum empirical eigenvalue"
        ),
        "empirical_eigenvalue_max": _finite_float(
            eigenvalues[-1], label="maximum empirical eigenvalue"
        ),
        "eigenvalues_above_upper_edge": above,
        "fraction_above_upper_edge": _finite_float(
            above / float(varying_count), label="fraction above upper edge"
        ),
    }

    if method == "smaller_gram":
        # Omitted eigenvalues are zeros in the full feature covariance. Include
        # their distance, without allocating a vector of length varying_count.
        edge_distance = float(np.min(np.abs(eigenvalues - upper_edge)))
        if use_dual:
            edge_distance = min(edge_distance, upper_edge)
        result["method"] = "column_standardized_smaller_gram_eigh"
        result["gram_dimension"] = gram_dimension
        result["gram_matrix_bytes"] = gram_bytes
        result["minimum_upper_edge_distance"] = _finite_float(
            edge_distance, label="minimum upper-edge distance"
        )
    return result


_VARIANCE_BOUNDARY_TOLERANCE = 1e-12


def _near_subnormal_midpoint(steps: float) -> bool:
    # Skip the slow path if a whole step is already within tolerance.
    tol = _VARIANCE_BOUNDARY_TOLERANCE
    return steps < 1 / tol and math.isclose(steps, math.floor(steps) + 0.5, rel_tol=tol)


def _variance_from_sum(
    values: npt.NDArray[np.float64],
    squared_sum: float,
    scale: float,
    *,
    sample: bool,
) -> float:
    label = "sample variance" if sample else "population variance"
    reduced = squared_sum / (values.size - int(sample))
    if scale < 1.0:
        # Measure the result in subnormal steps before rounding. A small
        # reduction error near a half step can change zero to nonzero.
        steps = reduced * (scale / math.ulp(0.0)) * scale
        if not _near_subnormal_midpoint(steps):
            # Squaring the power of two first would itself underflow.
            return reduced * scale * scale
    elif not math.isclose(
        reduced, sys.float_info.max / scale**2, rel_tol=_VARIANCE_BOUNDARY_TOLERANCE
    ):
        return _finite_float(reduced * scale**2, label=label)

    # Use exact input ratios near a rounding or overflow boundary.
    compute = statistics.variance if sample else statistics.pvariance
    try:
        return compute(map(float, values))
    except OverflowError as exc:
        raise DiagnosticInputError(
            f"{label} is not representable as finite float64"
        ) from exc


def _block_sum(values: npt.NDArray[np.float64], magnitude: float) -> float | None:
    """Use exact integer subtotals if every value fits in two parts."""
    # A block of 2**14 integers of magnitude at most 2**39 sums exactly
    # in float64, even in the worst order. Scale only upwards by powers of
    # two so small values cannot underflow before the exactness check.
    block_size = 1 << 14
    shift = 39 - math.frexp(magnitude)[1]
    if shift < 0 or shift >= sys.float_info.max_exp:
        return None
    scale = 2.0**shift
    parts: list[float] = []
    for start in range(0, values.size, block_size):
        low = values[start : start + block_size] * scale
        high = np.rint(low)
        # Subtracting the nearest integer is exact. The remainder is at
        # most 1/2, leaving room to shift it 40 places before summation.
        low -= high
        low *= 2.0**40
        if not np.array_equal(low, np.rint(low)):
            return None
        parts.extend((float(high.sum()), float(low.sum()) * 2.0**-40))
    return math.fsum(parts) / scale


def _signed_mean(values: npt.NDArray[np.float64], magnitude: float) -> float:
    flat = values.ravel(order="K")
    # Use exact ratios if even an intermediate sum might overflow.
    if magnitude >= sys.float_info.max / flat.size:
        return statistics.mean(memoryview(flat))
    total = _block_sum(flat, magnitude) if flat.size >= 1024 else None
    if total is None:
        total = math.fsum(memoryview(flat))
    return total / flat.size


def variance_observation(values: object) -> VarianceObservation:
    """Return a two-pass scalar variance summary over all input elements."""

    array = _numeric_array(values, label="variance input")
    if array.ndim < 1:
        raise DiagnosticInputError("variance input must have at least one dimension")
    flattened = array.reshape(-1)
    count = int(flattened.size)
    minimum = _finite_float(np.min(flattened), label="minimum")
    maximum = _finite_float(np.max(flattened), label="maximum")
    root_count = math.sqrt(count)
    scale = 1.0
    if minimum == maximum:
        mean = minimum if minimum != 0.0 else 0.0
        squared_sum = 0.0
    elif maximum / 2 - minimum / 2 > 2.0**512 * root_count:
        # At least one endpoint is half the range away from the mean.
        # Its contribution alone exceeds float64. Check before summing
        # the inputs so an overflowing sum cannot mask the real error.
        raise DiagnosticInputError(
            "population variance is not representable as finite float64"
        )
    else:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            if minimum < 0 < maximum:
                mean = _signed_mean(flattened, max(-minimum, maximum))
            else:
                mean = _finite_float(np.mean(flattened, dtype=np.float64), label="mean")
            # For same-sign values within a factor of two, subtracting the
            # minimum is exact. Center these offsets so rounding the reported
            # mean to an endpoint cannot inflate the variance.
            use_offsets = (0 < minimum and maximum / 2 <= minimum) or (
                maximum < 0 and minimum / 2 >= maximum
            )
            # At least one deviation is half the range or larger. If its
            # square divided by count could be subnormal, scale the offsets
            # before centering. Even the smallest step then becomes 2**-474.
            if maximum - minimum < 2.0**-510 * root_count:
                scale = 2.0**-600
            if use_offsets or scale < 1.0:
                centered = flattened - minimum
                if scale < 1.0:
                    centered /= scale
                offset_mean = np.mean(centered, dtype=np.float64)
                if not minimum <= mean <= maximum:
                    # Summing nearly equal values can round past an endpoint.
                    # Recover the mean from the offsets instead of clipping it.
                    mean = minimum + float(offset_mean) * scale
                centered -= offset_mean
            else:
                centered = flattened - mean

            # Each residual is at most twice the largest input magnitude.
            # If the sum of squares could reach 2**1024, divide by a power
            # of two above count so the scaled sum fits whenever variance
            # does. Restore the scale only after dividing by the denominator.
            if max(abs(minimum), abs(maximum)) >= 2.0**511 / root_count:
                scale = float(1 << count.bit_length())
                centered /= scale
            if use_offsets or scale != 1.0:
                # Sum the squares in the flat buffer so small residuals
                # accumulate together even after a large first residual.
                np.square(centered, out=centered)
                squared_sum = float(np.sum(centered, dtype=np.float64))
            else:
                squared_sum = float(np.dot(centered, centered))
    population_variance = _variance_from_sum(
        flattened, squared_sum, scale, sample=False
    )
    sample_variance = (
        _variance_from_sum(flattened, squared_sum, scale, sample=True)
        if count > 1
        else None
    )
    if scale < 1.0:
        # A deviation can be representable even when its variance rounds
        # to zero. Check its own rounding boundary before restoring units.
        scaled_std = math.sqrt(squared_sum / count)
        if _near_subnormal_midpoint(scaled_std * (scale / math.ulp(0.0))):
            population_std = statistics.pstdev(map(float, flattened))
        else:
            population_std = scaled_std * scale
    else:
        population_std = math.sqrt(population_variance)
    return {
        "format": _FORMAT,
        "kind": "variance",
        "status": "observation",
        "method": "float64_two_pass",
        "input_sha256": _input_sha256(array),
        "shape": [int(value) for value in array.shape],
        "count": count,
        "mean": mean,
        "minimum": minimum,
        "maximum": maximum,
        "population_variance": population_variance,
        "population_standard_deviation": _finite_float(
            population_std, label="population standard deviation"
        ),
        "sample_variance": sample_variance,
    }


class RoundingObservation(TypedDict):
    format: Literal["invarlock/diagnostic-observation-v1"]
    kind: Literal["rounding"]
    status: Literal["observation"]
    method: Literal["paired_float64"]
    input_sha256: str
    shape: list[int]
    count: int
    changed: int
    mean_error: float
    max_abs_error: float
    rmse: float
    axis: NotRequired[int]
    permutation_sha256: NotRequired[str]
    unaligned_changed: NotRequired[int]


def _permutation(values: object, size: int) -> npt.NDArray[np.int64]:
    """Validate a declared axis order in linear space, without a permutation matrix."""
    message = "permutation must contain each integer index of the axis exactly once"
    try:
        # Reject nested and oversized sequences before NumPy can stack them.
        if isinstance(values, Sequence) and (
            len(values) != size
            or any(not isinstance(i, (int, np.integer)) for i in values)
        ):
            raise DiagnosticInputError(message)
        raw = _integer_array(values)
    except DiagnosticInputError:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise DiagnosticInputError(message) from exc
    if (
        raw.shape != (size,)
        or raw.dtype.kind not in "iu"
        or int(raw.min()) < 0
        or int(raw.max()) >= size
    ):
        raise DiagnosticInputError(message)
    order = np.array(raw, dtype=np.int64, copy=True)
    seen = np.zeros(size, dtype=bool)
    seen[order] = True
    if not seen.all():
        raise DiagnosticInputError(message)
    return order


def rounding_observation(
    reference: object,
    rounded: object,
    *,
    axis: int | None = None,
    permutation: object | None = None,
) -> RoundingObservation:
    """Measure rounded minus reference in the same units, before any overflow.

    Optionally supply an axis and the reference index for each candidate
    position on that axis. Differences can include changes beyond rounding.
    """
    a = _numeric_array(reference, label="rounding reference", exact_integers=True)
    b = _numeric_array(rounded, label="rounded values", exact_integers=True)
    if not a.ndim or a.shape != b.shape:
        raise DiagnosticInputError("expected identical non-scalar rounding shapes")
    inputs = f"{_input_sha256(a)}:{_input_sha256(b)}"
    if axis is not None or permutation is not None:
        if type(axis) is not int or not 0 <= axis < a.ndim or permutation is None:
            raise DiagnosticInputError(
                "expected a valid nonnegative axis and a permutation"
            )
        order = _permutation(permutation, a.shape[axis])
        permutation_sha256 = _input_sha256(order)
        inputs += f":{axis}:{permutation_sha256}"
        unaligned_changed = int(np.count_nonzero(a != b))
        a = np.take(a, order, axis=axis)
        del order
    with np.errstate(over="ignore"):
        error = b - a
    scale = _finite_float(np.max(np.abs(error)), label="maximum absolute error")
    changed = int(np.count_nonzero(error))
    mean_error = rmse = 0.0
    if scale:
        mean_error = _signed_mean(error, scale)
        # Only the squares need scaling. At least one scaled magnitude is 1.
        with np.errstate(under="ignore"):
            error /= scale
            np.square(error, out=error)
            rmse = math.sqrt(float(error.mean())) * scale
    result: RoundingObservation = {
        "format": _FORMAT,
        "kind": "rounding",
        "status": "observation",
        "method": "paired_float64",
        "input_sha256": hashlib.sha256(inputs.encode()).hexdigest(),
        "shape": list(a.shape),
        "count": int(a.size),
        "changed": changed,
        "mean_error": mean_error,
        "max_abs_error": scale,
        "rmse": rmse,
    }
    if axis is not None:
        result["axis"] = axis
        result["permutation_sha256"] = permutation_sha256
        result["unaligned_changed"] = unaligned_changed
    return result


class OverflowObservation(TypedDict):
    format: Literal["invarlock/diagnostic-observation-v1"]
    kind: Literal["overflow"]
    status: Literal["observation"]
    method: Literal["signed_wrapping_add"]
    input_sha256: str
    shape: list[int]
    bits: int
    additions: int
    accumulators: int
    overflow_additions: int
    overflow_rate: float
    net_wrapped: int
    net_wrap_rate: float


def _wrap_counts(terms: npt.NDArray[np.int64], bits: int) -> tuple[int, int]:
    steps = terms.shape[-1]
    max_term = max(abs(int(terms.min())), abs(int(terms.max())))
    if bits < 64 and steps * max_term < 1 << 63:
        # A wrap occurs exactly when the signed modulus quotient changes.
        # Extract the rounding bit separately so adding the bias cannot overflow.
        prefix = terms.cumsum(axis=-1, dtype=np.int64)
        turns = (prefix >> bits) + ((prefix >> (bits - 1)) & 1)
        count = np.count_nonzero(turns[..., 0]) + np.count_nonzero(
            turns[..., 1:] != turns[..., :-1]
        )
        return int(count), int(np.count_nonzero(turns[..., -1]))

    # Use arbitrary-precision prefixes when int64 itself might wrap.
    half = 1 << (bits - 1)
    crossings = net = 0
    for row in terms.reshape(-1, steps):
        total = previous = 0
        for term in row:
            total += int(term)
            quotient = (total + half) >> bits
            crossings += quotient != previous
            previous = quotient
        net += previous != 0
    return crossings, net


def overflow_observation(terms: object, *, bits: int) -> OverflowObservation:
    """Observe zero-initialized signed wrapping sums along the last axis.

    Inputs are pre-addition integer terms in accumulator units. Each overflowing
    addition counts once even if it crosses several moduli. Net counts compare
    each final wrapped state with its exact sum.
    """
    if type(bits) is not int or not 2 <= bits <= 64:
        raise DiagnosticInputError(
            "signed accumulator bits must be an integer from 2 to 64"
        )
    try:
        source = _integer_array(terms)
    except DiagnosticInputError:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise DiagnosticInputError("expected an array of integer terms") from exc
    if not source.ndim or not 0 < source.size <= _MAX_ELEMENTS:
        raise DiagnosticInputError(
            f"expected non-scalar input of 1 to {_MAX_ELEMENTS} terms"
        )
    if source.dtype.kind not in "iu" or int(source.max()) >= 1 << 63:
        raise DiagnosticInputError("all terms must be integers representable as int64")
    values = np.array(source, dtype=np.int64, copy=True)
    crossings, net = _wrap_counts(values, bits)
    additions = int(values.size)
    cells = additions // values.shape[-1]
    inputs = hashlib.sha256(f"{bits}:{_input_sha256(values)}".encode()).hexdigest()
    return {
        "format": _FORMAT,
        "kind": "overflow",
        "status": "observation",
        "method": "signed_wrapping_add",
        "input_sha256": inputs,
        "shape": list(values.shape),
        "bits": bits,
        "additions": additions,
        "accumulators": cells,
        "overflow_additions": crossings,
        "overflow_rate": crossings / additions,
        "net_wrapped": net,
        "net_wrap_rate": net / cells,
    }


class MoeRoutingObservation(TypedDict):
    format: Literal["invarlock/diagnostic-observation-v1"]
    kind: Literal["moe_routing"]
    status: Literal["observation"]
    method: Literal["aligned_token_expert_weights"]
    input_sha256: str
    tokens: int
    num_experts: int
    capacity: int | None
    reference_assignments: int
    subject_assignments: int
    removed_assignments: int
    added_assignments: int
    missing_fraction: float | None
    last_token_missing_fraction: float | None
    changed_assignment_tokens: int
    weight_only_tokens: int
    mean_weight_l1: float
    max_weight_l1: float
    last_token_weight_l1: float
    reference_unrouted_tokens: int
    subject_unrouted_tokens: int
    newly_unrouted_tokens: int
    expert_load_l1: int
    reference_max_load: int
    subject_max_load: int
    reference_excess_assignments: int | None
    subject_excess_assignments: int | None


def _routes(
    ids: object, weights: object, num_experts: int, label: str
) -> tuple[
    npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64], int, str
]:
    try:
        raw = _integer_array(ids)
    except DiagnosticInputError:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise DiagnosticInputError(f"invalid {label} expert IDs") from exc
    if (
        raw.ndim != 2
        or not 0 < raw.size <= _MAX_ELEMENTS
        or raw.dtype.kind not in "iu"
        or int(raw.min()) < -1
        or int(raw.max()) >= num_experts
    ):
        raise DiagnosticInputError(
            f"expected a bounded integer {label} token by slot matrix with valid expert IDs"
        )
    experts = np.asarray(raw, dtype=np.int64)
    gates = _numeric_array(
        weights, label=f"{label} routing weights", exact_integers=True
    )
    if (
        gates.shape != experts.shape
        or np.any(gates < 0)
        or np.any((experts < 0) & (gates != 0))
    ):
        raise DiagnosticInputError(
            f"expected matching nonnegative {label} weights and zero weight for padding"
        )
    # Encode only positive assignments. The limits on tokens and expert
    # count keep every key within int64 without allocating tokens x experts.
    rows, slots = np.nonzero(gates)
    active = experts[rows, slots]
    keys = rows.astype(np.int64) * num_experts + active
    loads = np.bincount(active, minlength=num_experts).astype(np.int64, copy=False)
    return (
        keys,
        gates[rows, slots],
        loads,
        len(gates),
        f"{_input_sha256(experts)}:{_input_sha256(gates)}",
    )


def moe_routing_observation(
    reference_ids: object,
    reference_weights: object,
    subject_ids: object,
    subject_weights: object,
    *,
    num_experts: int,
    capacity: int | None = None,
) -> MoeRoutingObservation:
    """Compare sparse expert deliveries for one aligned, unpadded token group.

    Each side supplies token-by-slot integer IDs and nonnegative weights.
    Positive slots must be unique by expert within a token. Zero weights
    are inactive, including optional -1 padding. Slot widths may differ.
    Capacity measures excess active assignments per expert in this group.
    """
    if type(num_experts) is not int or not 1 <= num_experts <= _MAX_ELEMENTS:
        raise DiagnosticInputError(
            f"num_experts must be an integer from 1 to {_MAX_ELEMENTS}"
        )
    if capacity is not None and (
        type(capacity) is not int or not 0 <= capacity < 1 << 63
    ):
        raise DiagnosticInputError("capacity must be a nonnegative int64")
    a, wa, left, tokens, ha = _routes(
        reference_ids, reference_weights, num_experts, "reference"
    )
    b, wb, right, count, hb = _routes(
        subject_ids, subject_weights, num_experts, "subject"
    )
    if tokens != count:
        raise DiagnosticInputError("expected the same number of aligned tokens")
    both, inverse = np.unique(np.concatenate((a, b)), return_inverse=True)
    ix, iy = inverse[: len(a)], inverse[len(a) :]
    size = len(both)
    if np.any(np.bincount(ix) > 1) or np.any(np.bincount(iy) > 1):
        raise DiagnosticInputError("duplicate active expert for one token")
    x = np.zeros(size, dtype=np.float64)
    y = np.zeros(size, dtype=np.float64)
    x[ix], y[iy] = wa, wb
    # The sorted keys also fix summation order across slot permutations.
    row = both // num_experts
    reference = np.bincount(row[x > 0], minlength=tokens)
    subject = np.bincount(row[y > 0], minlength=tokens)
    removed = np.bincount(row[y == 0], minlength=tokens)
    added = np.bincount(row[x == 0], minlength=tokens)
    changed = (removed + added) > 0
    with np.errstate(over="ignore"):
        drift = np.bincount(row, weights=np.abs(x - y), minlength=tokens)
    maximum = _finite_float(drift.max(), label="maximum token routing drift")
    with np.errstate(under="ignore"):
        mean_drift = float(np.mean(drift / maximum)) * maximum if maximum else 0.0
    missing = int(removed.sum())
    digest = hashlib.sha256(f"{num_experts}:{capacity}:{ha}:{hb}".encode()).hexdigest()

    def excess(loads: npt.NDArray[np.int64]) -> int | None:
        return None if capacity is None else int(np.maximum(loads - capacity, 0).sum())

    return {
        "format": _FORMAT,
        "kind": "moe_routing",
        "status": "observation",
        "method": "aligned_token_expert_weights",
        "input_sha256": digest,
        "tokens": tokens,
        "num_experts": num_experts,
        "capacity": capacity,
        "reference_assignments": len(a),
        "subject_assignments": len(b),
        "removed_assignments": missing,
        "added_assignments": int(added.sum()),
        "missing_fraction": missing / len(a) if len(a) else None,
        "last_token_missing_fraction": int(removed[-1]) / int(reference[-1])
        if reference[-1]
        else None,
        "changed_assignment_tokens": int(changed.sum()),
        "weight_only_tokens": int(np.count_nonzero(~changed & (drift > 0))),
        "mean_weight_l1": mean_drift,
        "max_weight_l1": maximum,
        "last_token_weight_l1": float(drift[-1]),
        "reference_unrouted_tokens": int(np.count_nonzero(reference == 0)),
        "subject_unrouted_tokens": int(np.count_nonzero(subject == 0)),
        "newly_unrouted_tokens": int(
            np.count_nonzero((reference > 0) & (subject == 0))
        ),
        "expert_load_l1": int(np.abs(left - right).sum()),
        "reference_max_load": int(left.max()),
        "subject_max_load": int(right.max()),
        "reference_excess_assignments": excess(left),
        "subject_excess_assignments": excess(right),
    }


__all__ = [
    "canonical_observation_bytes",
    "DiagnosticInputError",
    "MoeRoutingObservation",
    "OverflowObservation",
    "RmtObservation",
    "RoundingObservation",
    "SpectralObservation",
    "VarianceObservation",
    "moe_routing_observation",
    "overflow_observation",
    "rmt_observation",
    "rounding_observation",
    "spectral_observation",
    "variance_observation",
]
