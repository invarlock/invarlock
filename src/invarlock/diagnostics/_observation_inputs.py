"""Normalize diagnostic arrays and bind the exact material being summarized."""

from __future__ import annotations

import hashlib
import json
import math
import operator
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt


class DiagnosticInputError(ValueError):
    """Raised when a caller-supplied numeric input cannot be summarized."""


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


def _integer_array(values: object, *, max_elements: int) -> npt.NDArray[Any]:
    candidate = _tensor_to_array_candidate(values)
    source = np.asarray(candidate)
    if (
        source.dtype.kind == "f"
        and isinstance(candidate, Sequence)
        and 0 < source.size <= max_elements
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


def _float64_array(
    values: object, *, label: str, exact_integers: bool, max_elements: int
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
    if source.size > max_elements:
        raise DiagnosticInputError(
            f"{label} exceeds the {max_elements}-element diagnostic limit"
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
