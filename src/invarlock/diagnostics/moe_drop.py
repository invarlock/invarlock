"""Observation-only measurements for capacity drops at one MoE layer."""

from __future__ import annotations

import hashlib
from fractions import Fraction
from typing import Literal, TypedDict

import numpy as np
import numpy.typing as npt

from .observations import (
    _FORMAT,
    DiagnosticInputError,
    _finite_float,
    _input_sha256,
    _numeric_array,
)


class TokenSummary(TypedDict):
    total: float
    mean: float
    maximum: float
    last: float


class MoeDropObservation(TypedDict):
    format: Literal["invarlock/diagnostic-observation-v1"]
    kind: Literal["moe_drop"]
    status: Literal["observation"]
    method: Literal["aligned_capacity_drops"]
    input_sha256: str
    tokens: int
    slots: int
    dropped_assignments: int
    lost_gate_mass: TokenSummary
    dropped_output_l2: TokenSummary | None
    weighted_output_l2: TokenSummary | None


def _summary(values: npt.NDArray[np.float64]) -> TokenSummary:
    with np.errstate(over="ignore"):
        per_token = values.sum(axis=1)
        total = _finite_float(per_token.sum(), label="drop total")
    return {
        "total": total,
        "mean": total / len(per_token),
        "maximum": float(per_token.max()),
        "last": float(per_token[-1]),
    }


def _weighted_summary(
    lost: npt.NDArray[np.float64], norms: npt.NDArray[np.float64]
) -> TokenSummary:
    try:
        with np.errstate(under="raise"):
            products = lost * norms
    except FloatingPointError:
        # A gate is at most one. Its product can underflow even when a sum
        # across slots or tokens is representable. Round each summary once.
        total = maximum = last = Fraction()
        for gates, lengths in zip(lost, norms, strict=True):
            last = Fraction()
            for gate, length in zip(gates, lengths, strict=True):
                if gate and length:
                    last += Fraction(float(gate)) * Fraction(float(length))
            maximum = max(maximum, last)
            total += last
        try:
            finite_total = float(total)
        except OverflowError as exc:
            raise DiagnosticInputError(
                "drop total is not representable as finite float64"
            ) from exc
        return {
            "total": finite_total,
            "mean": float(total / len(lost)),
            "maximum": float(maximum),
            "last": float(last),
        }
    return _summary(products)


def moe_drop_observation(
    gate_weights: object,
    delivered_weights: object,
    *,
    expert_output_l2: object | None = None,
) -> MoeDropObservation:
    """Summarize losses on aligned token-by-slot matrices at one admission step.

    Each delivered slot must retain its gate or become zero. Supply pre-gate
    output vector norms from the same inputs, optionally zero outside dropped
    slots. Magnitudes are sums of individual norms, before vector cancellation.
    """
    gate = _numeric_array(gate_weights, label="gate weights", exact_integers=True)
    sent = _numeric_array(
        delivered_weights, label="delivered weights", exact_integers=True
    )
    if gate.ndim != 2 or sent.shape != gate.shape or np.any((gate < 0) | (gate > 1)):
        raise DiagnosticInputError(
            "expected aligned token by slot matrices with gates in [0, 1]"
        )
    if np.any((sent != 0) & (sent != gate)):
        raise DiagnosticInputError("delivered gates must be unchanged or zero")
    dropped = (gate > 0) & (sent == 0)
    lost = gate - sent
    inputs = [_input_sha256(gate), _input_sha256(sent)]
    raw = weighted = None
    if expert_output_l2 is not None:
        norms = _numeric_array(
            expert_output_l2, label="expert output norms", exact_integers=True
        )
        if norms.shape != gate.shape or np.any(norms < 0):
            raise DiagnosticInputError(
                "expected aligned nonnegative expert output norms"
            )
        inputs.append(_input_sha256(norms))
        raw = _summary(np.where(dropped, norms, 0.0))
        weighted = _weighted_summary(lost, norms)
    return {
        "format": _FORMAT,
        "kind": "moe_drop",
        "status": "observation",
        "method": "aligned_capacity_drops",
        "input_sha256": hashlib.sha256(":".join(inputs).encode("ascii")).hexdigest(),
        "tokens": gate.shape[0],
        "slots": gate.shape[1],
        "dropped_assignments": int(dropped.sum()),
        "lost_gate_mass": _summary(lost),
        "dropped_output_l2": raw,
        "weighted_output_l2": weighted,
    }
