"""Numeric observations must not interpret mixed-in flags as zero or one."""

import numpy as np
import pytest

from invarlock.diagnostics import (
    DiagnosticInputError,
    moe_drop_observation,
    moe_routing_observation,
    overflow_observation,
    rmt_observation,
    rounding_observation,
    spectral_observation,
    variance_observation,
)


@pytest.mark.parametrize(
    "observe",
    [
        spectral_observation,
        rmt_observation,
        variance_observation,
        lambda x: rounding_observation([[1, 0], [0, 1]], x),
        lambda x: overflow_observation(x, bits=8),
        lambda x: moe_routing_observation(
            [[1, 0], [0, 1]], [[1, 0], [0, 1]], x, [[1, 0], [0, 1]], num_experts=2
        ),
        lambda x: moe_drop_observation(x, [[0, 0], [0, 0]]),
    ],
    ids=["spectral", "rmt", "variance", "rounding", "overflow", "routing", "drop"],
)
def test_mixed_boolean_and_numeric_entries(observe):
    numeric = [[1, 0], [0, 1]]
    assert observe(numeric) == observe(np.array(numeric))
    for rows in ([[True, 0], [0, 1]], ((1, 0), (np.bool_(False), 1))):
        with pytest.raises(DiagnosticInputError, match="boolean"):
            observe(rows)


def test_mixed_array_rows_keep_their_types():
    numbers = np.array([127, 1])
    flags = np.array([False, True])

    class Terms:
        def numpy(self):
            return [numbers, flags]

    for terms in (
        [np.array(True), 127],
        [numbers, flags],
        (numbers, np.ma.array(flags, mask=False)),
        (numbers, memoryview(flags)),
        Terms(),
    ):
        with pytest.raises(DiagnosticInputError, match="boolean"):
            overflow_observation(terms, bits=8)
    assert (
        overflow_observation([numbers, flags.astype(int)], bits=8)["overflow_additions"]
        == 1
    )


def test_boolean_array_protocol_in_numeric_sequence():
    class Flags:
        def __array__(self, dtype=None, copy=None):
            return np.array([True, False], dtype=dtype)

    with pytest.raises(DiagnosticInputError, match="boolean"):
        overflow_observation([Flags(), [127, 1]], bits=8)
