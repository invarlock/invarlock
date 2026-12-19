"""Missing entries must never contribute their backing values to observations."""

from collections import deque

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


@pytest.mark.parametrize("hidden", [0, 1])
@pytest.mark.parametrize(
    "observe",
    [
        variance_observation,
        spectral_observation,
        rmt_observation,
        lambda x: rounding_observation([[1, 0], [0, 0]], x),
        lambda x: overflow_observation(x, bits=8),
        lambda x: moe_routing_observation(
            x, [[1, 0], [0, 1]], [[1], [0]], [[1], [1]], num_experts=2
        ),
        lambda x: moe_drop_observation(
            [[1, 0], [0, 1]], [[1, 0], [0, 0]], expert_output_l2=x
        ),
    ],
    ids=["variance", "spectral", "rmt", "rounding", "overflow", "routing", "drop"],
)
def test_masked_entries_are_unavailable(observe, hidden):
    data = np.array([[1, 0], [0, hidden]])
    values = np.ma.array(data, mask=False)
    assert observe(values) == observe(data)
    values.mask[1, 1] = True
    with pytest.raises(DiagnosticInputError, match="masked"):
        observe(values)


def test_nested_rows_and_tensor_conversion_retain_masks():
    row = np.ma.array([127, 1], mask=[False, True])

    class Terms:
        def numpy(self):
            return row

    for values in ([row], (row,), (row.data, row), deque([row]), Terms()):
        with pytest.raises(DiagnosticInputError, match="masked"):
            overflow_observation(values, bits=8)
    assert overflow_observation([row.data], bits=8)["overflow_additions"] == 1
    assert overflow_observation(np.ma.array(row.data), bits=8) == overflow_observation(
        row.data, bits=8
    )


@pytest.mark.parametrize("masked", [np.ma.masked, np.ma.array(3, mask=True)])
@pytest.mark.filterwarnings("error")
def test_masked_scalars_are_rejected_before_array_conversion(masked):
    with pytest.raises(DiagnosticInputError, match="masked"):
        variance_observation([masked, 1])


def test_invalid_recursive_input_raises_a_diagnostic_error():
    rows = []
    rows.append(rows)
    with pytest.raises(DiagnosticInputError):
        variance_observation(rows)
