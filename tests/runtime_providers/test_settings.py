"""Integer domains shared by runtime settings, including zero-valued seeds."""

import pytest

from invarlock.core.runtime_provider.types import JSONScalar
from invarlock.runtime_providers._settings import required_integer


@pytest.mark.parametrize("value", [None, False, True, -1, 1.0, "1"])
def test_reject_ambiguous_or_negative_settings(value: JSONScalar) -> None:
    with pytest.raises(ValueError, match="^seed must be a non-negative integer$"):
        required_integer({"seed": value}, "seed", positive=False)
    with pytest.raises(ValueError, match="^batch_size must be a positive integer$"):
        required_integer({"batch_size": value}, "batch_size", positive=True)


def test_seed_and_batch_size_have_different_lower_bounds() -> None:
    assert required_integer({"seed": 0}, "seed", positive=False) == 0
    assert required_integer({"batch_size": 1}, "batch_size", positive=True) == 1
    with pytest.raises(ValueError, match="^batch_size must be a positive integer$"):
        required_integer({"batch_size": 0}, "batch_size", positive=True)
    with pytest.raises(ValueError, match="^seed must be a non-negative integer$"):
        required_integer({}, "seed", positive=False)
