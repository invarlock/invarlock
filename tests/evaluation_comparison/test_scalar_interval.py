"""Exact replay of paired scalar confidence intervals."""

from __future__ import annotations

import pytest

from invarlock.evaluation_comparison import comparison

_SEED = "sha256:" + "35" * 32


def test_paired_scalar_interval_replays_interpolated_endpoints() -> None:
    baseline = [0.25, 1.25, 2.0, -2.0, 0.5, 1.5, 0.0, 3.0, 2.5, 1.0, 0.75]
    candidate = [0.01, 1.1, 1.8, -2.7, 0.3, 1.8, 0.88, 3.99, 2.6, 0.25, 0.7]

    # Both percentiles fall between distinct means in the reference sample.
    assert comparison._interval(baseline, candidate, lambda: _SEED, False) == {
        "lower": -0.2943863636363636,
        "upper": 0.33588636363636387,
        "method": "paired_mean_shake256_percentile_v1",
        "mass": 0.95,
        "replicates": 2048,
    }


@pytest.mark.parametrize("force_portable", [False, True])
def test_rejected_words_refill_only_the_missing_draws(
    monkeypatch: pytest.MonkeyPatch, force_portable: bool
) -> None:
    if force_portable:
        monkeypatch.setattr(comparison, "_NATIVE_LITTLE_ENDIAN_UINT64", False)

    # For six scores the last four uint64 values must be rejected.
    ceiling = 2**64 - 4
    blocks = [
        [ceiling] * 6,
        [ceiling - 1, ceiling, 1, 256, ceiling + 3, ceiling + 2],
        [ceiling, 0, 1, 3, 5, 4],
    ]
    calls = 0

    class FixedStream:
        def __init__(self, label: bytes) -> None:
            nonlocal calls
            replicate, self.block = divmod(calls, len(blocks))
            assert label == f"{_SEED}:{replicate}:{self.block}".encode()
            calls += 1

        def digest(self, length: int) -> bytes:
            assert length == 6 * 8
            return b"".join(v.to_bytes(8, "little") for v in blocks[self.block])

    monkeypatch.setattr(comparison.hashlib, "shake_256", FixedStream)
    scores = [1e16, 1.0, 2.0, -1e16, 4.0, 8.0]
    result = comparison._interval([0.0] * 6, scores, lambda: _SEED, False)

    # Accepted indices are 5, 1, 4, 0, 1, 3. The last two words are surplus.
    assert result["lower"] == result["upper"] == 14 / 6
    assert calls == 2048 * len(blocks)
