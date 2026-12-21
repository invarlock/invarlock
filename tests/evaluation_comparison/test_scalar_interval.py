"""Exact replay of paired scalar confidence intervals."""

from __future__ import annotations

import builtins
import hashlib
import math
import struct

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
    _check_rejected_words(monkeypatch)


def _require_numpy_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("numpy")

    def unexpected_scalar_path(stream: bytes) -> None:
        pytest.fail("expected the array path to consume the sample")

    monkeypatch.setattr(comparison, "_bootstrap_words", unexpected_scalar_path)


def test_numpy_replays_rejected_words_and_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_numpy_sampling(monkeypatch)
    monkeypatch.setattr(comparison, "_NUMPY_BOOTSTRAP_MIN_PAIRS", 6)
    _check_rejected_words(monkeypatch)


def _check_rejected_words(monkeypatch: pytest.MonkeyPatch) -> None:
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


@pytest.mark.parametrize("count", [4096, 4097])
def test_large_scalar_draws_replay_each_sample_with_numpy(
    monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    _require_numpy_sampling(monkeypatch)
    scores = [1e16, 1.0, -1e16, 0.1, 0.0] * (count // 5) + [1.25] * (count % 5)
    original_fsum = math.fsum
    calls = 0

    def check_sample(sample: list[float]) -> float:
        nonlocal calls
        stream = hashlib.shake_256(f"{_SEED}:{calls}:0".encode()).digest(count * 8)
        assert sample == [
            scores[word % count] for (word,) in struct.iter_unpack("<Q", stream)
        ]
        calls += 1
        return original_fsum(sample)

    monkeypatch.setattr(comparison, "BOOTSTRAP_REPLICATES", 4)
    monkeypatch.setattr(comparison.math, "fsum", check_sample)
    result = comparison._interval([0.0] * count, scores, lambda: _SEED, False)
    assert calls == result["replicates"] == 4


@pytest.mark.parametrize("failure", [ImportError, OSError, RuntimeError, ValueError])
def test_numpy_import_is_optional_and_limited_to_large_varying_samples(
    monkeypatch: pytest.MonkeyPatch, failure: type[Exception]
) -> None:
    original_import = builtins.__import__
    attempts = 0

    def blocked(name, *args, **kwargs):
        nonlocal attempts
        if name == "numpy":
            attempts += 1
            raise failure("unavailable array implementation")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    monkeypatch.setattr(comparison, "_NUMPY_BOOTSTRAP_MIN_PAIRS", 3)
    comparison._interval([0.0, 0.0], [0.1, 0.2], lambda: _SEED, False)
    comparison._interval([0.0] * 3, [0.1] * 3, lambda: _SEED, False)
    assert attempts == 0

    sample = comparison._bootstrap_sampler([0.1, 0.2, 0.3])
    assert sample(struct.pack("<QQQ", 1, 2**64 - 1, 256)) == [0.2, 0.2]
    assert attempts == 1


def test_incompatible_array_operation_replays_the_same_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(comparison, "_NUMPY_BOOTSTRAP_MIN_PAIRS", 3)
    sample = comparison._bootstrap_sampler([0.1, 0.2, 0.3])

    calls = 0

    def incompatible(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise TypeError("incompatible unsigned word type")

    monkeypatch.setattr(np, "frombuffer", incompatible)
    assert sample(struct.pack("<QQQ", 0, 2**64 - 1, 2)) == [0.1, 0.3]
    assert sample(struct.pack("<QQQ", 2, 1, 0)) == [0.3, 0.2, 0.1]
    assert calls == 1
