"""Worker reservations must survive empty decode quanta, aborts and refills."""

import pytest

from invarlock.runtime_providers.vllm_steps import Stepper
from invarlock.workflows.contracts import digest
from tests.workflows.test_continuous import Steps, request


def _worker():
    model = {
        "settings": {"scheduler": "continuous-v1", "cache": True},
        "batch_size": 3,
        "batch_tokens": 48,
        "output": 8,
        "context": 48,
    }
    engine = Steps()
    engine.emit = lambda: []
    return engine, Stepper(engine, model, None)


def test_empty_quanta_check_limits_without_rereading_live_prompts():
    engine, runner = _worker()
    jobs = [request(i, i, n=8) for i in range(3)]
    expected = {"done": [], "cancelled": [], "active": [j["id"] for j in jobs]}
    assert runner.tick(jobs, []) == expected
    reads = []

    class Observe(dict):
        def __getitem__(self, key):
            if key in ("tokens", "scope"):
                reads.append(key)
            return super().__getitem__(key)

    for key, item in runner.live.items():
        runner.live[key] = Observe(item)
    for _ in range(4):
        assert runner.tick([], []) == expected
    assert not reads
    assert engine.steps == 40
    runner.model["batch_tokens"] -= 1
    with pytest.raises(ValueError, match="active token budget"):
        runner.tick([], [])
    assert engine.steps == 40
    runner.close()


def test_release_exact_prompt_on_abort_and_completion():
    engine, runner = _worker()
    a, b = request(1, 1, n=6), request(2, 2, n=26)
    runner.tick([a, b], [])
    # Mutating the caller's job cannot alter the accepted prompt or its credits.
    b["tokens"].clear()
    for invalid in ([], [a["id"]]):
        with pytest.raises(ValueError, match="active token budget"):
            runner.tick([request(3, 1 if invalid else 3, n=7)], invalid)
    assert not engine.aborts and len(engine.adds) == 2
    c = request(3, 1, n=6)
    frame = runner.tick([c], [a["id"]])
    assert frame["active"] == [b["id"], c["id"]]
    assert engine.aborts == [[a["id"]]]
    assert engine.adds[0][1]["cache_salt"] == engine.adds[-1][1]["cache_salt"]
    engine.emit = None
    assert runner.tick([], [])["done"][0]["id"] == c["id"]
    with pytest.raises(ValueError, match="active token budget"):
        runner.tick([request(4, 1, n=7)], [])
    assert runner.tick([request(4, 1, n=6)], [])["active"] == [b["id"]]
    result = runner.tick([], [])["done"][0]["reply"]
    assert result["input_tokens"] == 26
    assert result["rendered"] == digest([1] * 26)
    assert not runner.tick([request(5, 5, n=40)], [])["active"]
    runner.close()
