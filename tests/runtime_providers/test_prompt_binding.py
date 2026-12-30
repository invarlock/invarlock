"""A worker must bind both token values and their JSON types."""

from types import SimpleNamespace

import pytest

from invarlock.runtime_providers.vllm_offline import OfflineEngine
from invarlock.runtime_providers.vllm_steps import Stepper
from invarlock.workflows.contracts import digest
from tests.workflows.test_continuous import Steps, request


def _worker():
    model = {
        "settings": {"scheduler": "continuous-v1", "cache": False},
        "batch_size": 2,
        "context": 16,
        "batch_tokens": 16,
        "output": 4,
    }
    engine = Steps()
    worker = object.__new__(OfflineEngine)
    worker.model = model
    worker.stepper = Stepper(engine, model, None)
    return worker, engine


@pytest.mark.parametrize("returned", [True, 1.0])
def test_prompt_echo_rejects_numerically_equal_non_ids(returned):
    worker, backend = _worker()
    worker.render = lambda messages: [1]
    job = {"id": digest(1), "scope": digest(2), "messages": [], "rendered": digest([1])}
    backend.emit = lambda: []
    worker.run({"op": "tick", "add": [job], "cancel": []})
    backend.active[job["id"]]["prompt_token_ids"][0] = returned
    backend.emit = None
    with pytest.raises(ValueError, match="engine changed prompt tokens"):
        worker.run({"op": "tick", "add": [], "cancel": []})
    worker.stepper.close()


class _WrongLength(list):
    def __len__(self):
        return 1


@pytest.mark.parametrize("tokens", [_WrongLength([1] * 13), [-1], [2**32], b"\x01"])
def test_invalid_refill_cannot_release_live_credits(tokens):
    worker, backend = _worker()
    backend.emit = lambda: []
    job = request(1, 1, 1)
    worker.stepper.tick([job], [])
    with pytest.raises(ValueError):
        worker.stepper.tick([{**request(2, 1), "tokens": tokens}], [job["id"]])
    assert not backend.aborts and list(backend.active) == [job["id"]]
    worker.stepper.close()


@pytest.mark.parametrize("change", [True, 1.0, 7])
def test_batch_prompt_echo_does_not_share_the_callers_buffer(change):
    worker, _ = _worker()

    def submit(prompts, *args, **kwargs):
        ids = prompts[0]["prompt_token_ids"]
        ids[0] = change
        choice = SimpleNamespace(text="ok", token_ids=[2], finish_reason="stop")
        return [SimpleNamespace(prompt_token_ids=ids, outputs=[choice], finished=True)]

    worker.engine = SimpleNamespace(generate=submit)
    worker.sampling = None
    original = [[1]]
    with pytest.raises(ValueError, match="mismatched generation"):
        worker.generate_tokens(original, "generate")
    assert original == [[1]] and type(original[0][0]) is int


@pytest.mark.parametrize("ids", [[0, 2**32 - 1], (1, 2, 3)])
def test_integer_prompt_echo_keeps_rendered_identity(ids):
    worker, engine = _worker()
    key = digest(1)
    result = worker.stepper.tick([{"scope": digest(2), "tokens": ids, "id": key}], [])
    assert result["done"][0]["reply"]["rendered"] == digest(ids)
    worker.stepper.close()


def test_abort_does_not_share_the_live_cancellation_buffer():
    worker, backend = _worker()
    backend.emit = lambda: []
    a, b = request(1, 1), request(2, 1)
    worker.stepper.tick([a], [])
    abort = backend.abort_request

    def consume(keys):
        abort(keys)
        keys.clear()

    backend.abort_request = consume
    result = worker.stepper.tick([b], [a["id"]])
    assert result == {"active": [b["id"]], "done": [], "cancelled": [a["id"]]}
    assert worker.stepper._prompt_tokens == len(b["tokens"])
    worker.stepper.close()


def test_generated_evidence_requires_the_declared_length():
    from tests.runtime_providers.test_vllm_token_evidence import complete, model

    backend = Steps()
    stepper = Stepper(backend, model(), None)
    job = request(1, 1)
    backend.emit = lambda: [complete(backend, job, _WrongLength([2] * 4))]
    with pytest.raises(ValueError, match="invalid generated token sequence"):
        stepper.tick([job], [])
    stepper.close()


@pytest.mark.parametrize("ids", [b"\x01", iter([1]), _WrongLength([1, 2])])
def test_reject_noncanonical_tokenizer_inputs_before_submission(ids):
    worker, backend = _worker()
    worker.render = lambda messages: ids
    job = {
        "id": digest(1),
        "scope": digest(2),
        "messages": [],
        "rendered": digest([1, 2] if isinstance(ids, list) else [1]),
    }
    with pytest.raises(ValueError, match="invalid prompt"):
        worker.run({"op": "tick", "add": [job], "cancel": []})
    assert not backend.adds


def test_generated_receipt_uses_snapshot_count():
    from tests.runtime_providers.test_vllm_token_evidence import complete, model

    class ChangingLength(list):
        calls = 0

        def __len__(self):
            self.calls += 1
            return 1 if self.calls == 1 else 2

    backend = Steps()
    stepper = Stepper(backend, model(), None)
    job = request(1, 1)
    backend.emit = lambda: [complete(backend, job, ChangingLength([2]))]
    reply = stepper.tick([job], [])["done"][0]["reply"]
    assert reply["tokens"]["sha256"] == digest([2]) and reply["output_tokens"] == 1
    stepper.close()


def test_prompt_range_checks_use_only_bounded_exact_integer_snapshots(monkeypatch):
    from invarlock.runtime_providers import vllm_steps as steps

    original = steps.array
    sizes = []

    def checked(code, ids):
        assert type(ids) is tuple and all(type(n) is int for n in ids)
        sizes.append(len(ids))
        return original(code, ids)

    monkeypatch.setattr(steps, "array", checked)
    valid = (0, 2**32 - 1)
    assert steps.Prompt.freeze(valid).rendered == digest(valid)
    for bad in (True, 1.0, -1, 2**32, 2**120):
        with pytest.raises(ValueError, match="invalid prompt token ID"):
            steps.Prompt.freeze((0, bad))
    if steps.UINT32_ARRAYS:
        assert sizes == [2, 2, 2, 2]
    sizes.clear()
    huge = (1,) * (2**18 + 1)
    assert steps._valid_ids(huge, 2**32)
    assert not steps._valid_ids((*huge, 2**32), 2**32)
    assert not steps._valid_ids((2**31,), 2**31)
    monkeypatch.setattr(steps, "UINT32_ARRAYS", False)
    assert steps._valid_ids(valid, 2**32)
    assert not steps._valid_ids((-1,), 2**32)
    assert not steps._valid_ids((2**32,), 2**32)
    assert not sizes
