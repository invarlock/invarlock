"""Count commitments must validate the original token types before packing."""

from array import array
from types import SimpleNamespace

import pytest

from invarlock.runtime_providers import vllm_offline
from invarlock.runtime_providers.vllm_steps import Prompt
from invarlock.workflows.contracts import digest


class _Token(int):
    pass


class _Short(list):
    def __len__(self):
        return 1


def _counter(ids, pending):
    engine = object.__new__(vllm_offline.OfflineEngine)
    engine.model = {
        "settings": {"scheduler": "continuous-v1"},
        "context": 32768,
        "output": 8,
    }
    engine.stepper = None
    engine.tokenizer = SimpleNamespace(
        apply_chat_template=lambda *args, **kw: "prompt",
        encode=lambda *args, **kw: ids,
    )
    if pending:
        engine._pending_renders = vllm_offline._PendingRenders(4)
    return engine


@pytest.mark.parametrize(
    "ids", [[_Token(1)], [True], [1.0], [-1], [2**32], [], _Short([1, 2])]
)
@pytest.mark.parametrize("mode", ["direct", "preflight", "pending"])
def test_count_refuses_invalid_ids_before_packing(ids, mode):
    worker = _counter(ids, mode == "pending")
    with pytest.raises(ValueError, match="token"):
        if mode == "direct":
            worker.generate_tokens([ids], "count")
        else:
            worker.run({"op": "count", "messages": [[]]})
    if mode == "pending":
        assert not worker._pending_renders.entries


def test_long_count_keeps_exact_snapshot_and_unsigned_boundaries():
    ids = [0] * 20898 + [2**32 - 1]
    worker = _counter(ids, True)
    expected = digest(ids)
    assert worker.run({"op": "count", "messages": [[]]}) == [
        {"input_tokens": 20899, "rendered": expected}
    ]
    ids.clear()
    assert digest(worker._admission_prompt([]).ids) == expected


class _PackedSubclass(array):
    def __iter__(self):
        return iter([True])


def test_pending_snapshot_is_typed_immutable_and_committed_again():
    worker = _counter([0, 1, 2**32 - 1], True)
    (counted,) = worker.run({"op": "count", "messages": [[]]})
    pending = worker._pending_renders
    _, key, packed = pending.entries[0]
    packed[1] = 7
    prompt = pending.take(key)
    packed[1] = 9
    assert type(prompt) is Prompt and type(prompt.ids) is tuple
    assert prompt.ids == (0, 7, 2**32 - 1)
    assert prompt.rendered == digest(prompt.ids) != counted["rendered"]
    assert pending.size == 0 and pending.take(key) is None
    assert not prompt.matches([False, 7, 2**32 - 1])
    assert not prompt.matches([0, 7.0, 2**32 - 1])


@pytest.mark.parametrize(
    "packed",
    [array("I"), array("i", [1]), array("Q", [1]), _PackedSubclass("I", [1]), [1]],
)
def test_reject_unexpected_pending_storage(packed):
    worker = _counter([1], True)
    worker.run({"op": "count", "messages": [[]]})
    pending = worker._pending_renders
    deadline, key, _ = pending.entries[0]
    pending.entries[0] = deadline, key, packed
    with pytest.raises(ValueError, match="token"):
        pending.take(key)


def test_raw_tokenizers_cannot_use_packed_storage():
    packed = array("I", [1])
    with pytest.raises(ValueError, match="token"):
        Prompt.freeze(packed)
    worker = _counter(packed, True)
    with pytest.raises(ValueError, match="token"):
        worker.run({"op": "count", "messages": [[]]})
    assert not worker._pending_renders.entries


def test_no_pending_encoding_on_platforms_without_unsigned_32bit_arrays(monkeypatch):
    monkeypatch.setattr(vllm_offline, "UINT32_ARRAYS", False)
    tokens = [0, 2**32 - 1]
    worker = _counter(tokens, True)
    (counted,) = worker.run({"op": "count", "messages": [[]]})
    assert not worker._pending_renders.entries
    assert (
        worker._admission_prompt([]).rendered == counted["rendered"] == digest(tokens)
    )


def test_cache_hit_requires_fresh_commitment_before_dispatch():
    worker = _counter([1], True)
    worker.stepper = object()
    (counted,) = worker.run({"op": "count", "messages": [[]]})
    pending = worker._pending_renders
    pending.entries[0][2][0] = 2
    job = {
        "id": digest(1),
        "scope": digest(2),
        "messages": [],
        "rendered": counted["rendered"],
    }
    with pytest.raises(ValueError, match="rendered prompt changed"):
        worker.run({"op": "tick", "add": [job], "cancel": []})
    assert not pending.entries
    with pytest.raises(ValueError, match="token"):
        pending.remember(b"key", (True,))
