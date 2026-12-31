"""Fast preflight must retain the same unpadded per-request counts and token digests."""

import pytest

from invarlock.runtime_providers.vllm_offline import OfflineEngine
from invarlock.workflows.contracts import digest


class Tokenizer:
    is_fast = True

    def __init__(self):
        self.batches = []
        self.singles = []

    def apply_chat_template(self, messages, **kw):
        assert kw == {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
        return messages[0]["content"] + "!"

    def encode(self, text, **kw):
        assert kw == {"add_special_tokens": False, "truncation": False}
        self.singles.append(text)
        return list(text.encode())

    def __call__(self, texts, **kw):
        assert kw == {
            "add_special_tokens": False,
            "truncation": False,
            "padding": False,
            "return_attention_mask": False,
            "return_token_type_ids": False,
        }
        self.batches.append(texts)
        return {"input_ids": [list(s.encode()) for s in texts]}


def worker(tokenizer):
    engine = object.__new__(OfflineEngine)
    engine.model = {"settings": {"scheduler": "continuous-v1"}}
    engine.tokenizer = tokenizer
    engine.stepper = None
    return engine


def count(engine, texts):
    return engine.run(
        {
            "op": "count",
            "messages": [[{"role": "user", "content": text}] for text in texts],
        }
    )


def test_fast_preflight_matches_scalar_and_preserves_repeated_views():
    texts = ["short", "שלום" * 512, "short", "a\nb"]
    tok = Tokenizer()
    engine = worker(tok)
    result = count(engine, texts)
    assert tok.batches == [[s + "!" for s in texts]] and not tok.singles
    assert result == [
        {
            "input_tokens": len((s + "!").encode()),
            "rendered": digest(list((s + "!").encode())),
        }
        for s in texts
    ]
    assert engine._pending_renders is None
    tok.is_fast = False
    assert count(engine, texts) == result
    assert tok.singles == tok.batches[0]


def test_preflight_does_not_change_legacy_or_inference_worker_rendering():
    tok = Tokenizer()
    engine = worker(tok)
    count(engine, ["one"])
    engine.stepper = object()
    count(engine, ["two", "three"])
    engine.model = {"settings": {}}
    engine.stepper = None
    count(engine, ["four", "five"])
    assert (
        tok.singles == ["one!", "two!", "three!", "four!", "five!"] and not tok.batches
    )


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [[1]],
        [[1], []],
        [[1], "oops"],
        None,
        [[True], [1]],
        [[1], [-1]],
        [[1], [2**32]],
        [[1], [1, True]],
        [[1], [1, 1.0]],
        [[1], [1, -1]],
        [[1], [1, 2**32]],
    ],
)
def test_incomplete_preflight_batches_fail_closed(rows):
    class Broken(Tokenizer):
        def __call__(self, texts, **kw):
            return {"input_ids": rows}

    with pytest.raises(ValueError, match="tokenizer batch"):
        count(worker(Broken()), ["one", "two"])


def test_fast_preflight_accepts_unsigned_token_boundaries():
    class Boundary(Tokenizer):
        def __call__(self, texts, **kw):
            return {"input_ids": [[0, 2**32 - 1], [0]]}

    assert count(worker(Boundary()), ["one", "two"]) == [
        {"input_tokens": 2, "rendered": digest([0, 2**32 - 1])},
        {"input_tokens": 1, "rendered": digest([0])},
    ]
