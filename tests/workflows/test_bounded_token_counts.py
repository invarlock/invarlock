"""Large count groups stay ordered without retaining every expanded token row."""

from weakref import ref

import pytest

from invarlock.runtime_providers import vllm_offline
from invarlock.workflows.contracts import digest


class Row(list):
    pass


class CountingTokenizer:
    def __init__(self, fast):
        self.is_fast = fast
        self.live = []
        self.groups = []

    def apply_chat_template(self, messages, **kw):
        return messages[0]["content"] + "!"

    def encode(self, text, **kw):
        assert kw == {"add_special_tokens": False, "truncation": False}
        assert not any(item() is not None for item in self.live)
        row = Row(text.encode())
        self.live = [ref(row)]
        return row

    def __call__(self, texts, **kw):
        assert not kw["truncation"] and not kw["padding"]
        assert not any(item() is not None for item in self.live)
        self.groups.append(texts)
        rows = [Row(text.encode()) for text in texts]
        self.live = [ref(row) for row in rows]
        return {"input_ids": rows}


def count(tok, texts, *, collection=False):
    engine = object.__new__(vllm_offline.OfflineEngine)
    engine.model = {
        "settings": {"scheduler": "continuous-v1"},
        "context": 4096,
        "output": 16,
    }
    engine.tokenizer = tok
    engine.stepper = object() if collection else None
    if collection:
        engine._pending_renders = vllm_offline._PendingRenders(4)
    return engine.run(
        {
            "op": "count",
            "messages": [[{"role": "user", "content": t}] for t in texts],
        }
    )


def expected(texts):
    return [
        {"input_tokens": len(row), "rendered": digest(list(row))}
        for row in ((text + "!").encode() for text in texts)
    ]


@pytest.mark.parametrize("collection", [True, False])
def test_scalar_counts_release_each_row_including_oversized_prompts(collection):
    tok = CountingTokenizer(collection)
    texts = ["same", "é" * 21000, "same"]
    assert count(tok, texts, collection=collection) == expected(texts)
    assert not tok.groups


def test_fast_preflight_bounds_formatted_text_and_keeps_order(monkeypatch):
    monkeypatch.setattr(vllm_offline, "_PREFLIGHT_CHARS", 6, raising=False)
    tok = CountingTokenizer(True)
    texts = ["aa", "bb", "bb", "x" * 7, "一", "aa", "cc"]
    assert count(tok, texts) == expected(texts)
    assert tok.groups == [
        ["aa!", "bb!"],
        ["bb!"],
        ["xxxxxxx!"],
        ["一!", "aa!"],
        ["cc!"],
    ]


def test_bad_later_batch_rejects_entire_count(monkeypatch):
    monkeypatch.setattr(vllm_offline, "_PREFLIGHT_CHARS", 6, raising=False)

    class Broken(CountingTokenizer):
        def __call__(self, texts, **kw):
            result = super().__call__(texts, **kw)
            if len(self.groups) == 2:
                result["input_ids"][-1][-1] = False
            return result

    with pytest.raises(ValueError, match="invalid tokenizer batch"):
        count(Broken(True), ["aa", "bb", "cc", "dd"])
