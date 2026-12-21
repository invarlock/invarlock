"""Render preflight schedules, processor doubles and tokenization contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from invarlock.core.runtime_provider.behavioral_schedule import (
    build_runtime_behavioral_schedule_from_material,
    canonical_runtime_behavioral_schedule_json,
)
from invarlock.core.runtime_provider.types import evaluation_input_parts_sha256
from scripts import qualification_render_preflight as preflight


def _assert_self_authenticated(result: Mapping[str, object]) -> None:
    body = dict(result)
    observed = body.pop("result_sha256")
    payload = json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()
    assert observed == hashlib.sha256(payload).hexdigest()


def _text_schedule(*, expected: str = " A"):
    return build_runtime_behavioral_schedule_from_material(
        dataset_identity={
            "provider": "local",
            "dataset_name": "qualification-fixture",
            "config_name": "records-jsonl-v1",
            "revision": "a" * 64,
            "split": "validation",
        },
        records=[
            {
                "record_id": "example-001",
                "input_parts": [
                    {
                        "kind": "text",
                        "role": "prompt",
                        "text": "Question?",
                        "sha256": hashlib.sha256(b"Question?").hexdigest(),
                    }
                ],
                "expected_output": expected,
            }
        ],
    )


def _multimodal_schedule():
    prompt = "What is shown?"
    return build_runtime_behavioral_schedule_from_material(
        task="vision_text_generation",
        dataset_identity={
            "provider": "local",
            "dataset_name": "qualification-vision-fixture",
            "config_name": "records-jsonl-v1",
            "revision": "b" * 64,
            "split": "validation",
        },
        records=[
            {
                "record_id": "vision-001",
                "input_parts": [
                    {
                        "kind": "text",
                        "role": "prompt",
                        "text": prompt,
                        "sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    },
                    {
                        "kind": "content",
                        "role": "image",
                        "content_id": "image_001",
                        "media_type": "image/png",
                        "byte_length": 100,
                        "sha256": "c" * 64,
                    },
                ],
                "expected_output": "A",
            }
        ],
    )


def _replace_multimodal_record(**changes: object):
    schedule = _multimodal_schedule()
    input_parts = changes.get("input_parts")
    if isinstance(input_parts, tuple):
        changes["input_sha256"] = evaluation_input_parts_sha256(input_parts)
    record = replace(schedule.records[0], **changes)
    return replace(schedule, records=(record,))


def _schedule_cli_args(tmp_path: Path, schedule) -> list[str]:
    payload = canonical_runtime_behavioral_schedule_json(schedule) + b"\n"
    path = tmp_path / "schedule.json"
    path.write_bytes(payload)
    return [
        "--schedule",
        str(path),
        "--schedule-file-sha256",
        "sha256:" + hashlib.sha256(payload).hexdigest(),
        "--schedule-sha256",
        schedule.schedule_sha256,
    ]


def _character_ids(text: str, *, add_special_tokens: bool) -> list[int]:
    ids = [1000 + ord(character) for character in text]
    if add_special_tokens:
        ids.insert(0, 0)
    return ids


class _CharacterTokenizer:
    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        truncation: bool,
        return_tensors: object,
    ) -> Mapping[str, object]:
        assert truncation is False
        assert return_tensors is None
        return {
            "input_ids": _character_ids(text, add_special_tokens=add_special_tokens)
        }

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        return _character_ids(text, add_special_tokens=add_special_tokens)

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        assert clean_up_tokenization_spaces is False
        output = []
        for token_id in token_ids:
            if token_id == 0:
                if not skip_special_tokens:
                    output.append("<s>")
                continue
            output.append(chr(token_id - 1000))
        return "".join(output)


class _BrokenContinuationTokenizer(_CharacterTokenizer):
    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        value = super().decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
        )
        return value.replace(" A", "A")


class _BoundaryTokenizer(_CharacterTokenizer):
    def __init__(self, mode: str) -> None:
        self.mode = mode

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        truncation: bool,
        return_tensors: object,
    ) -> Mapping[str, object]:
        if self.mode == "empty_prompt" and add_special_tokens:
            return {"input_ids": []}
        if self.mode == "empty_expected" and not add_special_tokens:
            return {"input_ids": []}
        return super().__call__(
            text,
            add_special_tokens=add_special_tokens,
            truncation=truncation,
            return_tensors=return_tensors,
        )

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        if self.mode == "empty_prompt" and text == "Question?":
            return []
        return super().encode(text, add_special_tokens=add_special_tokens)

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        if self.mode == "wrong_roundtrip" and skip_special_tokens:
            return "substituted"
        return super().decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
        )


class _ClosableImage:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _Processor:
    def __init__(self, *, token_count: int) -> None:
        self.tokenizer = _CharacterTokenizer()
        self.token_count = token_count

    def apply_chat_template(self, messages: object, **kwargs: object) -> str:
        assert messages
        assert kwargs == {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
        return "<image>What is shown?<assistant>"

    def __call__(self, **kwargs: object) -> Mapping[str, object]:
        assert kwargs["truncation"] is False
        assert kwargs["return_tensors"] == "pt"
        return {"input_ids": [list(range(self.token_count))]}


def _engine_config(*, max_input_len: int = 64, max_seq_len: int = 80):
    return {
        "version": "1",
        "build_config": {
            "max_input_len": max_input_len,
            "max_seq_len": max_seq_len,
        },
        "pretrained_config": {
            "mapping": {
                "world_size": 1,
                "tp_size": 1,
                "pp_size": 1,
                "cp_size": 1,
            }
        },
    }


def _tensorrt_tokenizer_contract(**changes: object) -> dict[str, object]:
    contract: dict[str, object] = {
        "format_version": "invarlock/tensorrt-llm-tokenizer-contract-v1",
        "add_special_tokens": False,
        "skip_special_tokens": True,
        "clean_up_tokenization_spaces": False,
        "eos_token_id": 1,
        "pad_token_id": 0,
        "tokenizer_json": {},
    }
    contract.update(changes)
    return contract


def _install_fake_tokenizer_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    raw: object,
    built: object | None = None,
) -> None:
    tokenizers = SimpleNamespace(Tokenizer=SimpleNamespace(from_str=lambda _value: raw))
    transformers = SimpleNamespace(
        PreTrainedTokenizerFast=lambda **_kwargs: (
            built
            if built is not None
            else SimpleNamespace(eos_token_id=1, pad_token_id=0)
        )
    )

    def import_module(name: str) -> object:
        return tokenizers if name == "tokenizers" else transformers

    monkeypatch.setattr(preflight.importlib, "import_module", import_module)


def _gguf_statement(schedule) -> dict[str, object]:
    expected = schedule.records[0]
    output = expected.expected_output
    return {
        "format_version": preflight.GGUF_PREFIX_FORMAT,
        "schedule_sha256": schedule.schedule_sha256,
        "artifact_sha256": "a" * 64,
        "backend_binary_sha256": "b" * 64,
        "runtime_image_digest": "sha256:" + "c" * 64,
        "prefix_record_count": 1,
        "records": [
            {
                "record_id": expected.record_id,
                "input_sha256": expected.input_sha256,
                "output_text": output,
                "output_sha256": hashlib.sha256(output.encode()).hexdigest(),
            }
        ],
    }
