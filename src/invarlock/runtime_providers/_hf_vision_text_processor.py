"""Processor identity, prompt encoding and exact-match decoding for vision-text models."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from invarlock.core.runtime_provider import (
    RuntimeExecutionSettings,
    exact_match_output_text,
)


def _json_safe(value: object) -> object:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    raise ValueError("processor contract contains a non-JSON value")


def processor_contract_bytes(processor: object) -> bytes:
    """Serialize the live image processor, tokenizer, and chat-template contract."""

    tokenizer = getattr(processor, "tokenizer", None)
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if tokenizer is None or not callable(get_vocab):
        raise ValueError("vision-text processor must expose a tokenizer vocabulary")
    vocab = get_vocab()
    if not isinstance(vocab, Mapping) or not vocab:
        raise ValueError("vision-text tokenizer vocabulary is unavailable")
    normalized_vocab: dict[str, int] = {}
    for token, token_id in vocab.items():
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise ValueError("vision-text tokenizer vocabulary is invalid")
        normalized_vocab[str(token)] = token_id
    image_processor = getattr(processor, "image_processor", None)
    image_to_dict = getattr(image_processor, "to_dict", None)
    if not callable(image_to_dict):
        raise ValueError("vision-text image processor configuration is unavailable")
    image_config = image_to_dict()
    if not isinstance(image_config, Mapping) or not image_config:
        raise ValueError("vision-text image processor configuration is unavailable")
    chat_template = getattr(processor, "chat_template", None)
    if not isinstance(chat_template, str) or not chat_template:
        chat_template = getattr(tokenizer, "chat_template", None)
    if not isinstance(chat_template, str) or not chat_template:
        raise ValueError("vision-text chat template is unavailable")
    payload = {
        "format_version": "invarlock/hf-vision-text-processor-contract-v1",
        "processor_class": (
            processor.__class__.__module__ + "." + processor.__class__.__qualname__
        ),
        "image_processor": _json_safe(image_config),
        "tokenizer_class": (
            tokenizer.__class__.__module__ + "." + tokenizer.__class__.__qualname__
        ),
        "tokenizer_vocab": normalized_vocab,
        "special_tokens": _json_safe(getattr(tokenizer, "special_tokens_map", {})),
        "chat_template": chat_template,
    }
    return json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _close_image(image: object) -> None:
    close = getattr(image, "close", None)
    if callable(close):
        close()


@dataclass(frozen=True, repr=False)
class VisionTextProcessor:
    """Bind processor APIs once before the batch enters inference mode."""

    processor_call: Callable[..., object]
    apply_template: Callable[..., object]
    decoder: Callable[..., object]

    @classmethod
    def bind(cls, processor: object) -> VisionTextProcessor:
        processor_call = processor if callable(processor) else None
        apply_template = getattr(processor, "apply_chat_template", None)
        decoder = getattr(processor, "batch_decode", None)
        if (
            not callable(processor_call)
            or not callable(apply_template)
            or not callable(decoder)
        ):
            raise RuntimeError("vision-text processor APIs are unavailable")
        return cls(processor_call, apply_template, decoder)

    def _render_prompt(self, prompt: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        rendered = self.apply_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not isinstance(rendered, str) or not rendered:
            raise RuntimeError("vision-text chat template returned no text")
        return rendered

    def encode(
        self,
        prompt: str,
        image: object,
        *,
        device: object,
        settings: RuntimeExecutionSettings,
    ) -> dict[str, Any]:
        try:
            rendered = self._render_prompt(prompt)
        except BaseException:
            # Keep the template error primary if closing the image also fails.
            with suppress(Exception):
                _close_image(image)
            raise
        try:
            encoded = self.processor_call(
                text=rendered,
                images=image,
                return_tensors="pt",
                truncation=False,
                max_length=settings.context_length,
            )
        finally:
            _close_image(image)
        if not isinstance(encoded, Mapping) or "input_ids" not in encoded:
            raise RuntimeError("vision-text processor returned invalid inputs")
        model_inputs = {
            key: value.to(device)
            for key, value in encoded.items()
            if hasattr(value, "to")
        }
        input_ids = model_inputs.get("input_ids")
        if (
            input_ids is None
            or getattr(input_ids, "ndim", None) != 2
            or input_ids.shape[0] != 1
        ):
            raise RuntimeError("vision-text input_ids are invalid")
        if input_ids.shape[1] < 1 or input_ids.shape[1] > settings.context_length:
            raise ValueError(
                "vision-text input exceeds the authenticated context length"
            )
        return model_inputs

    def decode(self, generated: Any, *, input_ids: Any, torch: ModuleType) -> str:
        sequences = getattr(generated, "sequences", generated)
        if getattr(sequences, "ndim", None) != 2 or sequences.shape[0] != 1:
            raise RuntimeError("vision-text generation returned invalid IDs")
        prompt_length = int(input_ids.shape[1])
        if sequences.shape[1] >= prompt_length and bool(
            torch.equal(sequences[:, :prompt_length], input_ids)
        ):
            sequences = sequences[:, prompt_length:]
        decoded = self.decoder(
            sequences,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if not isinstance(decoded, list) or len(decoded) != 1:
            raise RuntimeError("vision-text decoder returned invalid output")
        return exact_match_output_text(decoded[0])
