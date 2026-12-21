"""TensorRT-LLM tokenizer binding, sampling parameters and generation checks."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

from invarlock.output_text_contract import exact_match_output_text

_MAX_OUTPUT_BYTES = 2 * 1024 * 1024


class TensorRTLLMRunnerError(RuntimeError):
    """Raised when the connector cannot satisfy its closed contract."""


class _Constructor(Protocol):
    def __call__(self, *args: object, **kwargs: object) -> object: ...


@dataclass(frozen=True)
class _Backend:
    llm: _Constructor
    sampling_params: _Constructor
    fast_tokenizer: _Constructor
    raw_tokenizer_from_str: Callable[[str], object]


@dataclass(frozen=True)
class _TokenizerContract:
    tokenizer_json: Mapping[str, object]
    eos_token_id: int
    pad_token_id: int
    add_special_tokens: bool
    skip_special_tokens: bool
    clean_up_tokenization_spaces: bool


@dataclass(frozen=True)
class _ExecutionSettings:
    allow_network: bool
    batch_size: int
    context_length: int
    max_output_tokens: int
    seed: int
    timeout_seconds: int


def _tokenizer_from_contract(contract: _TokenizerContract, backend: _Backend) -> object:
    tokenizer_payload = json.dumps(
        contract.tokenizer_json,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    try:
        raw_tokenizer = backend.raw_tokenizer_from_str(tokenizer_payload)
        id_to_token = getattr(raw_tokenizer, "id_to_token")  # noqa: B009
        eos_token = id_to_token(contract.eos_token_id)
        pad_token = id_to_token(contract.pad_token_id)
        if not isinstance(eos_token, str) or not isinstance(pad_token, str):
            raise TensorRTLLMRunnerError(
                "tokenizer contract special token IDs are unavailable"
            )
        tokenizer = backend.fast_tokenizer(
            tokenizer_object=raw_tokenizer,
            eos_token=eos_token,
            pad_token=pad_token,
            clean_up_tokenization_spaces=contract.clean_up_tokenization_spaces,
        )
        if (
            getattr(tokenizer, "eos_token_id", None) != contract.eos_token_id
            or getattr(tokenizer, "pad_token_id", None) != contract.pad_token_id
        ):
            raise TensorRTLLMRunnerError(
                "tokenizer contract special token IDs do not round-trip"
            )
    except TensorRTLLMRunnerError:
        raise
    except Exception as exc:
        raise TensorRTLLMRunnerError(
            "tokenizer contract cannot initialize the pinned tokenizer API"
        ) from exc
    return tokenizer


def _prompt_token_ids(
    tokenizer: object,
    input_text: str,
    *,
    add_special_tokens: bool,
) -> tuple[int, ...]:
    try:
        encode = getattr(tokenizer, "encode")  # noqa: B009
        token_ids = encode(
            input_text,
            add_special_tokens=add_special_tokens,
        )
    except Exception as exc:
        raise TensorRTLLMRunnerError("prompt tokenization failed") from exc
    if not isinstance(token_ids, list) or any(
        isinstance(token_id, bool) or not isinstance(token_id, int)
        for token_id in token_ids
    ):
        raise TensorRTLLMRunnerError("prompt tokenization returned invalid IDs")
    return tuple(token_ids)


def _checked_prompt_tokens(
    prompts: tuple[str, ...],
    tokenizer: object,
    *,
    add_special_tokens: bool,
    settings: _ExecutionSettings,
    max_seq_len: int,
) -> list[tuple[int, ...]]:
    prompt_token_ids: list[tuple[int, ...]] = []
    for prompt in prompts:
        token_ids = _prompt_token_ids(
            tokenizer,
            prompt,
            add_special_tokens=add_special_tokens,
        )
        prompt_token_ids.append(token_ids)
        if len(token_ids) > settings.context_length:
            raise TensorRTLLMRunnerError(
                "prompt exceeds the authenticated context length"
            )
        if len(token_ids) + settings.max_output_tokens > max_seq_len:
            raise TensorRTLLMRunnerError(
                "prompt and output exceed the engine sequence limit"
            )
    return prompt_token_ids


def _sampling_parameters(
    backend: _Backend,
    tokenizer_contract: _TokenizerContract,
    settings: _ExecutionSettings,
) -> object:
    return backend.sampling_params(
        add_special_tokens=tokenizer_contract.add_special_tokens,
        best_of=1,
        detokenize=True,
        end_id=tokenizer_contract.eos_token_id,
        exclude_input_from_output=True,
        max_tokens=settings.max_output_tokens,
        n=1,
        pad_id=tokenizer_contract.pad_token_id,
        seed=settings.seed,
        skip_special_tokens=tokenizer_contract.skip_special_tokens,
        temperature=0.0,
        top_k=1,
        use_beam_search=False,
    )


def _validated_generation_output(
    output: object,
    *,
    expected_prompt: str | None = None,
    expected_prompt_token_ids: tuple[int, ...] | None = None,
) -> str:
    if getattr(output, "finished", None) is not True:
        raise TensorRTLLMRunnerError("generation did not finish")
    if expected_prompt is not None:
        if getattr(output, "prompt", None) != expected_prompt:
            raise TensorRTLLMRunnerError(
                "batched generation output prompt order does not match the request"
            )
        observed_prompt_token_ids = getattr(output, "prompt_token_ids", None)
        if (
            not isinstance(observed_prompt_token_ids, list)
            or any(
                isinstance(token_id, bool) or not isinstance(token_id, int)
                for token_id in observed_prompt_token_ids
            )
            or tuple(observed_prompt_token_ids) != expected_prompt_token_ids
        ):
            raise TensorRTLLMRunnerError(
                "batched generation output prompt tokens do not match the request"
            )
    completions = getattr(output, "outputs", None)
    if not isinstance(completions, list) or len(completions) != 1:
        raise TensorRTLLMRunnerError(
            "generation returned an unsupported completion count"
        )
    text = getattr(completions[0], "text", None)
    try:
        text = exact_match_output_text(text)
    except ValueError as exc:
        raise TensorRTLLMRunnerError(
            "generation output is not valid user-visible text"
        ) from exc
    if len(text.encode("utf-8")) > _MAX_OUTPUT_BYTES:
        raise TensorRTLLMRunnerError("generation output exceeds the byte limit")
    return text


def _validated_outputs(
    output: object,
    prompts: tuple[str, ...],
    prompt_token_ids: list[tuple[int, ...]],
    *,
    batched: bool,
) -> tuple[str, ...]:
    if not batched and isinstance(output, list):
        raise TensorRTLLMRunnerError(
            "single-record generation returned a batched response"
        )
    if batched:
        if not isinstance(output, list) or len(output) != len(prompts):
            raise TensorRTLLMRunnerError(
                "batched generation output count does not match the request"
            )
        return tuple(
            _validated_generation_output(
                item,
                expected_prompt=prompt,
                expected_prompt_token_ids=token_ids,
            )
            for item, prompt, token_ids in zip(
                output, prompts, prompt_token_ids, strict=True
            )
        )
    return (_validated_generation_output(output),)
