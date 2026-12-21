"""Causal text scoring for one authenticated Transformers evaluation record."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from typing import Any, cast

from invarlock.core.runtime_provider import (
    EvaluationRecord,
    RuntimeExecutionSettings,
    RuntimeScoringRecord,
    evaluation_input_parts_sha256,
    exact_match_output_text,
)
from invarlock.runtime_providers._hf_transformers_identity import _sha256


def _hf_model_inputs(
    *,
    record: EvaluationRecord,
    tokenizer_call: Callable[..., object],
    settings: RuntimeExecutionSettings,
    device: object,
) -> Any:
    if len(record.input_parts) != 1 or (
        record.input_parts[0].kind != "text" or record.input_parts[0].role != "prompt"
    ):
        raise ValueError(
            "built-in HF causal execution requires one prompt text input part"
        )
    expected_input_sha256 = evaluation_input_parts_sha256(record.input_parts)
    if expected_input_sha256 != record.input_sha256:
        raise ValueError("runtime evaluation input does not match input_sha256")
    encoded = tokenizer_call(
        record.input_text,
        add_special_tokens=True,
        max_length=settings.context_length,
        return_tensors="pt",
        truncation=False,
    )
    if not isinstance(encoded, Mapping) or "input_ids" not in encoded:
        raise RuntimeError("strict HF tokenizer did not return input_ids")
    model_inputs = {
        key: value.to(device) for key, value in encoded.items() if hasattr(value, "to")
    }
    input_ids = model_inputs.get("input_ids")
    if input_ids is None or input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise RuntimeError("strict HF tokenizer returned invalid input_ids")
    if input_ids.shape[1] < 1:
        raise RuntimeError("strict HF tokenizer returned empty input_ids")
    if input_ids.shape[1] > settings.context_length:
        raise ValueError("strict HF prompt exceeds the authenticated context length")
    return input_ids


def _hf_causal_logits(model: object, torch: Any, window: Any) -> Any:
    result = cast(Any, model)(
        input_ids=window,
        attention_mask=torch.ones_like(window),
        return_dict=True,
        use_cache=False,
    )
    logits = getattr(result, "logits", None)
    if (
        logits is None
        or logits.ndim != 3
        or logits.shape[0] != 1
        or logits.shape[1] != window.shape[1]
        or not bool(torch.isfinite(logits[:, -1, :]).all())
    ):
        raise RuntimeError("strict HF model returned invalid causal logits")
    return logits


def _hf_target_logprob(logits: Any, target_id: int, torch: Any) -> float:
    # Exclude the target before summing its competitors. Including its unit
    # mass in a low-precision softmax can erase a small, representable loss.
    last = logits[0, -1]
    if last.device.type == "mps":
        last = last.cpu()
    scores = last.double()
    relative = scores - scores[target_id]
    relative[target_id] = -math.inf
    log_odds = float(torch.logsumexp(relative, dim=0).item())
    return -(max(log_odds, 0.0) + math.log1p(math.exp(-abs(log_odds))))


def _hf_normalized_nll(
    *,
    record: EvaluationRecord,
    tokenizer_call: Callable[..., object],
    decode: Callable[..., object],
    model: object,
    torch: Any,
    input_ids: Any,
    device: object,
    settings: RuntimeExecutionSettings,
    deadline: float,
) -> tuple[float, int, int]:
    if record.expected_output is None:
        raise ValueError("strict HF normalized NLL requires expected_output")
    target = tokenizer_call(
        record.expected_output,
        add_special_tokens=False,
        return_tensors="pt",
        truncation=False,
    )
    if not isinstance(target, Mapping) or "input_ids" not in target:
        raise RuntimeError("strict HF tokenizer did not return target input_ids")
    target_ids = target["input_ids"]
    if hasattr(target_ids, "to"):
        target_ids = target_ids.to(device)
    if (
        not hasattr(target_ids, "ndim")
        or target_ids.ndim != 2
        or target_ids.shape[0] != 1
        or target_ids.shape[1] < 1
    ):
        raise RuntimeError("strict HF tokenizer returned invalid target input_ids")
    target_count = int(target_ids.shape[1])
    if target_count > settings.max_output_tokens:
        raise ValueError("strict HF normalized NLL target exceeds max_output_tokens")
    # Copy each row once for decoding and reuse the same target IDs for scoring.
    prompt_ids = [int(value) for value in input_ids[0].tolist()]
    continuation_ids = [int(value) for value in target_ids[0].tolist()]
    decoded_prompt = decode(
        prompt_ids,
        clean_up_tokenization_spaces=False,
        skip_special_tokens=False,
    )
    decoded_continuation = decode(
        prompt_ids + continuation_ids,
        clean_up_tokenization_spaces=False,
        skip_special_tokens=False,
    )
    if (
        not isinstance(decoded_prompt, str)
        or not isinstance(decoded_continuation, str)
        or decoded_continuation != decoded_prompt + record.expected_output
    ):
        raise ValueError(
            "strict HF normalized NLL target is not an exact tokenizer continuation "
            "of the prompt"
        )
    prompt_count = int(input_ids.shape[1])
    history = input_ids
    target_logprobs: list[float] = []
    for target_index, target_id in enumerate(continuation_ids):
        if target_index == 1:
            # The first prediction needs only the prompt. Build all later
            # prefixes once, excluding the final token that is never an input.
            history = torch.cat((input_ids, target_ids[:, :-1]), dim=1)
        if time.monotonic() >= deadline:
            raise TimeoutError("strict HF normalized NLL scoring timed out")
        end = prompt_count + target_index
        window = history[:, max(0, end - settings.context_length) : end]
        logits = _hf_causal_logits(model, torch, window)
        if target_id < 0 or target_id >= logits.shape[-1]:
            raise RuntimeError("strict HF target token is outside the model vocabulary")
        value = _hf_target_logprob(logits, target_id, torch)
        if not math.isfinite(value) or value > 0:
            raise RuntimeError("strict HF model returned an invalid target logprob")
        target_logprobs.append(value)
    return (
        math.fsum(target_logprobs),
        target_count,
        len(record.expected_output.encode("utf-8")),
    )


def _hf_exact_match_output(
    *,
    tokenizer: object,
    decode: Callable[..., object],
    model: object,
    torch: Any,
    input_ids: Any,
    settings: RuntimeExecutionSettings,
    deadline: float,
) -> str:
    generated = input_ids
    new_tokens: list[int] = []
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    for _ in range(settings.max_output_tokens):
        if time.monotonic() >= deadline:
            raise TimeoutError("strict HF causal scoring timed out")
        window = generated[:, -settings.context_length :]
        logits = _hf_causal_logits(model, torch, window)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        token_id = int(next_token.item())
        new_tokens.append(token_id)
        generated = torch.cat((generated, next_token), dim=1)
        if (
            isinstance(eos_token_id, int)
            and not isinstance(eos_token_id, bool)
            and token_id == eos_token_id
        ):
            break
    output = decode(
        new_tokens,
        clean_up_tokenization_spaces=False,
        skip_special_tokens=True,
    )
    try:
        return exact_match_output_text(output)
    except ValueError as exc:
        raise RuntimeError(
            "strict HF tokenizer returned invalid user-visible text"
        ) from exc


def _hf_score_record(
    *,
    record: EvaluationRecord,
    metric: str,
    tokenizer: object,
    tokenizer_call: Callable[..., object],
    decode: Callable[..., object],
    model: object,
    torch: Any,
    device: object,
    settings: RuntimeExecutionSettings,
) -> RuntimeScoringRecord:
    deadline = time.monotonic() + settings.timeout_seconds
    input_ids = _hf_model_inputs(
        record=record,
        tokenizer_call=tokenizer_call,
        settings=settings,
        device=device,
    )
    nll_facts = None
    output_text = None
    if metric == "normalized_nll_per_utf8_byte":
        nll_facts = _hf_normalized_nll(
            record=record,
            tokenizer_call=tokenizer_call,
            decode=decode,
            model=model,
            torch=torch,
            input_ids=input_ids,
            device=device,
            settings=settings,
            deadline=deadline,
        )
    elif metric == "exact_match":
        output_text = _hf_exact_match_output(
            tokenizer=tokenizer,
            decode=decode,
            model=model,
            torch=torch,
            input_ids=input_ids,
            settings=settings,
            deadline=deadline,
        )
    else:
        raise ValueError(f"unsupported built-in HF metric {metric!r}")
    return RuntimeScoringRecord(
        record_id=record.record_id,
        input_sha256=record.input_sha256,
        status="ok",
        output_text=output_text,
        output_sha256=(
            _sha256(output_text.encode("utf-8")) if output_text is not None else None
        ),
        logprob_sum=(nll_facts[0] if nll_facts else None),
        token_count=(nll_facts[1] if nll_facts else None),
        utf8_byte_count=(nll_facts[2] if nll_facts else None),
    )
