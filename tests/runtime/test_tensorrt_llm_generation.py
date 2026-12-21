"""Check TensorRT tokenizer bindings and single-record and batch generation."""

from types import SimpleNamespace

import pytest

from invarlock.runtime_providers import tensorrt_llm_runner as runner

_CONTRACT = runner._TokenizerContract(
    tokenizer_json={"version": "1"},
    eos_token_id=1,
    pad_token_id=0,
    add_special_tokens=False,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False,
)


def test_fast_tokenizer_must_preserve_special_token_ids() -> None:
    backend = runner._Backend(
        llm=object,
        sampling_params=object,
        raw_tokenizer_from_str=lambda _: SimpleNamespace(
            id_to_token={0: "pad", 1: "end"}.__getitem__
        ),
        fast_tokenizer=lambda **_: SimpleNamespace(eos_token_id=1, pad_token_id=2),
    )
    with pytest.raises(runner.TensorRTLLMRunnerError, match="IDs do not round-trip"):
        runner._tokenizer_from_contract(_CONTRACT, backend)


def test_missing_tokenizer_methods_preserve_the_original_cause() -> None:
    backend = runner._Backend(
        llm=object,
        sampling_params=object,
        raw_tokenizer_from_str=lambda _: object(),
        fast_tokenizer=object,
    )
    with pytest.raises(
        runner.TensorRTLLMRunnerError, match="cannot initialize"
    ) as init:
        runner._tokenizer_from_contract(_CONTRACT, backend)
    assert isinstance(init.value.__cause__, AttributeError)
    assert init.value.__cause__.name == "id_to_token"

    with pytest.raises(
        runner.TensorRTLLMRunnerError, match="tokenization failed"
    ) as prompt:
        runner._prompt_token_ids(object(), "prompt", add_special_tokens=False)
    assert isinstance(prompt.value.__cause__, AttributeError)
    assert prompt.value.__cause__.name == "encode"


@pytest.mark.parametrize(
    ("context_length", "error"),
    [(1, "authenticated context length"), (2, "engine sequence limit")],
)
def test_prompt_context_is_checked_before_combined_sequence_length(
    context_length: int, error: str
) -> None:
    settings = runner._ExecutionSettings(
        allow_network=False,
        batch_size=1,
        context_length=context_length,
        max_output_tokens=2,
        seed=1,
        timeout_seconds=5,
    )
    tokenizer = SimpleNamespace(encode=lambda *_args, **_kwargs: [1, 2])
    with pytest.raises(runner.TensorRTLLMRunnerError, match=error):
        runner._checked_prompt_tokens(
            ("prompt",),
            tokenizer,
            add_special_tokens=False,
            settings=settings,
            max_seq_len=3,
        )


def test_single_record_rejects_a_batch_before_inspecting_completions() -> None:
    with pytest.raises(runner.TensorRTLLMRunnerError, match="batched response"):
        runner._validated_outputs([object()], ("prompt",), [(1, 2)], batched=False)
