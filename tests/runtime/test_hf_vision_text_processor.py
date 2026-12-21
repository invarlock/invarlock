"""Check ambiguous processor results before they enter vision-text scoring."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invarlock.core.runtime_provider import RuntimeExecutionSettings
from invarlock.runtime_providers._hf_vision_text_processor import VisionTextProcessor

_SETTINGS = RuntimeExecutionSettings(
    seed=1, context_length=16, batch_size=1, max_output_tokens=4, timeout_seconds=5
)


def test_empty_template_rejects_prompt_before_encoding() -> None:
    encode = Mock()
    processor = VisionTextProcessor(encode, Mock(return_value=""), Mock())
    with pytest.raises(RuntimeError, match="chat template returned no text"):
        processor.encode("question", object(), device="cpu", settings=_SETTINGS)
    encode.assert_not_called()


@pytest.mark.parametrize(
    ("encoded", "reason"),
    [
        ({}, "processor returned invalid inputs"),
        ({"input_ids": object()}, "input_ids are invalid"),
        (
            {"input_ids": SimpleNamespace(to=lambda _device: SimpleNamespace(ndim=1))},
            "input_ids are invalid",
        ),
    ],
)
def test_invalid_processor_results_close_the_image(
    encoded: dict[str, object], reason: str
) -> None:
    image = Mock()
    processor = VisionTextProcessor(
        Mock(return_value=encoded), Mock(return_value="prompt"), Mock()
    )
    with pytest.raises(RuntimeError, match=reason):
        processor.encode("question", image, device="cpu", settings=_SETTINGS)
    image.close.assert_called_once_with()


def test_decoder_rejects_unpaired_sequences_and_multiple_answers() -> None:
    torch = pytest.importorskip("torch")
    decoder = Mock(return_value=["cat", "dog"])
    processor = VisionTextProcessor(Mock(), Mock(), decoder)
    prompt = torch.tensor([[1, 2, 3]])
    with pytest.raises(RuntimeError, match="generation returned invalid IDs"):
        processor.decode(torch.tensor([[4], [5]]), input_ids=prompt, torch=torch)
    decoder.assert_not_called()

    completion = torch.tensor([[4]])
    with pytest.raises(RuntimeError, match="decoder returned invalid output"):
        processor.decode(completion, input_ids=prompt, torch=torch)
    assert decoder.call_args.args[0] is completion
