from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import invarlock.runtime_providers.hf_vision_text as provider_module
from invarlock.core.runtime_provider import (
    EvaluationBatch,
    EvaluationInputPart,
    EvaluationRecord,
    RuntimeExecutionSettings,
    evaluation_input_parts_sha256,
)
from invarlock.core.runtime_provider.behavioral_observation import (
    verify_runtime_behavioral_observation,
)
from invarlock.runtime_provider_evidence import encode_scoring_observation
from invarlock.runtime_providers.hf_vision_text import (
    HFVisionTextScorer,
    _read_content_bytes,
)
from tests._support_prompt import text_parts


def _settings(*, seed: int) -> RuntimeExecutionSettings:
    return RuntimeExecutionSettings(
        seed=seed,
        context_length=128,
        batch_size=1,
        max_output_tokens=4,
        timeout_seconds=10,
    )


@pytest.mark.parametrize("input_token_count", [3, 129])
def test_scorer_executes_authenticated_vision_text_exact_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, input_token_count: int
) -> None:
    torch = pytest.importorskip("torch")
    image_bytes = b"test image bytes"
    tmp_path.joinpath("image_001").write_bytes(image_bytes)
    prompt = "What animal is shown?"
    parts = (
        EvaluationInputPart(
            kind="content",
            role="image",
            content_id="image_001",
            media_type="image/png",
            byte_length=len(image_bytes),
            sha256=hashlib.sha256(image_bytes).hexdigest(),
        ),
        EvaluationInputPart(
            kind="text",
            role="prompt",
            text=prompt,
            sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        ),
    )
    record = EvaluationRecord(
        record_id="record_001",
        input_text=prompt,
        input_sha256=evaluation_input_parts_sha256(parts),
        expected_output="cat",
        input_parts=parts,
    )

    class _Image:
        closed = False

        def close(self) -> None:
            self.closed = True

    image = _Image()
    monkeypatch.setattr(
        provider_module, "_decode_image", lambda *_args, **_kwargs: image
    )

    class _Processor:
        def apply_chat_template(self, messages, **kwargs):  # noqa: ANN001
            assert messages[0]["content"][1]["text"] == prompt
            assert kwargs == {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": False,
            }
            return "<image>What animal is shown?"

        def __call__(self, **kwargs):  # noqa: ANN003
            assert kwargs["images"] is image
            assert kwargs["truncation"] is False
            return {
                "input_ids": torch.tensor(
                    [
                        [1, 2, 3]
                        if input_token_count == 3
                        else list(range(input_token_count))
                    ]
                ),
                "attention_mask": torch.ones((1, input_token_count)),
                "pixel_values": torch.ones((1, 3, 2, 2)),
            }

        def batch_decode(self, sequences, **kwargs):  # noqa: ANN001
            assert sequences.tolist() == [[9]]
            assert kwargs["clean_up_tokenization_spaces"] is False
            return ["cat"]

    class _Module:
        training = False

    class _Model:
        def parameters(self):
            return iter((torch.ones(1),))

        def buffers(self):
            return iter(())

        def modules(self):
            return iter((_Module(),))

        def generate(self, **kwargs):  # noqa: ANN003
            assert kwargs["do_sample"] is False
            assert kwargs["max_new_tokens"] == 4
            return torch.tensor([[1, 2, 3, 9]])

    scorer = HFVisionTextScorer(
        model=_Model(),
        processor=_Processor(),
        content_store=tmp_path,
        artifact_identity_sha256="e" * 64,
    )
    batch = EvaluationBatch(
        schedule_sha256="f" * 64,
        records=(record,),
        metric="exact_match",
        task="vision_text_generation",
    )
    settings = _settings(seed=1)

    if input_token_count > settings.context_length:
        with pytest.raises(ValueError, match="exceeds the authenticated context"):
            scorer(batch, settings)
        assert image.closed is True
        return
    observation = scorer(batch, settings)

    assert image.closed is True
    assert observation.records[0].output_text == "cat"
    result = verify_runtime_behavioral_observation(
        json.loads(encode_scoring_observation(observation)),
        expected_provider_name="hf_vision_text",
        expected_artifact_identity_sha256="e" * 64,
        expected_batch=batch,
        metric="exact_match",
    )
    assert result.metric == "exact_match"
    assert result.value == 1.0
    tmp_path.joinpath("image_001").write_bytes(image_bytes[:-1] + b"X")
    with pytest.raises(ValueError, match="content object digest does not match"):
        scorer(batch, settings)
    with pytest.raises(ValueError, match="safe basename"):
        _read_content_bytes(
            tmp_path,
            content_id="../outside-image",
            expected_sha256=hashlib.sha256(b"outside").hexdigest(),
            expected_byte_length=len(b"outside"),
        )


class _Context:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: object) -> None:
        return None


class _PromptProcessor:
    def __call__(self, **_kwargs: object) -> dict[str, object]:
        return {}

    def apply_chat_template(self, *_args: object, **_kwargs: object) -> str:
        return "prompt"

    def batch_decode(self, *_args: object, **_kwargs: object) -> list[str]:
        return ["answer"]


def _prompt_batch() -> EvaluationBatch:
    record_text = "prompt"
    return EvaluationBatch(
        schedule_sha256="f" * 64,
        records=(
            EvaluationRecord(
                record_id="record",
                input_text=record_text,
                input_parts=text_parts(record_text),
                input_sha256=evaluation_input_parts_sha256(text_parts(record_text)),
            ),
        ),
        metric="exact_match",
        task="vision_text_generation",
    )


@pytest.mark.parametrize(
    "missing_api",
    ["stopping_criteria", "processor", "model"],
)
def test_scorer_requires_the_pinned_framework_api_surface(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_api: str,
) -> None:
    fake_torch = SimpleNamespace(
        are_deterministic_algorithms_enabled=lambda: False,
        inference_mode=_Context,
        is_deterministic_algorithms_warn_only_enabled=lambda: False,
        random=SimpleNamespace(fork_rng=_Context),
        use_deterministic_algorithms=lambda *_args, **_kwargs: None,
    )
    stopping = SimpleNamespace(
        StoppingCriteria=None
        if missing_api == "stopping_criteria"
        else type("Stop", (), {}),
        StoppingCriteriaList=lambda values: values,
    )

    processor: object = object() if missing_api == "processor" else _PromptProcessor()
    model: object = (
        object()
        if missing_api == "model"
        else SimpleNamespace(generate=lambda **_kwargs: None)
    )
    monkeypatch.setattr(
        provider_module.importlib,
        "import_module",
        lambda name: fake_torch if name == "torch" else stopping,
    )
    scorer = HFVisionTextScorer(
        model=model,
        processor=processor,
        content_store=tmp_path,
        artifact_identity_sha256="e" * 64,
    )
    batch = _prompt_batch()
    settings = _settings(seed=1)

    message = {
        "stopping_criteria": "stopping criteria",
        "processor": "processor APIs",
        "model": "model generation API",
    }[missing_api]
    with pytest.raises(RuntimeError, match=message):
        scorer(batch, settings)


def test_cuda_scoring_restores_deterministic_state_when_record_validation_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[object, ...]] = []

    fake_torch = SimpleNamespace(
        are_deterministic_algorithms_enabled=lambda: False,
        cuda=SimpleNamespace(
            manual_seed_all=lambda seed: calls.append(("cuda_seed", seed))
        ),
        inference_mode=_Context,
        is_deterministic_algorithms_warn_only_enabled=lambda: True,
        manual_seed=lambda seed: calls.append(("seed", seed)),
        random=SimpleNamespace(fork_rng=_Context),
        use_deterministic_algorithms=lambda enabled, *, warn_only: calls.append(
            ("deterministic", enabled, warn_only)
        ),
    )
    stopping = SimpleNamespace(
        StoppingCriteria=type("Stop", (), {}),
        StoppingCriteriaList=lambda values: values,
    )
    monkeypatch.setattr(
        provider_module.importlib,
        "import_module",
        lambda name: fake_torch if name == "torch" else stopping,
    )
    monkeypatch.setattr(
        provider_module,
        "_record_material",
        lambda _record: (_ for _ in ()).throw(ValueError("invalid record")),
    )

    model = SimpleNamespace(
        buffers=lambda: iter(()),
        generate=lambda **_kwargs: None,
        modules=lambda: iter((SimpleNamespace(training=False),)),
        parameters=lambda: iter(
            (SimpleNamespace(device=SimpleNamespace(type="cuda")),)
        ),
    )
    scorer = HFVisionTextScorer(
        model=model,
        processor=_PromptProcessor(),
        content_store=tmp_path,
        artifact_identity_sha256="e" * 64,
    )
    settings = _settings(seed=7)

    batch = _prompt_batch()

    with pytest.raises(ValueError, match="invalid record"):
        scorer(batch, settings)

    assert calls == [
        ("deterministic", True, False),
        ("seed", 7),
        ("cuda_seed", 7),
        ("deterministic", False, True),
    ]
