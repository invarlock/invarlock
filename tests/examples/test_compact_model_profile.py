from __future__ import annotations

from types import SimpleNamespace

import pytest

from examples.integrations import compact_model_profile


def test_compact_profile_pins_qwen35_08b() -> None:
    assert compact_model_profile.MODEL_ID == "Qwen/Qwen3.5-0.8B"
    assert compact_model_profile.MODEL_REVISION == (
        "2fc06364715b967f1860aea9cf38778875588b17"
    )
    assert compact_model_profile.PEFT_TARGET_MODULES == ("q_proj", "v_proj")


@pytest.mark.parametrize(
    "wrong_config",
    [
        SimpleNamespace(
            model_type="qwen3",
            architectures=["Qwen3ForCausalLM"],
        ),
        SimpleNamespace(
            model_type="qwen3_5",
            architectures=("Qwen3_5ForConditionalGeneration",),
        ),
        SimpleNamespace(
            model_type="qwen3_5",
            architectures=["Qwen3_5ForCausalLM"],
        ),
    ],
    ids=["wrong-model-type", "non-list-architectures", "wrong-architecture"],
)
def test_qwen35_compact_loader_rejects_wrong_architecture(
    wrong_config: SimpleNamespace,
) -> None:
    class AutoConfig:
        @staticmethod
        def from_pretrained(*_args: object, **_kwargs: object) -> SimpleNamespace:
            return wrong_config

    class NotCalled:
        @staticmethod
        def from_pretrained(*_args: object, **_kwargs: object) -> object:
            raise AssertionError("loader continued after architecture mismatch")

    transformers = type(
        "Transformers",
        (),
        {
            "AutoConfig": AutoConfig,
            "AutoModelForCausalLM": NotCalled,
            "AutoTokenizer": NotCalled,
        },
    )

    with pytest.raises(RuntimeError, match="Qwen3.5 text architecture"):
        compact_model_profile.load_model_and_tokenizer(
            torch=object(), transformers=transformers
        )


def test_qwen35_compact_loader_rejects_non_text_model_resolution() -> None:
    class Loader:
        @staticmethod
        def from_pretrained(*_args: object, **_kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                config=SimpleNamespace(model_type="qwen3_5", use_cache=True)
            )

    transformers = SimpleNamespace(
        AutoConfig=SimpleNamespace(
            from_pretrained=lambda *_args, **_kwargs: SimpleNamespace(
                model_type="qwen3_5",
                architectures=["Qwen3_5ForConditionalGeneration"],
            )
        ),
        AutoTokenizer=SimpleNamespace(
            from_pretrained=lambda *_args, **_kwargs: SimpleNamespace(
                pad_token_id=0,
                eos_token_id=2,
            )
        ),
        AutoModelForCausalLM=Loader,
    )

    with pytest.raises(RuntimeError, match="causal text model"):
        compact_model_profile.load_model_and_tokenizer(
            torch=object(), transformers=transformers
        )


def test_compact_loader_passes_the_pin_to_config_model_and_tokenizer() -> None:
    calls: list[tuple[str, str, dict[str, object]]] = []

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 2

    class Config:
        model_type = "qwen3_5_text"
        use_cache = True

    class Model:
        config = Config()

    class ModelConfig:
        model_type = "qwen3_5"
        architectures = ["Qwen3_5ForConditionalGeneration"]

    class AutoConfig:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> ModelConfig:
            calls.append(("config", model_id, kwargs))
            return ModelConfig()

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> Tokenizer:
            calls.append(("tokenizer", model_id, kwargs))
            return Tokenizer()

    class AutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> Model:
            calls.append(("model", model_id, kwargs))
            return Model()

    Transformers = type(
        "Transformers",
        (),
        {
            "AutoConfig": AutoConfig,
            "AutoTokenizer": AutoTokenizer,
            "AutoModelForCausalLM": AutoModel,
        },
    )

    model, _tokenizer = compact_model_profile.load_model_and_tokenizer(
        torch=object(), transformers=Transformers
    )
    assert model.config.use_cache is False
    assert [call[0] for call in calls] == ["config", "tokenizer", "model"]
    assert all(call[1] == compact_model_profile.MODEL_ID for call in calls)
    assert all(
        call[2]["revision"] == compact_model_profile.MODEL_REVISION for call in calls
    )
    assert all(call[2]["trust_remote_code"] is False for call in calls)
    assert calls[2][2]["use_safetensors"] is True
    assert calls[2][2]["dtype"] == "auto"


def test_compact_loader_uses_eos_for_padding_and_rejects_missing_tokens() -> None:
    class Config:
        model_type = "qwen3_5_text"
        use_cache = True

    class Model:
        config = Config()

    class AutoModel:
        @staticmethod
        def from_pretrained(*_args: object, **_kwargs: object) -> Model:
            return Model()

    class Tokenizer:
        pad_token_id = None
        eos_token_id: int | None = 2
        pad_token: object = None
        eos_token = "</s>"

    tokenizer = Tokenizer()
    model_config = type(
        "ModelConfig",
        (),
        {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
        },
    )()
    transformers = type(
        "Transformers",
        (),
        {
            "AutoConfig": type(
                "AutoConfig",
                (),
                {
                    "from_pretrained": staticmethod(
                        lambda *_args, **_kwargs: model_config
                    )
                },
            ),
            "AutoTokenizer": type(
                "AutoTokenizer",
                (),
                {"from_pretrained": staticmethod(lambda *_args, **_kwargs: tokenizer)},
            ),
            "AutoModelForCausalLM": AutoModel,
        },
    )
    _model, observed = compact_model_profile.load_model_and_tokenizer(
        torch=object(), transformers=transformers
    )
    assert observed.pad_token == "</s>"

    tokenizer.eos_token_id = None
    with pytest.raises(RuntimeError, match="no padding token"):
        compact_model_profile.load_model_and_tokenizer(
            torch=object(), transformers=transformers
        )
