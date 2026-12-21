"""Check schedule identity, tokenization and text rendering limits."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from invarlock.core.runtime_provider.behavioral_schedule import (
    canonical_runtime_behavioral_schedule_json,
)
from scripts import qualification_render_preflight as preflight
from tests.scripts._support_qualification_render import (
    _assert_self_authenticated,
    _BoundaryTokenizer,
    _BrokenContinuationTokenizer,
    _CharacterTokenizer,
    _ClosableImage,
    _engine_config,
    _install_fake_tokenizer_modules,
    _multimodal_schedule,
    _Processor,
    _schedule_cli_args,
    _tensorrt_tokenizer_contract,
    _text_schedule,
)


def test_load_bound_schedule_authenticates_file_and_semantic_digests(
    tmp_path: Path,
) -> None:
    schedule = _text_schedule()
    payload = canonical_runtime_behavioral_schedule_json(schedule) + b"\n"
    path = tmp_path / "schedule.json"
    path.write_bytes(payload)

    loaded, file_digest = preflight.load_bound_schedule(
        path,
        expected_file_sha256="sha256:" + hashlib.sha256(payload).hexdigest(),
        expected_schedule_sha256=schedule.schedule_sha256,
    )

    assert loaded == schedule
    assert file_digest == "sha256:" + hashlib.sha256(payload).hexdigest()
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="file digest"
    ):
        preflight.load_bound_schedule(
            path,
            expected_file_sha256="sha256:" + "0" * 64,
            expected_schedule_sha256=schedule.schedule_sha256,
        )


@pytest.mark.parametrize("metric", ["exact_match", "normalized_nll_per_utf8_byte"])
def test_hf_text_preflight_authenticates_full_untruncated_rendering(
    metric: str,
) -> None:
    schedule = _text_schedule()
    result = preflight.preflight_hf_text(
        schedule,
        schedule_file_sha256="sha256:" + "d" * 64,
        tokenizer=_CharacterTokenizer(),
        expected_tokenizer_sha256="e" * 64,
        context_length=64,
        max_output_tokens=8,
        metric=metric,
        tokenizer_digest=lambda _tokenizer: "e" * 64,
    )

    assert result["ok"] is True
    assert result["profile"] == "hf_text"
    assert result["maximum_prompt_tokens"] == len("Question?") + 1
    _assert_self_authenticated(result)


def test_hf_text_preflight_rejects_truncation_and_continuation_drift() -> None:
    schedule = _text_schedule()
    common = {
        "schedule_file_sha256": "sha256:" + "d" * 64,
        "expected_tokenizer_sha256": "e" * 64,
        "max_output_tokens": 8,
        "tokenizer_digest": lambda _tokenizer: "e" * 64,
    }

    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="would be truncated"
    ):
        preflight.preflight_hf_text(
            schedule,
            tokenizer=_CharacterTokenizer(),
            context_length=3,
            metric="exact_match",
            **common,
        )
    with pytest.raises(
        preflight.QualificationRenderPreflightError,
        match="not an exact tokenizer continuation",
    ):
        preflight.preflight_hf_text(
            schedule,
            tokenizer=_BrokenContinuationTokenizer(),
            context_length=64,
            metric="normalized_nll_per_utf8_byte",
            **common,
        )


def test_tensorrt_preflight_authenticates_tokenizer_and_engine_limits() -> None:
    result = preflight.preflight_tensorrt(
        _text_schedule(expected="A"),
        schedule_file_sha256="sha256:" + "d" * 64,
        tokenizer=_CharacterTokenizer(),
        tokenizer_contract_sha256="e" * 64,
        engine_config=_engine_config(),
        engine_config_sha256="f" * 64,
        context_length=64,
        max_output_tokens=8,
    )

    assert result["profile"] == "tensorrt_llm"
    assert result["bindings"] == {
        "tokenizer_contract_sha256": "e" * 64,
        "engine_config_sha256": "f" * 64,
        "context_length": 64,
        "max_output_tokens": 8,
        "engine_max_input_len": 64,
        "engine_max_seq_len": 80,
    }
    _assert_self_authenticated(result)


@pytest.mark.parametrize(
    ("engine", "context", "output", "message"),
    [
        (_engine_config(max_input_len=8), 9, 1, "input limit"),
        (_engine_config(max_seq_len=10), 9, 2, "sequence limit"),
    ],
)
def test_tensorrt_preflight_rejects_incompatible_declared_limits(
    engine: Mapping[str, object], context: int, output: int, message: str
) -> None:
    with pytest.raises(preflight.QualificationRenderPreflightError, match=message):
        preflight.preflight_tensorrt(
            _text_schedule(expected="A"),
            schedule_file_sha256="sha256:" + "d" * 64,
            tokenizer=_CharacterTokenizer(),
            tokenizer_contract_sha256="e" * 64,
            engine_config=engine,
            engine_config_sha256="f" * 64,
            context_length=context,
            max_output_tokens=output,
        )


def test_hf_cli_emits_authenticated_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    schedule = _text_schedule()
    tokenizer = _CharacterTokenizer()
    monkeypatch.setattr(preflight, "_load_hf_tokenizer", lambda _path: tokenizer)
    monkeypatch.setattr(
        preflight.importlib,
        "import_module",
        lambda _name: SimpleNamespace(
            hf_tokenizer_contract_sha256=lambda _tokenizer: "e" * 64
        ),
    )

    assert (
        preflight.main(
            [
                "hf-text",
                *_schedule_cli_args(tmp_path, schedule),
                "--checkpoint",
                str(tmp_path / "checkpoint"),
                "--tokenizer-sha256",
                "e" * 64,
                "--context-length",
                "64",
                "--max-output-tokens",
                "8",
                "--metric",
                "exact_match",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["profile"] == "hf_text"
    _assert_self_authenticated(result)


def test_tensorrt_cli_emits_authenticated_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    schedule = _text_schedule(expected="A")
    contract = tmp_path / "tokenizer.json"
    contract.write_text("{}")
    engine = tmp_path / "config.json"
    engine_payload = json.dumps(
        _engine_config(), sort_keys=True, separators=(",", ":")
    ).encode()
    engine.write_bytes(engine_payload)
    monkeypatch.setattr(
        preflight,
        "_load_tensorrt_contract",
        lambda _path: (_CharacterTokenizer(), hashlib.sha256(b"{}").hexdigest()),
    )

    assert (
        preflight.main(
            [
                "tensorrt-llm",
                *_schedule_cli_args(tmp_path, schedule),
                "--tokenizer-contract",
                str(contract),
                "--tokenizer-sha256",
                hashlib.sha256(b"{}").hexdigest(),
                "--engine-config",
                str(engine),
                "--engine-config-sha256",
                hashlib.sha256(engine_payload).hexdigest(),
                "--context-length",
                "64",
                "--max-output-tokens",
                "8",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["profile"] == "tensorrt_llm"
    _assert_self_authenticated(result)


def test_tensorrt_tokenizer_contract_loader_replays_runner_constructor(
    tmp_path: Path,
) -> None:
    tokenizers = pytest.importorskip("tokenizers")
    raw = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {"<pad>": 0, "<eos>": 1, "Question": 2, "?": 3, "A": 4},
            unk_token="<pad>",
        )
    )
    raw.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    contract = _tensorrt_tokenizer_contract(tokenizer_json=json.loads(raw.to_str()))
    payload = preflight._canonical_json(contract) + b"\n"
    path = tmp_path / "tokenizer.json"
    path.write_bytes(payload)

    tokenizer, digest = preflight._load_tensorrt_contract(path)

    assert digest == hashlib.sha256(payload).hexdigest()
    assert tokenizer.eos_token_id == 1
    assert tokenizer.pad_token_id == 0


def test_token_helpers_fail_closed_on_malformed_or_unavailable_apis() -> None:
    with pytest.raises(preflight.QualificationRenderPreflightError, match="SHA-256"):
        preflight._digest("BAD", label="fixture")
    for value in (True, 0, "1"):
        with pytest.raises(
            preflight.QualificationRenderPreflightError, match="positive integer"
        ):
            preflight._positive(value, label="fixture")
    assert preflight._single_token_ids([[1, 2]], label="fixture") == [1, 2]
    for value in ("1", [True]):
        with pytest.raises(
            preflight.QualificationRenderPreflightError, match="invalid token IDs"
        ):
            preflight._single_token_ids(value, label="fixture")
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="not callable"
    ):
        preflight._tokenize(object(), "A", add_special_tokens=False, label="fixture")
    with pytest.raises(preflight.QualificationRenderPreflightError, match="failed"):
        preflight._tokenize(
            lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
            "A",
            add_special_tokens=False,
            label="fixture",
        )
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="no input_ids"
    ):
        preflight._tokenize(
            lambda *args, **kwargs: {},
            "A",
            add_special_tokens=False,
            label="fixture",
        )
    with pytest.raises(preflight.QualificationRenderPreflightError, match="no decode"):
        preflight._decode(object(), [1], skip_special_tokens=True, label="fixture")


def test_hf_preflight_rejects_unsupported_or_unauthenticated_inputs() -> None:
    schedule = _text_schedule()
    common = {
        "schedule_file_sha256": "sha256:" + "d" * 64,
        "tokenizer": _CharacterTokenizer(),
        "expected_tokenizer_sha256": "e" * 64,
        "context_length": 64,
        "max_output_tokens": 8,
        "metric": "exact_match",
    }
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="digest mismatch"
    ):
        preflight.preflight_hf_text(
            schedule, tokenizer_digest=lambda _tokenizer: "f" * 64, **common
        )
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="authenticated"
    ):
        preflight.preflight_hf_text(
            schedule,
            tokenizer_digest=lambda _tokenizer: (_ for _ in ()).throw(
                RuntimeError("boom")
            ),
            **common,
        )
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="unsupported"
    ):
        preflight.preflight_hf_text(
            schedule,
            tokenizer_digest=lambda _tokenizer: "e" * 64,
            **{**common, "metric": "other"},
        )


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"build_config": {}, "pretrained_config": {}}, "not closed"),
        (
            {"build_config": [], "pretrained_config": {}, "version": "1"},
            "invalid",
        ),
        (
            {
                "build_config": {"max_input_len": 1, "max_seq_len": 2},
                "pretrained_config": {"mapping": {"tp_size": 2}},
                "version": "1",
            },
            "single-rank",
        ),
        (
            {
                "build_config": {"max_input_len": 0, "max_seq_len": 2},
                "pretrained_config": {"mapping": {}},
                "version": "1",
            },
            "positive integer",
        ),
    ],
)
def test_tensorrt_engine_contract_fails_closed(
    config: Mapping[str, object], message: str
) -> None:
    with pytest.raises(preflight.QualificationRenderPreflightError, match=message):
        preflight._engine_limits(config)


def test_tensorrt_preflight_rejects_live_tokenization_mismatch() -> None:
    common = {
        "schedule_file_sha256": "sha256:" + "d" * 64,
        "tokenizer_contract_sha256": "e" * 64,
        "engine_config": _engine_config(),
        "engine_config_sha256": "f" * 64,
        "context_length": 64,
        "max_output_tokens": 8,
    }
    with pytest.raises(preflight.QualificationRenderPreflightError, match="no encode"):
        preflight.preflight_tensorrt(_text_schedule(), tokenizer=object(), **common)
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="tokenization failed"
    ):
        preflight.preflight_tensorrt(
            _text_schedule(),
            tokenizer=SimpleNamespace(
                encode=lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError())
            ),
            **common,
        )
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="token bound"
    ):
        preflight.preflight_tensorrt(
            _text_schedule(expected="A" * 9),
            tokenizer=_CharacterTokenizer(),
            **common,
        )


def test_schedule_and_record_helpers_reject_semantic_substitution(
    tmp_path: Path,
) -> None:
    path = tmp_path / "schedule.json"
    path.write_text("[]")
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="JSON object"
    ):
        preflight.load_bound_schedule(
            path,
            expected_file_sha256="sha256:" + hashlib.sha256(b"[]").hexdigest(),
            expected_schedule_sha256="a" * 64,
        )
    schedule = _text_schedule()
    payload = canonical_runtime_behavioral_schedule_json(schedule)
    path.write_bytes(payload)
    with pytest.raises(preflight.QualificationRenderPreflightError, match="semantic"):
        preflight.load_bound_schedule(
            path,
            expected_file_sha256="sha256:" + hashlib.sha256(payload).hexdigest(),
            expected_schedule_sha256="0" * 64,
        )
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="prompt text"
    ):
        preflight._text_record(_multimodal_schedule().records[0], profile="fixture")
    with pytest.raises(preflight.QualificationRenderPreflightError, match="expected"):
        preflight._text_record(
            replace(_text_schedule().records[0], expected_output=None),
            profile="fixture",
        )
    with pytest.raises(preflight.QualificationRenderPreflightError, match="invalid"):
        preflight._result_integer({"count": True}, "count")


def test_decode_and_array_adapters_reject_runtime_shape_drift() -> None:
    class _Array:
        def tolist(self) -> list[int]:
            return [1, 2]

    class _RaisingDecoder:
        def decode(self, *args: object, **kwargs: object) -> str:
            raise RuntimeError("boom")

    class _NonTextDecoder:
        def decode(self, *args: object, **kwargs: object) -> int:
            return 1

    assert preflight._single_token_ids(_Array(), label="fixture") == [1, 2]
    with pytest.raises(preflight.QualificationRenderPreflightError, match="failed"):
        preflight._decode(
            _RaisingDecoder(), [1], skip_special_tokens=True, label="fixture"
        )
    with pytest.raises(preflight.QualificationRenderPreflightError, match="non-text"):
        preflight._decode(
            _NonTextDecoder(), [1], skip_special_tokens=True, label="fixture"
        )


def test_provider_profiles_reject_wrong_tasks_and_output_roundtrip() -> None:
    multimodal = _multimodal_schedule()
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="text_causal"
    ):
        preflight.preflight_hf_text(
            multimodal,
            schedule_file_sha256="sha256:" + "d" * 64,
            tokenizer=_CharacterTokenizer(),
            expected_tokenizer_sha256="e" * 64,
            context_length=64,
            max_output_tokens=8,
            metric="exact_match",
            tokenizer_digest=lambda _tokenizer: "e" * 64,
        )
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="text_causal"
    ):
        preflight.preflight_tensorrt(
            multimodal,
            schedule_file_sha256="sha256:" + "d" * 64,
            tokenizer=_CharacterTokenizer(),
            tokenizer_contract_sha256="e" * 64,
            engine_config=_engine_config(),
            engine_config_sha256="f" * 64,
            context_length=64,
            max_output_tokens=8,
        )
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="vision_text_generation"
    ):
        preflight.preflight_multimodal(
            _text_schedule(),
            schedule_file_sha256="sha256:" + "d" * 64,
            processor=_Processor(token_count=32),
            expected_processor_sha256="e" * 64,
            context_length=64,
            max_output_tokens=8,
            processor_digest=lambda _processor: "e" * 64,
            image_resolver=lambda _record: _ClosableImage(),
        )
    with pytest.raises(preflight.QualificationRenderPreflightError, match="round-trip"):
        preflight.preflight_hf_text(
            _text_schedule(),
            schedule_file_sha256="sha256:" + "d" * 64,
            tokenizer=_BrokenContinuationTokenizer(),
            expected_tokenizer_sha256="e" * 64,
            context_length=64,
            max_output_tokens=8,
            metric="exact_match",
            tokenizer_digest=lambda _tokenizer: "e" * 64,
        )


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("empty_prompt", "prompt tokenization is empty"),
        ("empty_expected", "expected output exceeds the token bound"),
    ],
)
def test_hf_preflight_rejects_empty_provider_tokenization(
    mode: str, message: str
) -> None:
    with pytest.raises(preflight.QualificationRenderPreflightError, match=message):
        preflight.preflight_hf_text(
            _text_schedule(),
            schedule_file_sha256="sha256:" + "d" * 64,
            tokenizer=_BoundaryTokenizer(mode),
            expected_tokenizer_sha256="e" * 64,
            context_length=64,
            max_output_tokens=8,
            metric="exact_match",
            tokenizer_digest=lambda _tokenizer: "e" * 64,
        )


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("empty_prompt", "prompt exceeds the TensorRT context"),
        ("wrong_roundtrip", "does not round-trip"),
    ],
)
def test_tensorrt_preflight_rejects_empty_or_non_replayable_tokenization(
    mode: str, message: str
) -> None:
    with pytest.raises(preflight.QualificationRenderPreflightError, match=message):
        preflight.preflight_tensorrt(
            _text_schedule(expected="A"),
            schedule_file_sha256="sha256:" + "d" * 64,
            tokenizer=_BoundaryTokenizer(mode),
            tokenizer_contract_sha256="e" * 64,
            engine_config=_engine_config(),
            engine_config_sha256="f" * 64,
            context_length=64,
            max_output_tokens=8,
        )


def test_tensorrt_contract_loader_rejects_open_or_unsupported_contracts(
    tmp_path: Path,
) -> None:
    path = tmp_path / "contract.json"
    for contract, message in (
        ({"format_version": "unexpected"}, "not closed"),
        (
            _tensorrt_tokenizer_contract(add_special_tokens=True),
            "flags are unsupported",
        ),
    ):
        path.write_bytes(preflight._canonical_json(contract) + b"\n")
        with pytest.raises(preflight.QualificationRenderPreflightError, match=message):
            preflight._load_tensorrt_contract(path)


@pytest.mark.parametrize(
    ("contract_changes", "raw_tokens", "built_ids", "message"),
    [
        ({"eos_token_id": True}, {0: "<pad>", 1: "<eos>"}, (1, 0), "IDs are invalid"),
        ({}, {0: None, 1: "<eos>"}, (1, 0), "tokens are unavailable"),
        ({}, {0: "<pad>", 1: "<eos>"}, (9, 0), "do not round-trip"),
    ],
)
def test_tensorrt_contract_loader_rejects_special_token_identity_drift(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    contract_changes: dict[str, object],
    raw_tokens: dict[int, object],
    built_ids: tuple[int, int],
    message: str,
) -> None:
    path = tmp_path / "contract.json"
    path.write_bytes(
        preflight._canonical_json(_tensorrt_tokenizer_contract(**contract_changes))
        + b"\n"
    )
    raw = SimpleNamespace(id_to_token=lambda token_id: raw_tokens[token_id])
    built = SimpleNamespace(eos_token_id=built_ids[0], pad_token_id=built_ids[1])
    _install_fake_tokenizer_modules(monkeypatch, raw=raw, built=built)

    with pytest.raises(preflight.QualificationRenderPreflightError, match=message):
        preflight._load_tensorrt_contract(path)


def test_tensorrt_cli_rejects_contract_and_engine_digest_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    schedule = _text_schedule(expected="A")
    contract = tmp_path / "tokenizer.json"
    contract.write_text("{}", encoding="utf-8")
    engine = tmp_path / "config.json"
    engine_payload = preflight._canonical_json(_engine_config())
    engine.write_bytes(engine_payload)
    arguments = [
        "tensorrt-llm",
        *_schedule_cli_args(tmp_path, schedule),
        "--tokenizer-contract",
        str(contract),
        "--tokenizer-sha256",
        "e" * 64,
        "--engine-config",
        str(engine),
        "--engine-config-sha256",
        hashlib.sha256(engine_payload).hexdigest(),
        "--context-length",
        "64",
        "--max-output-tokens",
        "8",
    ]
    monkeypatch.setattr(
        preflight,
        "_load_tensorrt_contract",
        lambda _path: (_CharacterTokenizer(), "f" * 64),
    )
    with pytest.raises(
        preflight.QualificationRenderPreflightError,
        match="tokenizer contract digest mismatch",
    ):
        preflight.main(arguments)

    monkeypatch.setattr(
        preflight,
        "_load_tensorrt_contract",
        lambda _path: (_CharacterTokenizer(), "e" * 64),
    )
    arguments[arguments.index("--engine-config-sha256") + 1] = "0" * 64
    with pytest.raises(
        preflight.QualificationRenderPreflightError,
        match="engine config digest mismatch",
    ):
        preflight.main(arguments)
