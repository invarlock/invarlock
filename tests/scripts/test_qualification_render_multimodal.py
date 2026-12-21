"""Check multimodal rendering, content identity and image cleanup."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from invarlock.core.runtime_provider.behavioral_schedule import (
    build_runtime_behavioral_schedule_from_material,
)
from scripts import qualification_render_preflight as preflight
from tests.scripts._support_qualification_render import (
    _assert_self_authenticated,
    _BoundaryTokenizer,
    _ClosableImage,
    _multimodal_schedule,
    _Processor,
    _replace_multimodal_record,
    _schedule_cli_args,
)


def test_multimodal_preflight_renders_real_media_without_truncation() -> None:
    image = _ClosableImage()
    result = preflight.preflight_multimodal(
        _multimodal_schedule(),
        schedule_file_sha256="sha256:" + "d" * 64,
        processor=_Processor(token_count=32),
        expected_processor_sha256="e" * 64,
        context_length=64,
        max_output_tokens=8,
        processor_digest=lambda _processor: "e" * 64,
        image_resolver=lambda _record: image,
    )

    assert result["profile"] == "multimodal"
    assert result["maximum_prompt_tokens"] == 32
    assert image.closed is True
    _assert_self_authenticated(result)


def test_multimodal_preflight_rejects_rendered_token_truncation() -> None:
    image = _ClosableImage()
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="would be truncated"
    ):
        preflight.preflight_multimodal(
            _multimodal_schedule(),
            schedule_file_sha256="sha256:" + "d" * 64,
            processor=_Processor(token_count=65),
            expected_processor_sha256="e" * 64,
            context_length=64,
            max_output_tokens=8,
            processor_digest=lambda _processor: "e" * 64,
            image_resolver=lambda _record: image,
        )
    assert image.closed is True


def test_multimodal_cli_emits_authenticated_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    schedule = _multimodal_schedule()
    processor = _Processor(token_count=32)
    image = _ClosableImage()
    monkeypatch.setattr(preflight, "_load_processor", lambda _path: processor)
    monkeypatch.setattr(
        preflight, "_image_resolver", lambda _path: lambda _record: image
    )
    monkeypatch.setattr(
        preflight.importlib,
        "import_module",
        lambda _name: SimpleNamespace(
            processor_contract_sha256=lambda _processor: "e" * 64
        ),
    )

    assert (
        preflight.main(
            [
                "multimodal",
                *_schedule_cli_args(tmp_path, schedule),
                "--checkpoint",
                str(tmp_path / "checkpoint"),
                "--processor-sha256",
                "e" * 64,
                "--content-store",
                str(tmp_path / "content"),
                "--context-length",
                "64",
                "--max-output-tokens",
                "8",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["profile"] == "multimodal"
    assert image.closed is True
    _assert_self_authenticated(result)


def test_image_resolver_authenticates_bytes_and_closes_source(tmp_path: Path) -> None:
    output = io.BytesIO()
    source = Image.new("RGB", (2, 2), color=(1, 2, 3))
    source.save(output, format="PNG")
    source.close()
    payload = output.getvalue()
    content_store = tmp_path / "content"
    content_store.mkdir()
    (content_store / "image_001").write_bytes(payload)
    prompt = "What is shown?"
    schedule = build_runtime_behavioral_schedule_from_material(
        task="vision_text_generation",
        dataset_identity={
            "provider": "local",
            "dataset_name": "qualification-image-fixture",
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
                        "byte_length": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    },
                ],
                "expected_output": "A",
            }
        ],
    )

    image = preflight._image_resolver(content_store)(schedule.records[0])
    try:
        assert image.mode == "RGB"
        assert image.size == (2, 2)
    finally:
        image.close()


def test_multimodal_preflight_rejects_unbound_or_invalid_processor_contract() -> None:
    schedule = _multimodal_schedule()
    common = {
        "schedule_file_sha256": "sha256:" + "d" * 64,
        "processor": _Processor(token_count=32),
        "expected_processor_sha256": "e" * 64,
        "context_length": 64,
        "max_output_tokens": 8,
        "image_resolver": lambda _record: _ClosableImage(),
    }
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="digest mismatch"
    ):
        preflight.preflight_multimodal(
            schedule, processor_digest=lambda _processor: "f" * 64, **common
        )
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="authenticated"
    ):
        preflight.preflight_multimodal(
            schedule,
            processor_digest=lambda _processor: (_ for _ in ()).throw(RuntimeError()),
            **common,
        )
    with pytest.raises(preflight.QualificationRenderPreflightError, match="APIs"):
        preflight.preflight_multimodal(
            schedule,
            processor=object(),
            processor_digest=lambda _processor: "e" * 64,
            **{key: value for key, value in common.items() if key != "processor"},
        )


def test_multimodal_rendering_failures_close_images_and_fail_closed() -> None:
    schedule = _multimodal_schedule()

    class _BadProcessor(_Processor):
        def __init__(self, *, mode: str) -> None:
            super().__init__(token_count=32)
            self.mode = mode

        def apply_chat_template(self, messages: object, **kwargs: object) -> object:
            if self.mode == "render_error":
                raise RuntimeError("boom")
            if self.mode == "empty_render":
                return ""
            return super().apply_chat_template(messages, **kwargs)

        def __call__(self, **kwargs: object) -> object:
            if self.mode == "encode_error":
                raise RuntimeError("boom")
            if self.mode == "no_ids":
                return {}
            return super().__call__(**kwargs)

    common = {
        "schedule_file_sha256": "sha256:" + "d" * 64,
        "expected_processor_sha256": "e" * 64,
        "context_length": 64,
        "max_output_tokens": 8,
        "processor_digest": lambda _processor: "e" * 64,
    }
    for mode, message in (
        ("render_error", "rendering failed"),
        ("empty_render", "no text"),
        ("encode_error", "encoding failed"),
        ("no_ids", "no input_ids"),
    ):
        image = _ClosableImage()
        with pytest.raises(preflight.QualificationRenderPreflightError, match=message):
            preflight.preflight_multimodal(
                schedule,
                processor=_BadProcessor(mode=mode),
                image_resolver=lambda _record, image=image: image,
                **common,
            )
        if mode in {"encode_error", "no_ids"}:
            assert image.closed is True


def test_multimodal_preflight_rejects_malformed_record_contracts() -> None:
    schedule = _multimodal_schedule()
    image = schedule.records[0].input_parts[1]
    malformed_parts = _replace_multimodal_record(
        input_parts=(
            *schedule.records[0].input_parts,
            replace(image, role="secondary_image"),
        )
    )
    empty_output = _replace_multimodal_record(expected_output="")
    oversized_output = _replace_multimodal_record(expected_output="A" * 9)
    common = {
        "schedule_file_sha256": "sha256:" + "d" * 64,
        "processor": _Processor(token_count=32),
        "expected_processor_sha256": "e" * 64,
        "context_length": 64,
        "max_output_tokens": 8,
        "processor_digest": lambda _processor: "e" * 64,
        "image_resolver": lambda _record: _ClosableImage(),
    }
    for candidate, message in (
        (malformed_parts, "exactly one prompt and one image"),
        (empty_output, "requires prompt text and expected output"),
        (oversized_output, "expected output exceeds the token bound"),
    ):
        with pytest.raises(preflight.QualificationRenderPreflightError, match=message):
            preflight.preflight_multimodal(candidate, **common)


def test_multimodal_preflight_accepts_non_closable_media_and_rejects_decode_drift() -> (
    None
):
    result = preflight.preflight_multimodal(
        _multimodal_schedule(),
        schedule_file_sha256="sha256:" + "d" * 64,
        processor=_Processor(token_count=32),
        expected_processor_sha256="e" * 64,
        context_length=64,
        max_output_tokens=8,
        processor_digest=lambda _processor: "e" * 64,
        image_resolver=lambda _record: object(),
    )
    assert result["ok"] is True

    processor = _Processor(token_count=32)
    processor.tokenizer = _BoundaryTokenizer("wrong_roundtrip")
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="does not round-trip"
    ):
        preflight.preflight_multimodal(
            _multimodal_schedule(),
            schedule_file_sha256="sha256:" + "d" * 64,
            processor=processor,
            expected_processor_sha256="e" * 64,
            context_length=64,
            max_output_tokens=8,
            processor_digest=lambda _processor: "e" * 64,
            image_resolver=lambda _record: _ClosableImage(),
        )


def test_multimodal_content_and_json_contract_readers_reject_substitution(
    tmp_path: Path,
) -> None:
    content_store = tmp_path / "content"
    content_store.mkdir()
    (content_store / "image_001").write_bytes(b"substituted")
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="identity does not match"
    ):
        preflight._image_resolver(content_store)(_multimodal_schedule().records[0])

    value = tmp_path / "value.json"
    value.write_text("[]", encoding="utf-8")
    with pytest.raises(
        preflight.QualificationRenderPreflightError, match="must be a JSON object"
    ):
        preflight._read_json_object(value, label="fixture")
