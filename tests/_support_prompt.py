"""Text prompts shared by runtime and evidence tests."""

from __future__ import annotations

import hashlib

from invarlock.core.runtime_provider import (
    EvaluationInputPart,
    EvaluationRecord,
    evaluation_input_parts_sha256,
)


def text_parts(text: str, *, role: str = "prompt") -> tuple[EvaluationInputPart, ...]:
    return (
        EvaluationInputPart(
            kind="text",
            role=role,
            text=text,
            sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        ),
    )


def prompt_record(
    *, role: str = "prompt", digest: str | None = None
) -> EvaluationRecord:
    text = "prompt"
    parts = text_parts(text, role=role)
    return EvaluationRecord(
        record_id="record",
        input_text=text,
        input_sha256=digest or evaluation_input_parts_sha256(parts),
        input_parts=parts,
    )
