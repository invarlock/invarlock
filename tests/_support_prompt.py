"""Text prompts shared by runtime and evidence tests."""

import hashlib

from invarlock.core.runtime_provider import EvaluationInputPart


def text_parts(text: str) -> tuple[EvaluationInputPart, ...]:
    return (
        EvaluationInputPart(
            kind="text",
            role="prompt",
            text=text,
            sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        ),
    )
