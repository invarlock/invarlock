"""Text runtimes must preserve both halves of every ordered input binding."""

from __future__ import annotations

from dataclasses import replace

from invarlock.core.runtime_provider import (
    EvaluationBatch,
    EvaluationRecord,
    evaluation_input_parts_sha256,
)
from invarlock.runtime_providers._text_scoring import matches_batch, scored_text
from tests._support_prompt import text_parts


def test_ordered_input_bindings_require_length_id_and_prompt_digest():
    def prompt(name: str) -> EvaluationRecord:
        parts = text_parts(name)
        return EvaluationRecord(
            record_id=name,
            input_text=name,
            input_parts=parts,
            input_sha256=evaluation_input_parts_sha256(parts),
        )

    batch = EvaluationBatch(
        schedule_sha256="a" * 64, records=(prompt("first"), prompt("second"))
    )
    first, second = (scored_text(record, "same output") for record in batch.records)
    assert matches_batch(batch, (first, second))
    assert not matches_batch(batch, (second, first))
    assert not matches_batch(batch, (first,))
    assert not matches_batch(batch, (first, second, first))
    assert not matches_batch(batch, (replace(first, record_id="other"), second))
    assert not matches_batch(
        batch, (replace(first, input_sha256=second.input_sha256), second)
    )
