"""Bind text outputs to the exact ordered prompts a provider received."""

from __future__ import annotations

import hashlib

from invarlock.core.runtime_provider import (
    EvaluationBatch,
    EvaluationRecord,
    RuntimeScoringRecord,
    evaluation_input_parts_sha256,
)


def require_text_prompts(batch: EvaluationBatch, *, backend: str) -> None:
    """Check the whole batch before either provider starts executing it."""
    for record in batch.records:
        parts = record.input_parts
        if len(parts) != 1 or parts[0].kind != "text" or parts[0].role != "prompt":
            raise ValueError(f"{backend} execution requires one prompt text input part")
        if record.input_sha256 != evaluation_input_parts_sha256(parts):
            raise ValueError(
                f"record {record.record_id!r} input_sha256 does not match "
                "authenticated input material"
            )


def scored_text(record: EvaluationRecord, output_text: str) -> RuntimeScoringRecord:
    return RuntimeScoringRecord(
        record_id=record.record_id,
        input_sha256=record.input_sha256,
        status="ok",
        output_text=output_text,
        output_sha256=hashlib.sha256(output_text.encode("utf-8")).hexdigest(),
    )


def matches_batch(
    batch: EvaluationBatch, records: tuple[RuntimeScoringRecord, ...]
) -> bool:
    """Compare both ordered bindings without materializing two more batches."""
    if len(batch.records) != len(records):
        return False
    for expected, observed in zip(batch.records, records, strict=True):
        if (
            expected.record_id != observed.record_id
            or expected.input_sha256 != observed.input_sha256
        ):
            return False
    return True
