from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from invarlock.core.runtime_provider import RuntimeScoringRecord
from invarlock.runtime_import_authoring import (
    MAX_EXTERNAL_RECORDS,
    RuntimeImportAuthoringError,
    load_external_scoring_records_jsonl,
)
from tests.runtime._support_imports import _records, _schedule


def _record_payload(record: RuntimeScoringRecord) -> dict[str, object]:
    return {
        "record_id": record.record_id,
        "input_sha256": record.input_sha256,
        "status": record.status,
        "output_text": record.output_text,
        "output_sha256": record.output_sha256,
        "logprob_sum": record.logprob_sum,
        "token_count": record.token_count,
        "utf8_byte_count": record.utf8_byte_count,
        "error_code": record.error_code,
    }


def _write_record_objects(path: Path, values: list[object]) -> None:
    path.write_text(
        "".join(
            json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
            for value in values
        ),
        encoding="utf-8",
    )


def test_jsonl_adapter_loads_only_schedule_bound_per_record_facts(
    tmp_path: Path,
) -> None:
    records_path = tmp_path / "records.jsonl"
    records_path.write_text(
        "".join(
            json.dumps(
                {
                    "record_id": record.record_id,
                    "input_sha256": record.input_sha256,
                    "status": record.status,
                    "output_text": record.output_text,
                    "output_sha256": record.output_sha256,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
            for record in _records(("A", "B"))
        ),
        encoding="utf-8",
    )

    loaded = load_external_scoring_records_jsonl(
        records_path,
        schedule=_schedule(),
    )

    assert loaded == _records(("A", "B"))


def test_jsonl_adapter_rejects_aggregate_or_unknown_fields(tmp_path: Path) -> None:
    scheduled = _schedule().records[0]
    path = tmp_path / "summary.jsonl"
    path.write_text(
        json.dumps(
            {
                "record_id": scheduled.record_id,
                "input_sha256": scheduled.input_sha256,
                "status": "ok",
                "output_text": "A",
                "output_sha256": hashlib.sha256(b"A").hexdigest(),
                "accuracy": 1.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="aggregate summaries are not accepted",
    ):
        load_external_scoring_records_jsonl(path, schedule=_schedule())


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"", "non-empty newline-terminated JSONL"),
        (b"{}", "non-empty newline-terminated JSONL"),
        (b"{\n", "external record line 1"),
        (b"[]\n", "must be a JSON object"),
    ],
)
def test_jsonl_adapter_rejects_empty_unterminated_malformed_or_non_object_input(
    tmp_path: Path,
    payload: bytes,
    message: str,
) -> None:
    path = tmp_path / "invalid.jsonl"
    path.write_bytes(payload)

    with pytest.raises(RuntimeImportAuthoringError, match=message):
        load_external_scoring_records_jsonl(path, schedule=_schedule())


def test_jsonl_adapter_rejects_missing_required_record_identity(tmp_path: Path) -> None:
    path = tmp_path / "missing-identity.jsonl"
    value = _record_payload(_records(("A", "B"))[0])
    del value["input_sha256"]
    _write_record_objects(path, [value])

    with pytest.raises(RuntimeImportAuthoringError, match="missing 'input_sha256'"):
        load_external_scoring_records_jsonl(path, schedule=_schedule())


def test_jsonl_adapter_rejects_invalid_typed_record_facts(tmp_path: Path) -> None:
    path = tmp_path / "invalid-record.jsonl"
    value = _record_payload(_records(("A", "B"))[0])
    value["output_text"] = True
    _write_record_objects(path, [value])

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="external record line 1 is invalid: output_text must be a string or null",
    ):
        load_external_scoring_records_jsonl(path, schedule=_schedule())


def test_jsonl_adapter_rejects_blank_records(tmp_path: Path) -> None:
    path = tmp_path / "blank-record.jsonl"
    first, second = (_record_payload(record) for record in _records(("A", "B")))
    path.write_text(
        json.dumps(first, sort_keys=True, separators=(",", ":"))
        + "\n\n"
        + json.dumps(second, sort_keys=True, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeImportAuthoringError, match="line 2 must not be blank"):
        load_external_scoring_records_jsonl(path, schedule=_schedule())


def test_jsonl_adapter_rejects_reordered_schedule_records(tmp_path: Path) -> None:
    path = tmp_path / "reordered.jsonl"
    records = _records(("A", "B"))
    _write_record_objects(
        path, [_record_payload(record) for record in reversed(records)]
    )

    with pytest.raises(
        RuntimeImportAuthoringError,
        match="order and input identities must exactly match the schedule",
    ):
        load_external_scoring_records_jsonl(path, schedule=_schedule())


def test_jsonl_adapter_rejects_backend_error_records(tmp_path: Path) -> None:
    path = tmp_path / "backend-error.jsonl"
    first, second = _records(("A", "B"))
    failed = RuntimeScoringRecord(
        record_id=first.record_id,
        input_sha256=first.input_sha256,
        status="error",
        error_code="backend_failure",
    )
    _write_record_objects(path, [_record_payload(failed), _record_payload(second)])

    with pytest.raises(RuntimeImportAuthoringError, match="'one' is not successful"):
        load_external_scoring_records_jsonl(path, schedule=_schedule())


def test_jsonl_adapter_rejects_output_digest_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "wrong-output-digest.jsonl"
    first, second = _records(("A", "B"))
    forged = replace(first, output_sha256="0" * 64)
    _write_record_objects(path, [_record_payload(forged), _record_payload(second)])

    with pytest.raises(RuntimeImportAuthoringError, match="output digest is invalid"):
        load_external_scoring_records_jsonl(path, schedule=_schedule())


def test_jsonl_adapter_rejects_missing_or_non_regular_file(tmp_path: Path) -> None:
    with pytest.raises(RuntimeImportAuthoringError, match="external scoring records"):
        load_external_scoring_records_jsonl(
            tmp_path / "missing.jsonl", schedule=_schedule()
        )

    directory = tmp_path / "records.jsonl"
    directory.mkdir()
    with pytest.raises(RuntimeImportAuthoringError, match="regular file"):
        load_external_scoring_records_jsonl(directory, schedule=_schedule())


def test_jsonl_adapter_rejects_record_count_above_closed_limit(tmp_path: Path) -> None:
    path = tmp_path / "too-many.jsonl"
    path.write_bytes(b"{}\n" * (MAX_EXTERNAL_RECORDS + 1))

    with pytest.raises(
        RuntimeImportAuthoringError,
        match=f"exceed the {MAX_EXTERNAL_RECORDS}-record limit",
    ):
        load_external_scoring_records_jsonl(path, schedule=_schedule())
