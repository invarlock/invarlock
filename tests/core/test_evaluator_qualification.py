from __future__ import annotations

import json
from pathlib import Path

from invarlock.evaluator_qualification import (
    EVALUATOR_QUALIFICATION_FORMAT,
    qualify_evaluator_export,
)
from tests.core._support_qualification import (
    _digest_bytes,
    _digest_text,
    qualification_fixture,
)


def test_custom_profile_qualifies_through_generic_sdk(tmp_path: Path) -> None:
    profile, schedule, export, raw = qualification_fixture(tmp_path)

    result = qualify_evaluator_export(
        profile_path=profile,
        schedule_path=schedule,
        export_path=export,
        raw_output_path=raw,
    )

    assert result.format == EVALUATOR_QUALIFICATION_FORMAT
    assert result.profile_id == "acme-proprietary-evaluator"
    assert result.outcome == "qualified_for_import"
    assert result.authority == "verdict_authority"
    assert result.record_count == 2
    assert result.scores == (1.0, 0.0)
    assert result.mean_score == 0.5
    assert [record.record_id for record in result.runtime_records()] == [
        "record-1",
        "record-2",
    ]


def test_observation_only_profile_never_exposes_runtime_records(tmp_path: Path) -> None:
    profile, schedule, export, raw = qualification_fixture(
        tmp_path,
        mode="observation_only",
    )

    result = qualify_evaluator_export(
        profile_path=profile,
        schedule_path=schedule,
        export_path=export,
        raw_output_path=raw,
    )

    assert result.outcome == "observation_only"
    assert result.authority == "observation_only"
    assert result.reason_codes == ("nondeterministic_judge",)
    assert result.record_count == 0
    assert result.scores == ()
    assert result.mean_score is None
    assert result.runtime_records() == ()


def test_result_serialization_is_canonical_and_digest_bound(tmp_path: Path) -> None:
    profile, schedule, export, raw = qualification_fixture(tmp_path)

    result = qualify_evaluator_export(
        profile_path=profile,
        schedule_path=schedule,
        export_path=export,
        raw_output_path=raw,
    )
    payload = json.loads(result.as_json())

    assert result.as_json().endswith("\n")
    assert payload["format"] == EVALUATOR_QUALIFICATION_FORMAT
    assert payload["bindings"] == {
        "dependency_lock_sha256": _digest_text("custom-evaluator==4.2.0\n"),
        "export_sha256": _digest_bytes(export.read_bytes()),
        "profile_sha256": _digest_bytes(profile.read_bytes()),
        "raw_output_sha256": _digest_bytes(raw.read_bytes()),
        "runner_sha256": _digest_text("custom runner"),
        "schedule_sha256": _digest_bytes(schedule.read_bytes()),
    }
    destination = tmp_path / "qualification.json"
    result.write(destination)
    assert destination.read_text(encoding="utf-8") == result.as_json()
