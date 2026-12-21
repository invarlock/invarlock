"""Check retained trial shapes, attempt transitions and deterministic ratings."""

from __future__ import annotations

from typing import Any

from invarlock.evidence_pack_json import StrictJsonError, parse_json_bytes
from invarlock.judge_measurement_types import JudgeAttempt, JudgeParseResult
from invarlock.public_contracts import load_judge_measurements_schema

from ._contract_support import (
    JUDGE_REQUEST_MAX_BYTES,
    MEASUREMENTS_MAX_BYTES,
    _bounded_canonical,
    _fail,
    _require_integer,
    _sha256,
    _validate_schema,
    _validator,
)


def _precheck_measurement_counts(raw: dict[str, Any]) -> None:
    sources = raw.get("sources")
    trials = raw.get("trials")
    if isinstance(sources, list) and len(sources) > 1_000:
        _fail("judge measurements exceed the source-count limit")
    if isinstance(trials, list):
        if len(trials) > 200_000:
            _fail("judge measurements exceed the trial-count limit")
        for trial in trials:
            if not isinstance(trial, dict):
                continue
            attempts = trial.get("attempts")
            if isinstance(attempts, list) and len(attempts) > 3:
                _fail("judge measurements exceed the per-trial attempt limit")


def _check_trial_integer_types(trial: dict[str, Any]) -> None:
    _require_integer(trial.get("repetition"), "trial repetition")
    selected = trial.get("selected_attempt")
    if selected is not None:
        _require_integer(selected, "selected attempt")
    attempts = trial.get("attempts")
    if not isinstance(attempts, list):
        _fail("trial attempts must be an array")
    for attempt in attempts:
        if not isinstance(attempt, dict):
            _fail("trial attempts must be objects")
        _require_integer(attempt.get("attempt"), "attempt number")
        source = attempt.get("source")
        if not isinstance(source, dict):
            _fail("attempt source mapping must be an object")
        _require_integer(source.get("record_index"), "source record index")
        _require_integer(source.get("attempt_index"), "source attempt index")
        usage = attempt.get("usage")
        if usage is not None:
            if not isinstance(usage, dict):
                _fail("attempt usage must be an object or null")
            _require_integer(usage.get("input_tokens"), "usage input_tokens")
            _require_integer(usage.get("output_tokens"), "usage output_tokens")


def _validate_measurement_trial_shape(trial: dict[str, Any]) -> None:
    schema = load_judge_measurements_schema()["properties"]["trials"]["items"]
    error = next(
        _validator("measurements").evolve(schema=schema).iter_errors(trial), None
    )
    if error is not None:
        path = "/".join(str(part) for part in error.absolute_path)
        location = f" at {path}" if path else ""
        _fail(f"retained judge trial is invalid{location}: {error.message[:240]}")
    _check_trial_integer_types(trial)


def _check_blob(blob: dict[str, Any], label: str) -> None:
    content = blob["text"].encode("utf-8")
    if len(content) > JUDGE_REQUEST_MAX_BYTES:
        _fail(f"{label} exceeds the {JUDGE_REQUEST_MAX_BYTES}-byte limit")
    if _sha256(content) != blob["sha256"]:
        _fail(f"{label} digest does not match its UTF-8 text")


def _check_trial_result(
    trial: dict[str, Any], plan: dict[str, Any], *, expected_selected: int | None
) -> None:
    selected = trial["selected_attempt"]
    if selected != expected_selected:
        _fail(
            f"trial {trial['trial_id']!r} did not select the first completed response"
        )

    attempts: list[JudgeAttempt] = trial["attempts"]
    parsed = trial["parse"]
    expected_parse: JudgeParseResult
    scale = {item["label"]: item["value"] for item in plan["scale"]["ratings"]}
    if selected is not None:
        response = attempts[selected - 1]["response"]
        assert response is not None  # established by completed-attempt validation
        try:
            decoded = parse_json_bytes(
                response["text"].encode("utf-8"), label="judge response"
            )
        except StrictJsonError:
            decoded = None
        if (
            isinstance(decoded, dict)
            and set(decoded) == {"rating"}
            and isinstance(decoded["rating"], str)
            and decoded["rating"] in scale
        ):
            rating = decoded["rating"]
            expected_parse = {"status": "ok", "rating": rating, "value": scale[rating]}
        else:
            expected_parse = {"status": "invalid", "rating": None, "value": None}
    elif attempts and attempts[-1]["status"] == "refusal":
        expected_parse = {"status": "refusal", "rating": None, "value": None}
    else:
        expected_parse = {"status": "unavailable", "rating": None, "value": None}
    if parsed != expected_parse:
        _fail("parsed judge result does not match deterministic response replay")
    if (trial["status"] == "complete") != (parsed["status"] == "ok"):
        _fail("trial completeness must agree with its parse outcome")


def _check_attempt_outcome(attempt: JudgeAttempt, plan: dict[str, Any]) -> None:
    status = attempt["status"]
    if status == "transport_error":
        if attempt["error"] is None:
            _fail("transport errors require retained error information")
        if attempt["response"] is not None:
            _fail("transport errors must not retain a completed response")
    elif status == "completed":
        if attempt["response"] is None or attempt["error"] is not None:
            _fail("completed judge attempts require a response and no error")
        if attempt["resolved_model"] not in plan["judge"]["approved_resolved_models"]:
            _fail("completed judge attempt used an unapproved resolved model")
    elif attempt["error"] is None and status in {"timeout_ambiguous", "cancelled"}:
        _fail(f"{status} attempts require retained error information")


def _check_attempts(
    trial: dict[str, Any],
    *,
    plan: dict[str, Any],
    source_ids: set[str],
    expected_request_sha256: str,
) -> None:
    attempts = trial["attempts"]
    expected_numbers = list(range(1, len(attempts) + 1))
    if [attempt["attempt"] for attempt in attempts] != expected_numbers:
        _fail(f"trial {trial['trial_id']!r} attempts must be contiguous from one")
    if len(attempts) > plan["schedule"]["max_attempts"]:
        _fail(f"trial {trial['trial_id']!r} exceeds its approved attempt limit")

    expected_selected: int | None = None
    for index, attempt in enumerate(attempts):
        _check_blob(attempt["request"], "judge request")
        if attempt["request"]["sha256"] != expected_request_sha256:
            _fail(f"trial {trial['trial_id']!r} request was not approved by the plan")
        if attempt["response"] is not None:
            _check_blob(attempt["response"], "judge response")
        if attempt["source"]["source_id"] not in source_ids:
            _fail(f"trial {trial['trial_id']!r} references an unknown source")
        if attempt["source"]["attempt_index"] != index:
            _fail(f"trial {trial['trial_id']!r} source attempt index is inconsistent")
        if attempt["cache"] != "none":
            _fail("the fixed-answer judge profile forbids reused cached responses")

        _check_attempt_outcome(attempt, plan)
        status = attempt["status"]
        if status == "completed":
            expected_selected = attempt["attempt"]
        if index + 1 == len(attempts):
            continue
        if status != "transport_error":
            _fail(
                f"trial {trial['trial_id']!r} retained an attempt after a terminal result"
            )
        if "transport_error" not in plan["schedule"]["retry_on"]:
            _fail("transport retry was not approved by the plan")

    _check_trial_result(trial, plan, expected_selected=expected_selected)


def _single_provider_attempt(trial: dict[str, Any]) -> dict[str, Any] | None:
    """Checkpoint replay reaches provider checks before trial schema validation."""
    attempts = trial.get("attempts")
    if not isinstance(attempts, list) or len(attempts) != 1:
        return None
    attempt = attempts[0]
    return attempt if isinstance(attempt, dict) else None


def _validate_measurement_shape(raw: dict[str, Any]) -> None:
    _precheck_measurement_counts(raw)
    _bounded_canonical(raw, MEASUREMENTS_MAX_BYTES, "judge measurements")
    _validate_schema(raw, "measurements")
    for field in ("expected_trials", "recorded_trials", "completed_trials"):
        _require_integer(raw["completeness"][field], f"completeness {field}")
    for source in raw["sources"]:
        _require_integer(source["byte_size"], "source byte_size")
    for trial in raw["trials"]:
        _check_trial_integer_types(trial)
    if any(source["profile"] != raw["source_profile"] for source in raw["sources"]):
        _fail("measurement source profile differs from the declared profile")
