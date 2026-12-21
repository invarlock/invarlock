"""Semantic validation for retained bounded judge measurements.

JSON Schema closes each wire shape.  This module validates relationships that
schemas cannot express: content digests, fixed schedules, frozen-answer
bindings, retry selection, source replay, and completeness accounting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple, cast

from invarlock.evidence_pack_json import (
    StrictJsonError,
    parse_json_bytes,
    read_regular_file_bytes,
)
from invarlock.judge_measurement_types import (
    JudgeMeasurementPlan,
    JudgeMeasurements,
)
from invarlock.judge_measurements.openai_compatible_contract import (
    OpenAICompatibleContractError,
    decode_http_blob,
    failure_details,
    has_credential_field,
    normalize_configuration,
    response_facts,
    service_identity,
    wire_request,
)

from ._contract_support import (
    JUDGE_REQUEST_MAX_BYTES,
    MEASUREMENTS_MAX_BYTES,
    PLAN_MAX_BYTES,
    JudgeMeasurementContractError,
    _fail,
    _sha256,
    _text_sha256,
    canonical_payload,
)
from ._inspect_contract import INSPECT_SOURCE_FORMAT as INSPECT_SOURCE_FORMAT
from ._inspect_contract import (
    INSPECT_SOURCE_PROFILE,
    _check_inspect_shard_budgets,
    _inspect_source_trials,
)
from ._plan_contract import (
    TRIAL_ID_SCHEME,
    _validate_frozen_answer_bindings,
    measurement_plan_digest,
    render_judge_request,
    render_runtime_prompt,
    validate_measurement_plan,
)
from ._runtime_contract import _check_runtime_provider_sources
from ._trial_contract import (
    _check_attempts,
    _check_trial_integer_types,
    _single_provider_attempt,
    _validate_measurement_shape,
)

PLAN_FORMAT = "invarlock/judge-measurement-plan-v1"
MEASUREMENTS_FORMAT = "invarlock/judge-measurements-v1"
SOURCE_FORMAT = "invarlock/retained-judge-json-v1"
RUNTIME_PROVIDER_SOURCE_FORMAT = "retained-runtime-provider-judge-v1"
OPENAI_COMPATIBLE_SOURCE_PROFILE = "retained-openai-compatible-judge-v1"
OPENAI_COMPATIBLE_SOURCE_FORMAT = "invarlock/retained-openai-compatible-judge-v1"


def expected_trial_id(
    plan_sha256: str, case_id: str, side: str, repetition: int
) -> str:
    """Derive the stable bounded identifier for one planned trial slot."""

    material = canonical_payload([plan_sha256, case_id, side, repetition])
    return "trial-" + _sha256(material)


def _load_object(path: Path, *, maximum: int, label: str) -> dict[str, Any]:
    try:
        payload = read_regular_file_bytes(path, label=label, max_bytes=maximum)
        decoded = parse_json_bytes(payload, label=label)
    except StrictJsonError as exc:
        raise JudgeMeasurementContractError(str(exc)) from exc
    if not isinstance(decoded, dict):
        _fail(f"{label} must decode to a JSON object")
    return cast(dict[str, Any], decoded)


def load_measurement_plan(path: Path) -> JudgeMeasurementPlan:
    """Read and validate a bounded plan from one immutable file snapshot."""

    decoded = _load_object(
        Path(path), maximum=PLAN_MAX_BYTES, label="judge measurement plan"
    )
    plan = cast(JudgeMeasurementPlan, decoded)
    validate_measurement_plan(plan)
    return plan


def _source_trials(
    source: dict[str, Any],
    *,
    inspect_collections: list[dict[str, Any]],
    runtime_sources: list[dict[str, Any]],
    openai_compatible_sources: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    content = source["content"]
    encoded = content.encode("utf-8")
    if len(encoded) != source["byte_size"]:
        _fail(f"source {source['source_id']!r} byte_size does not match content")
    if _sha256(encoded) != source["sha256"]:
        _fail(f"source {source['source_id']!r} digest does not match content")
    try:
        decoded = parse_json_bytes(encoded, label=f"source {source['source_id']!r}")
    except StrictJsonError as exc:
        raise JudgeMeasurementContractError(str(exc)) from exc
    if canonical_payload(decoded) != encoded:
        _fail(f"source {source['source_id']!r} content must use canonical JSON")
    if not isinstance(decoded, dict):
        _fail(f"source {source['source_id']!r} has an unsupported retained shape")
    if source["profile"] == INSPECT_SOURCE_PROFILE:
        trials = _inspect_source_trials(decoded)
        inspect_collections.append(decoded["collection"])
        return trials
    if source["profile"] == RUNTIME_PROVIDER_SOURCE_FORMAT:
        profile_name = "runtime-provider"
        source_format = RUNTIME_PROVIDER_SOURCE_FORMAT
        provider_sources = runtime_sources
        required = {
            "format",
            "runtime_spec",
            "artifact_identity",
            "scoring_observation",
            "provider_receipt",
            "trials",
        }
    elif source["profile"] == OPENAI_COMPATIBLE_SOURCE_PROFILE:
        profile_name = "OpenAI-compatible"
        source_format = OPENAI_COMPATIBLE_SOURCE_FORMAT
        provider_sources = openai_compatible_sources
        required = {
            "format",
            "collection",
            "http",
            "service_identity",
            "trials",
        }
    else:
        if (
            set(decoded) != {"format", "trials"}
            or decoded.get("format") != SOURCE_FORMAT
            or not isinstance(decoded.get("trials"), list)
        ):
            _fail(f"source {source['source_id']!r} has an unsupported retained profile")
        for trial in decoded["trials"]:
            if not isinstance(trial, dict) or not isinstance(
                trial.get("attempts"), list
            ):
                _fail("retained source trials must be objects with attempt arrays")
            if any(not isinstance(attempt, dict) for attempt in trial["attempts"]):
                _fail("retained source attempts must be objects")
        return cast(list[dict[str, Any]], decoded["trials"])

    if (
        set(decoded) != required
        or decoded.get("format") != source_format
        or not isinstance(decoded.get("trials"), list)
    ):
        _fail(
            f"source {source['source_id']!r} has an unsupported {profile_name} profile"
        )
    provider_sources.append(decoded)
    trials = cast(list[Any], decoded["trials"])
    if any(
        not isinstance(trial, dict)
        or not isinstance(trial.get("attempts"), list)
        or any(not isinstance(attempt, dict) for attempt in trial["attempts"])
        for trial in trials
    ):
        _fail(f"retained {profile_name} trials must contain attempt objects")
    return trials


def _openai_compatible_source_errors(
    source: dict[str, Any], plan: dict[str, Any]
) -> list[str]:
    """Replay one compatible-service source without contacting its endpoint."""

    errors: list[str] = []
    collection = source.get("collection")
    http = source.get("http")
    identity = source.get("service_identity")
    trials = source.get("trials")
    if (
        not isinstance(collection, dict)
        or not isinstance(http, dict)
        or set(http)
        != {
            "outcome",
            "request",
            "response_status",
            "response_headers",
            "response_body",
        }
        or not isinstance(identity, dict)
        or set(identity)
        != {
            "service",
            "endpoint_sha256",
            "requested_model",
            "response_model",
            "request_id",
            "system_fingerprint",
        }
        or not isinstance(trials, list)
        or len(trials) != 1
        or not isinstance(trials[0], dict)
    ):
        return ["retained OpenAI-compatible source has an unsupported shape"]
    try:
        checked = normalize_configuration(
            collection, maximum_input_bytes=MEASUREMENTS_MAX_BYTES
        )
    except OpenAICompatibleContractError:
        return ["retained compatible endpoint configuration is invalid"]
    if checked != collection:
        errors.append("retained compatible endpoint is not canonical")
    judge = plan["judge"]
    config = judge["config"]
    schedule = plan["schedule"]
    expected_identity = service_identity(checked)
    if (
        identity["service"] != expected_identity["service"]
        or identity["endpoint_sha256"] != expected_identity["endpoint_sha256"]
        or identity["requested_model"] != collection["model"]
    ):
        errors.append("retained compatible endpoint identity is invalid")
    if (
        judge["provider"] != "openai_compatible"
        or judge["requested_model"] != collection["model"]
        or collection["model"] not in judge["approved_resolved_models"]
        or judge["model_identity"] != {"kind": "hosted_api", "weights_sha256": None}
        or judge.get("service_identity") != expected_identity
        or config["reasoning_effort"] is not None
        or config["seed"] is None
        or schedule["max_attempts"] != 1
        or schedule["retry_on"]
        or schedule["cache"] != "forbid"
    ):
        errors.append("retained compatible source differs from the strict plan")
    attempt = _single_provider_attempt(trials[0])
    if attempt is None:
        errors.append("retained compatible trial must contain one attempt")
        return errors
    request_blob = attempt.get("request")
    if not isinstance(request_blob, dict) or not isinstance(
        request_blob.get("text"), str
    ):
        errors.append("retained compatible request material is invalid")
        return errors
    try:
        normalized = parse_json_bytes(
            request_blob["text"].encode("utf-8"), label="retained compatible request"
        )
    except (StrictJsonError, UnicodeEncodeError) as exc:
        return [f"retained compatible request material is invalid: {str(exc)[:240]}"]
    if not isinstance(normalized, dict):
        return ["retained compatible normalized request must be an object"]
    expected_wire = wire_request(
        response_format_profile=collection.get("response_format", "json_object"),
        model=collection["model"],
        messages=normalized.get("messages"),
        temperature=config["temperature"],
        top_p=config["top_p"],
        max_tokens=config["max_output_tokens"],
        seed=config["seed"],
        rating_labels=[item["label"] for item in plan["scale"]["ratings"]],
    )
    try:
        wire_matches = canonical_payload(http["request"]) == canonical_payload(
            expected_wire
        )
    except (TypeError, ValueError):
        wire_matches = False
    if not wire_matches or has_credential_field(http["request"]):
        errors.append(
            "retained compatible wire request differs from the approved request"
        )

    errors.extend(
        _compatible_response_errors(
            http, attempt=attempt, identity=identity, judge=judge
        )
    )
    return errors


def _compatible_response_errors(
    http: dict[str, Any],
    *,
    attempt: dict[str, Any],
    identity: dict[str, Any],
    judge: dict[str, Any],
) -> list[str]:
    """Check the retained HTTP response against its attempt and service identity."""

    errors: list[str] = []
    headers = http.get("response_headers")
    if not isinstance(headers, dict) or any(
        name not in {"content-type", "server", "x-request-id"}
        or not isinstance(value, str)
        or len(value) > 512
        or any(
            ord(character) < 32 or 127 <= ord(character) <= 159 for character in value
        )
        for name, value in headers.items()
    ):
        errors.append("retained compatible response headers are invalid")
    status = http.get("response_status")
    outcome = http.get("outcome")
    allowed_outcomes = {
        "success",
        "http_error",
        "transport_error",
        "malformed_response",
        "response_too_large",
        "credential_echo",
    }
    if not isinstance(outcome, str) or outcome not in allowed_outcomes:
        errors.append("retained compatible HTTP outcome is invalid")
        return errors
    if outcome == "transport_error":
        valid_status = status is None
    else:
        valid_status = type(status) is int and 100 <= status <= 599
    if not valid_status:
        errors.append("retained compatible HTTP status is invalid")
        return errors

    response_body = http.get("response_body")
    decoded_response: object = None
    if response_body is not None:
        try:
            raw_response = decode_http_blob(response_body)
        except OpenAICompatibleContractError:
            errors.append("retained compatible response body is invalid")
            return errors
        if len(raw_response) > 2 * 1024 * 1024:
            errors.append("retained compatible response body exceeds its byte limit")
            return errors
        try:
            decoded_response = parse_json_bytes(
                raw_response, label="retained compatible response"
            )
        except StrictJsonError:
            decoded_response = None
        if has_credential_field(decoded_response):
            errors.append("retained compatible response contains credential material")

    if outcome == "success":
        if status != 200 or response_body is None:
            errors.append("retained compatible success response is incomplete")
            return errors
        try:
            facts = response_facts(
                decoded_response,
                approved_models=judge["approved_resolved_models"],
                max_output_tokens=judge["config"]["max_output_tokens"],
            )
        except OpenAICompatibleContractError:
            errors.append("retained compatible success response is invalid")
            return errors
        content = facts["content"]
        response = attempt.get("response")
        if (
            attempt.get("status") != "completed"
            or not isinstance(response, dict)
            or response.get("text") != content
            or response.get("sha256") != _text_sha256(content)
            or attempt.get("resolved_model") != facts["model"]
            or attempt.get("request_id") != facts["request_id"]
            or attempt.get("finish_reason") != facts["finish_reason"]
            or attempt.get("usage") != facts["usage"]
            or identity["response_model"] != facts["model"]
            or identity["request_id"] != facts["request_id"]
            or identity["system_fingerprint"] != facts["system_fingerprint"]
        ):
            errors.append("retained compatible completion identity is invalid")
        return errors

    if outcome == "http_error" and (
        status == 200 or (response_body is None and not 300 <= cast(int, status) <= 399)
    ):
        errors.append("retained compatible HTTP error outcome is invalid")
    if outcome in {"transport_error", "response_too_large", "credential_echo"} and (
        response_body is not None
    ):
        errors.append("retained compatible unsafe failure retained a response body")
    if outcome in {"transport_error", "credential_echo"} and headers:
        errors.append("retained compatible unsafe failure retained response headers")
    expected_code, expected_message = failure_details(outcome, status)
    error = attempt.get("error")
    if (
        attempt.get("status") != "cancelled"
        or attempt.get("response") is not None
        or not isinstance(error, dict)
        or error.get("code") != expected_code
        or error.get("message") != expected_message
        or attempt.get("resolved_model") is not None
        or attempt.get("request_id") is not None
        or attempt.get("finish_reason") is not None
        or attempt.get("usage") is not None
        or identity["response_model"] is not None
        or identity["request_id"] is not None
        or identity["system_fingerprint"] is not None
    ):
        errors.append("retained compatible failed outcome is invalid")
    return errors


def _check_openai_compatible_sources(
    sources: list[dict[str, Any]], plan: dict[str, Any]
) -> None:
    if not sources:
        return
    collection = sources[0].get("collection")
    spent_input_bytes = 0
    for source in sources:
        if source.get("collection") != collection:
            _fail("retained compatible shards have inconsistent endpoint configuration")
        errors = _openai_compatible_source_errors(source, plan)
        if errors:
            _fail(errors[0])
        spent_input_bytes += len(canonical_payload(source["http"]["request"]))
    assert isinstance(collection, dict)
    spent_calls = len(sources)
    if (
        spent_calls > collection["max_calls"]
        or spent_input_bytes > collection["max_input_bytes"]
        or spent_calls * plan["judge"]["config"]["max_output_tokens"]
        > collection["max_output_tokens"]
    ):
        _fail("retained compatible shards exceed their aggregate resource reservations")


class _ReplayedSources(NamedTuple):
    source_ids: set[str]
    remaining_trials: dict[str, dict[str, Any]]
    shared_event_scope: str | None
    require_unique_response_ids: bool


def _replay_measurement_sources(
    raw: dict[str, Any], plan: dict[str, Any], *, plan_sha256: str
) -> _ReplayedSources:
    source_ids: set[str] = set()
    replayed: dict[str, dict[str, Any]] = {}
    inspect_collections: list[dict[str, Any]] = []
    runtime_sources: list[dict[str, Any]] = []
    openai_compatible_sources: list[dict[str, Any]] = []
    for source in raw["sources"]:
        source_id = source["source_id"]
        if source_id in source_ids:
            _fail("measurement source IDs must be unique")
        source_ids.add(source_id)
        trials = _source_trials(
            source,
            inspect_collections=inspect_collections,
            runtime_sources=runtime_sources,
            openai_compatible_sources=openai_compatible_sources,
        )
        for record_index, trial in enumerate(trials):
            _check_trial_integer_types(trial)
            trial_id = trial.get("trial_id")
            if not isinstance(trial_id, str) or trial_id in replayed:
                _fail("retained sources must contain unique trial IDs")
            for attempt_index, attempt in enumerate(trial.get("attempts", [])):
                mapping = attempt.get("source")
                if not isinstance(mapping, dict) or (
                    mapping.get("source_id") != source_id
                    or mapping.get("record_index") != record_index
                    or mapping.get("attempt_index") != attempt_index
                ):
                    _fail("retained source position mapping is inconsistent")
            replayed[trial_id] = trial

    _check_inspect_shard_budgets(inspect_collections, replayed, plan)
    _check_runtime_provider_sources(runtime_sources, plan, plan_sha256=plan_sha256)
    _check_openai_compatible_sources(openai_compatible_sources, plan)
    return _ReplayedSources(
        source_ids=source_ids,
        remaining_trials=replayed,
        shared_event_scope=raw["source_profile"] if inspect_collections else None,
        require_unique_response_ids=bool(
            inspect_collections or openai_compatible_sources
        ),
    )


def validate_measurements(
    value: JudgeMeasurements,
    plan: JudgeMeasurementPlan,
    *,
    baseline_run: dict[str, Any],
    subject_run: dict[str, Any],
) -> None:
    """Replay retained source normalization and validate every planned slot."""

    validate_measurement_plan(plan)
    raw = cast(dict[str, Any], value)
    plan_raw = cast(dict[str, Any], plan)
    _validate_measurement_shape(raw)

    plan_sha256 = _sha256(canonical_payload(plan_raw))
    if raw["plan_sha256"] != plan_sha256:
        _fail("measurements do not bind the supplied plan")

    _validate_frozen_answer_bindings(plan, baseline_run, subject_run)

    replay = _replay_measurement_sources(raw, plan_raw, plan_sha256=plan_sha256)

    bindings = {item["case_id"]: item for item in plan_raw["answer_bindings"]}
    repetitions = plan_raw["schedule"]["repetitions"]
    remaining_slots = {
        (case_id, side, repetition)
        for case_id in bindings
        for side in ("baseline", "subject")
        for repetition in range(1, repetitions + 1)
    }
    expected_count = len(remaining_slots)
    seen_ids: set[str] = set()
    completed = 0
    source_positions: set[tuple[str, int, int]] = set()
    source_events: set[tuple[str, str]] = set()
    provider_response_ids: set[str] = set()

    trials = cast(list[dict[str, Any]], raw["trials"])
    for trial in trials:
        case_id, side = trial["case_id"], trial["side"]
        slot = (case_id, side, trial["repetition"])
        if slot not in remaining_slots:
            _fail("measurements contain an unknown or duplicate planned trial slot")
        remaining_slots.remove(slot)
        expected_id = expected_trial_id(plan_sha256, *slot)
        if trial["trial_id"] != expected_id or expected_id in seen_ids:
            _fail("measurement trial ID does not match its planned slot")
        seen_ids.add(expected_id)
        if trial["plan_sha256"] != plan_sha256:
            _fail(f"trial {expected_id!r} does not bind the supplied plan")
        binding = bindings[case_id]
        if trial["answer_sha256"] != binding[f"{side}_answer_sha256"]:
            _fail(f"trial {expected_id!r} does not bind the frozen answer")
        _check_attempts(
            trial,
            plan=plan_raw,
            source_ids=replay.source_ids,
            expected_request_sha256=binding[f"{side}_request_sha256"],
        )
        for attempt in trial["attempts"]:
            source = attempt["source"]
            source_id = source["source_id"]
            position = (source_id, source["record_index"], source["attempt_index"])
            if position in source_positions:
                _fail("source record positions must be unique across trials")
            source_positions.add(position)
            event = (replay.shared_event_scope or source_id, source["model_event_id"])
            if event in source_events:
                _fail("retained model events must belong to exactly one attempt")
            source_events.add(event)
            # The pinned Inspect projection records the provider response ID.
            # It cannot represent independent calls in separate retained shards.
            # Generic retained JSON does not promise this identity semantics.
            response_id = attempt["request_id"]
            if replay.require_unique_response_ids and response_id is not None:
                if response_id in provider_response_ids:
                    _fail("retained provider response IDs must be unique")
                provider_response_ids.add(response_id)
        if trial["status"] == "complete":
            completed += 1
        # Release each replayed trial after matching it. Any leftovers are extra.
        if replay.remaining_trials.pop(expected_id, None) != trial:
            _fail(f"retained source replay differs for trial {expected_id!r}")

    if replay.remaining_trials:
        _fail("retained source replay contains omitted or extra trials")
    if remaining_slots:
        _fail("measurements omit one or more planned trial slots")

    completeness = raw["completeness"]
    if completeness["expected_trials"] != expected_count:
        _fail("measurement expected-trial count is inconsistent")
    if completeness["recorded_trials"] != len(trials):
        _fail("measurement recorded-trial count is inconsistent")
    if completeness["completed_trials"] != completed:
        _fail("measurement completed-trial count is inconsistent")
    expected_status = "complete" if completed == expected_count else "incomplete"
    if completeness["status"] != expected_status:
        _fail("measurement completeness status is inconsistent")


def load_measurements(
    path: Path,
    *,
    plan: JudgeMeasurementPlan,
    baseline_run: dict[str, Any],
    subject_run: dict[str, Any],
) -> JudgeMeasurements:
    """Read and validate retained measurements from one bounded snapshot."""

    decoded = _load_object(
        Path(path), maximum=MEASUREMENTS_MAX_BYTES, label="judge measurements"
    )
    measurements = cast(JudgeMeasurements, decoded)
    validate_measurements(
        measurements,
        plan,
        baseline_run=baseline_run,
        subject_run=subject_run,
    )
    return measurements


__all__ = [
    "JudgeMeasurementContractError",
    "JUDGE_REQUEST_MAX_BYTES",
    "MEASUREMENTS_FORMAT",
    "MEASUREMENTS_MAX_BYTES",
    "PLAN_FORMAT",
    "PLAN_MAX_BYTES",
    "SOURCE_FORMAT",
    "TRIAL_ID_SCHEME",
    "canonical_payload",
    "expected_trial_id",
    "load_measurement_plan",
    "load_measurements",
    "measurement_plan_digest",
    "render_judge_request",
    "render_runtime_prompt",
    "validate_measurement_plan",
    "validate_measurements",
]
