"""Validate retained judge measurements against a plan and two frozen runs.

Check source bytes and canonical JSON before interpreting provider fields.
Every profile must replay the same trial schedule and completeness rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from invarlock.evidence_pack_json import (
    StrictJsonError,
    parse_json_bytes,
    read_regular_file_bytes,
)
from invarlock.judge_measurement_types import (
    JudgeAttempt,
    JudgeMeasurementPlan,
    JudgeMeasurements,
)

from ._contract_support import (
    JUDGE_REQUEST_MAX_BYTES,
    MEASUREMENTS_MAX_BYTES,
    PLAN_MAX_BYTES,
    JudgeMeasurementContractError,
    _fail,
    _sha256,
    canonical_payload,
)
from ._inspect_contract import INSPECT_SOURCE_FORMAT as INSPECT_SOURCE_FORMAT
from ._inspect_contract import (
    INSPECT_SOURCE_PROFILE,
    _check_inspect_shard_budgets,
    _inspect_source_trials,
)
from ._openai_compatible_replay import _check_openai_compatible_sources
from ._plan_contract import (
    TRIAL_ID_SCHEME,
    _PlanSnapshot,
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


def _decode_retained_source(source: dict[str, Any]) -> dict[str, Any]:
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
    return decoded


def _source_trials(
    source: dict[str, Any],
    *,
    inspect_collections: list[dict[str, Any]],
    runtime_sources: list[dict[str, Any]],
    openai_compatible_sources: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    decoded = _decode_retained_source(source)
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


@dataclass(frozen=True)
class _ReplayedSources:
    """Track which source records, events and responses each trial consumes."""

    source_ids: set[str]
    remaining_trials: dict[str, dict[str, Any]]
    shared_event_scope: str | None
    require_unique_response_ids: bool
    _positions: set[tuple[str, int, int]] = field(default_factory=set, init=False)
    _events: set[tuple[str, str]] = field(default_factory=set, init=False)
    _response_ids: set[str] = field(default_factory=set, init=False)

    def claim_attempt(self, attempt: JudgeAttempt) -> None:
        source = attempt["source"]
        source_id = source["source_id"]
        position = (source_id, source["record_index"], source["attempt_index"])
        if position in self._positions:
            _fail("source record positions must be unique across trials")
        self._positions.add(position)

        event = (self.shared_event_scope or source_id, source["model_event_id"])
        if event in self._events:
            _fail("retained model events must belong to exactly one attempt")
        self._events.add(event)

        # Inspect and compatible services retain provider response IDs across
        # shards. Generic retained JSON makes no such identity guarantee.
        response_id = attempt["request_id"]
        if self.require_unique_response_ids and response_id is not None:
            if response_id in self._response_ids:
                _fail("retained provider response IDs must be unique")
            self._response_ids.add(response_id)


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


def _check_completeness(
    completeness: dict[str, Any], *, expected: int, recorded: int, completed: int
) -> None:
    if completeness["expected_trials"] != expected:
        _fail("measurement expected-trial count is inconsistent")
    if completeness["recorded_trials"] != recorded:
        _fail("measurement recorded-trial count is inconsistent")
    if completeness["completed_trials"] != completed:
        _fail("measurement completed-trial count is inconsistent")
    expected_status = "complete" if completed == expected else "incomplete"
    if completeness["status"] != expected_status:
        _fail("measurement completeness status is inconsistent")


def validate_measurements(
    value: JudgeMeasurements,
    plan: JudgeMeasurementPlan,
    *,
    baseline_run: dict[str, Any],
    subject_run: dict[str, Any],
) -> None:
    """Replay retained source normalization and validate every planned slot."""

    _validate_measurements(
        value, _PlanSnapshot(plan), baseline_run=baseline_run, subject_run=subject_run
    )


def _validate_measurements(
    value: JudgeMeasurements,
    snapshot: _PlanSnapshot,
    *,
    baseline_run: dict[str, Any],
    subject_run: dict[str, Any],
) -> None:
    plan_sha256 = snapshot.sha256
    plan = snapshot.value
    raw = cast(dict[str, Any], value)
    plan_raw = cast(dict[str, Any], plan)
    _validate_measurement_shape(raw)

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
            replay.claim_attempt(attempt)
        if trial["status"] == "complete":
            completed += 1
        # Release each replayed trial after matching it. Any leftovers are extra.
        if replay.remaining_trials.pop(expected_id, None) != trial:
            _fail(f"retained source replay differs for trial {expected_id!r}")

    if replay.remaining_trials:
        _fail("retained source replay contains omitted or extra trials")
    if remaining_slots:
        _fail("measurements omit one or more planned trial slots")

    _check_completeness(
        raw["completeness"],
        expected=expected_count,
        recorded=len(trials),
        completed=completed,
    )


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
