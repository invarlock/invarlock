"""Bounded live collection through one caller-supplied Inspect model."""

from __future__ import annotations

import asyncio
import fcntl
import importlib
import importlib.metadata
import os
import re
import stat
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, cast

from invarlock.captured_contracts import _read_at
from invarlock.evidence_pack_json import parse_json_bytes
from invarlock.filesystem.atomic_file import write_file_no_replace
from invarlock.filesystem.paths import (
    PathChangedError,
    entry_identity,
    pinned_directory,
)
from invarlock.judge_measurement_types import JudgeMeasurementPlan, JudgeMeasurements
from invarlock.judge_measurements.contracts import (
    canonical_payload,
    expected_trial_id,
    measurement_plan_digest,
)

from ._deadline import request_deadline
from ._inspect_events import _admission_event, _project_event
from .collector import (
    EXPORT_FORMAT,
    EXPORT_PROFILE,
    INSPECT_VERSION,
    MAX_RETAINED_EVENT_BYTES,
    CollectionOptions,
    InspectJudgeError,
    _check_options,
    _LiveCheckpoint,
    _render_request,
    import_export,
    prepare_inspect_config,
)

_HEADER = "collection.json"
_ADMISSION_PREFIX = "admission-"
_RESULT_PREFIX = "result-"
_LOCK = ".collection.lock"
_PROVIDER_ERROR_TYPES = frozenset(
    {
        "APIError",
        "APIConnectionError",
        "APITimeoutError",
        "APIStatusError",
        "APIResponseValidationError",
        "BadRequestError",
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
        "ConflictError",
        "UnprocessableEntityError",
        "RateLimitError",
        "InternalServerError",
    }
)
_TRANSPORT_ERROR_TYPES = frozenset(
    {
        "ConnectError",
        "ConnectTimeout",
        "PoolTimeout",
        "ReadError",
        "ReadTimeout",
        "WriteError",
        "WriteTimeout",
        "RemoteProtocolError",
        "LocalProtocolError",
        "ProxyError",
        "TimeoutException",
    }
)
_ERROR_TYPES = {
    "openai": _PROVIDER_ERROR_TYPES,
    "openai._exceptions": _PROVIDER_ERROR_TYPES,
    "anthropic": _PROVIDER_ERROR_TYPES,
    "anthropic._exceptions": _PROVIDER_ERROR_TYPES,
    "httpx": _TRANSPORT_ERROR_TYPES,
    "httpx._exceptions": _TRANSPORT_ERROR_TYPES,
    "httpx2": _TRANSPORT_ERROR_TYPES,
    "httpx2._exceptions": _TRANSPORT_ERROR_TYPES,
    "httpcore": _TRANSPORT_ERROR_TYPES,
    "httpcore._exceptions": _TRANSPORT_ERROR_TYPES,
    "httpcore2": _TRANSPORT_ERROR_TYPES,
    "httpcore2._exceptions": _TRANSPORT_ERROR_TYPES,
    "inspect_ai.model._model": frozenset({"ModelGenerateError", "AttemptTimeoutError"}),
    "builtins": frozenset(
        {
            "TimeoutError",
            "ConnectionRefusedError",
            "ConnectionResetError",
            "ConnectionAbortedError",
            "ValueError",
            "TypeError",
            "RuntimeError",
            "OSError",
            "PermissionError",
            "FileNotFoundError",
        }
    ),
    "ssl": frozenset({"SSLError", "SSLCertVerificationError"}),
    "socket": frozenset({"gaierror"}),
}
_PROVIDER_ERROR_CODES = frozenset(
    {
        "invalid_api_key",
        "insufficient_quota",
        "rate_limit_exceeded",
        "context_length_exceeded",
        "model_not_found",
        "invalid_request_error",
        "unsupported_value",
        "invalid_value",
        "unsupported_parameter",
        "content_policy_violation",
        "server_error",
        "account_deactivated",
    }
)


def _safe_failure(exception: Exception) -> tuple[str, dict[str, str]]:
    """Retain only closed diagnostic identifiers, never provider error text."""
    names: list[str] = []
    seen: set[int] = set()
    status_code: int | None = None
    provider_code: str | None = None
    incomplete = False
    current: BaseException | None = exception
    while current is not None and id(current) not in seen and len(seen) < 8:
        seen.add(id(current))
        kind = type(current)
        known = kind.__name__ in _ERROR_TYPES.get(kind.__module__, ())
        names.append(kind.__name__ if known else "UnknownError")
        if known and kind.__module__.split(".", 1)[0] in {"openai", "anthropic"}:
            fields = vars(current)
            status = fields.get("status_code")
            if status_code is None and type(status) is int and 100 <= status <= 599:
                status_code = status
            code = fields.get("code")
            if (
                provider_code is None
                and type(code) is str
                and code in _PROVIDER_ERROR_CODES
            ):
                provider_code = code
        cause = current.__cause__
        if cause is None:
            if current.__suppress_context__:
                incomplete = incomplete or current.__context__ is not None
            else:
                cause = current.__context__
                # An exception raised while handling another is not proof that
                # the earlier operation caused the current failure.
                incomplete = incomplete or cause is not None
        current = cause
    incomplete = incomplete or current is not None
    # Connection/pool failures precede sending application bytes. A provider's
    # generic APIConnectionError can wrap read/write failures, so is insufficient.
    before_send = bool({"ConnectError", "ConnectTimeout", "PoolTimeout"} & set(names))
    ambiguous = bool(
        {
            "ReadError",
            "ReadTimeout",
            "WriteError",
            "WriteTimeout",
            "RemoteProtocolError",
            "LocalProtocolError",
        }
        & set(names)
    )
    transport = (
        before_send
        and not ambiguous
        and not incomplete
        and "UnknownError" not in names
        and status_code is None
    )
    return (
        "transport_error" if transport else "timeout_ambiguous",
        {
            "code": "inspect-connect-failed" if transport else "inspect-call-failed",
            "message": (
                "Inspect judge call failed; exception_chain="
                + ">".join(names)
                + f"; http_status={status_code if status_code is not None else 'unavailable'}"
                + f"; provider_code={provider_code or 'unavailable'}"
            ),
        },
    )


@dataclass(frozen=True)
class RunnerOptions:
    """Execution limits and scorer identity for a durable checkpoint.

    ``stop_after_batches`` stops this invocation after fully retained batches.
    It is excluded from checkpoint identity, like the invocation timeout, so a
    later invocation can resume with the same plan and collection budgets.
    """

    checkpoint_directory: Path
    scorer_id: str
    invocation_timeout_seconds: int
    stop_after_batches: int | None = None

    def validate(self) -> None:
        if not isinstance(self.checkpoint_directory, Path):
            raise InspectJudgeError("checkpoint_directory must be a Path")
        if (
            not isinstance(self.scorer_id, str)
            or not self.scorer_id
            or len(self.scorer_id) > 128
            or any(
                char
                not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
                for char in self.scorer_id
            )
        ):
            raise InspectJudgeError("scorer_id must be a bounded identifier")
        if (
            type(self.invocation_timeout_seconds) is not int
            or not 1 <= self.invocation_timeout_seconds <= 7 * 24 * 60 * 60
        ):
            raise InspectJudgeError(
                "invocation_timeout_seconds must be between 1 and 604800"
            )
        if self.stop_after_batches is not None and (
            type(self.stop_after_batches) is not int
            or not 1 <= self.stop_after_batches <= 1_000_000
        ):
            raise InspectJudgeError("stop_after_batches must be between 1 and 1000000")


class _EventSink:
    def __init__(self) -> None:
        self.pending: Any | None = None
        self.complete: Any | None = None

    def on_pending(self, event: Any) -> None:
        if self.pending is not None:
            raise InspectJudgeError("one judge call emitted more than one model event")
        self.pending = event

    def on_complete(self, event: Any) -> None:
        if self.complete is not None:
            raise InspectJudgeError(
                "one judge call completed more than one model event"
            )
        self.complete = event


class _Pacer:
    def __init__(self, spacing: float) -> None:
        self._spacing = spacing
        self._last = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            delay = self._last + self._spacing - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            self._last = time.monotonic()


def _header(
    plan: JudgeMeasurementPlan,
    options: CollectionOptions,
    runner: RunnerOptions,
) -> dict[str, Any]:
    return {
        "format": EXPORT_FORMAT,
        "profile": EXPORT_PROFILE,
        "inspect_version": INSPECT_VERSION,
        "plan_sha256": measurement_plan_digest(plan),
        "collection": asdict(options),
        "scorer_id": runner.scorer_id,
    }


def _initialize_checkpoint(
    plan: JudgeMeasurementPlan,
    options: CollectionOptions,
    runner: RunnerOptions,
    directory_fd: int,
) -> None:
    runner.validate()
    directory = runner.checkpoint_directory
    expected = canonical_payload(_header(plan, options, runner))
    path = directory / _HEADER
    if _HEADER in os.listdir(directory_fd):
        observed, _ = _read_at(directory_fd, _HEADER, 65536)
        if observed != expected:
            raise InspectJudgeError("checkpoint identity differs from this collection")
    else:
        write_file_no_replace(path, expected)


def _empty_export(
    plan: JudgeMeasurementPlan,
    options: CollectionOptions,
    runner: RunnerOptions,
) -> dict[str, Any]:
    digest = measurement_plan_digest(plan)
    samples = []
    for binding in sorted(plan["answer_bindings"], key=lambda row: row["case_id"]):
        binding_raw = cast(dict[str, Any], binding)
        for side in ("baseline", "subject"):
            for repetition in range(1, plan["schedule"]["repetitions"] + 1):
                samples.append(
                    {
                        "id": expected_trial_id(
                            digest, binding["case_id"], side, repetition
                        ),
                        "epoch": 1,
                        "metadata": {
                            "case_id": binding["case_id"],
                            "side": side,
                            "repetition": repetition,
                            "plan_sha256": digest,
                            "answer_sha256": binding_raw[f"{side}_answer_sha256"],
                            "scorer_id": runner.scorer_id,
                        },
                        "events": [],
                    }
                )
    return {
        "format": EXPORT_FORMAT,
        "profile": EXPORT_PROFILE,
        "inspect_version": INSPECT_VERSION,
        "collection": asdict(options),
        "samples": samples,
    }


def _checkpoint_export(
    plan: JudgeMeasurementPlan,
    options: CollectionOptions,
    runner: RunnerOptions,
    directory_fd: int,
) -> dict[str, Any]:
    exported = _empty_export(plan, options, runner)
    by_id = {sample["id"]: sample for sample in exported["samples"]}
    records: dict[tuple[str, int], dict[str, Any]] = {}
    admissions: set[tuple[str, int]] = set()
    results: set[tuple[str, int]] = set()
    for name in sorted(os.listdir(directory_fd)):
        path = Path(name)
        if path.name in {_HEADER, _LOCK}:
            continue
        is_admission = path.name.startswith(_ADMISSION_PREFIX)
        is_result = path.name.startswith(_RESULT_PREFIX)
        if not (is_admission or is_result) or path.suffix != ".json":
            raise InspectJudgeError("checkpoint directory contains an unknown entry")
        payload, _ = _read_at(directory_fd, name, MAX_RETAINED_EVENT_BYTES + 4096)
        record = parse_json_bytes(payload, label="Inspect judge checkpoint attempt")
        if not isinstance(record, dict) or set(record) != {
            "trial_id",
            "attempt",
            "event",
        }:
            raise InspectJudgeError("checkpoint attempt has an unsupported shape")
        trial_id = record["trial_id"]
        attempt = record["attempt"]
        if trial_id not in by_id or type(attempt) is not int:
            raise InspectJudgeError("checkpoint attempt has an unknown identity")
        key = (trial_id, attempt)
        if is_admission:
            if key in admissions:
                raise InspectJudgeError("checkpoint contains duplicate admissions")
            admissions.add(key)
            records.setdefault(key, record)
        else:
            if key in results:
                raise InspectJudgeError("checkpoint contains duplicate results")
            results.add(key)
            records[key] = record
    if any(key not in admissions for key in results):
        raise InspectJudgeError("checkpoint result has no prior call admission")
    for (trial_id, attempt), record in sorted(records.items()):
        events = by_id[trial_id]["events"]
        if attempt != len(events) + 1:
            raise InspectJudgeError(
                "checkpoint attempts are missing, duplicated, or reordered"
            )
        events.append(record["event"])
    return exported


def _checkpoint_path(
    runner: RunnerOptions, prefix: str, trial_id: str, attempt: int
) -> Path:
    return runner.checkpoint_directory / f"{prefix}{trial_id}-{attempt:02d}.json"


@contextmanager
def _collection_lock(directory_fd: int) -> Iterator[int]:
    flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(_LOCK, flags, 0o600, dir_fd=directory_fd)
    try:
        current = os.fstat(descriptor)
        if (
            not stat.S_ISREG(current.st_mode)
            or current.st_uid != os.geteuid()
            or stat.S_IMODE(current.st_mode) & 0o077
        ):
            raise InspectJudgeError("collection lock is not a safe regular file")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise InspectJudgeError(
                "another collector is already using this checkpoint"
            ) from exc
        try:
            yield descriptor
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def _require_provider_retries_disabled(model: Any) -> None:
    api = getattr(model, "api", None)
    if (
        str(model).startswith("anthropic/")
        and getattr(api, "_invarlock_single_attempt", False) is not True
    ):
        raise InspectJudgeError(
            "Anthropic provider requires the configured single-attempt client"
        )
    client = getattr(api, "client", None)
    if client is None and str(model).startswith("google/"):
        if getattr(api, "_invarlock_single_attempt", False) is True:
            return
        raise InspectJudgeError(
            "Google provider requires the configured single-attempt client"
        )
    if getattr(client, "max_retries", None) != 0:
        raise InspectJudgeError("the Inspect provider client must expose max_retries=0")


def _require_clean_model_configuration(model: Any) -> None:
    model_config = getattr(model, "config", None)
    dump = getattr(model_config, "model_dump", None)
    if dump is None:
        raise InspectJudgeError("Inspect model configuration is unavailable")
    if dump(exclude_none=True):
        raise InspectJudgeError(
            "Inspect model configuration must not contain inherited settings"
        )
    api = getattr(model, "api", None)
    grader = str(model)
    if grader.startswith(("openai/", "anthropic/", "google/", "openrouter/")) and (
        getattr(api, "model_name", None) != grader.split("/", 1)[1]
    ):
        raise InspectJudgeError("Inspect provider model differs from its grader")
    responses_api = getattr(api, "responses_api", None)
    if responses_api not in (None, False):
        raise InspectJudgeError(
            "Inspect provider must explicitly use the chat-completion API"
        )
    if getattr(api, "service_tier", None) not in (None, "default"):
        raise InspectJudgeError("Inspect provider contains an unsupported service tier")
    allowed_model_args = {
        "max_retries": 0,
        "responses_api": False,
        "service_tier": "default",
    }
    for label, model_args in (
        ("model", getattr(model, "model_args", {})),
        ("provider", getattr(api, "model_args", {})),
    ):
        if not isinstance(model_args, dict) or any(
            key not in allowed_model_args or allowed_model_args[key] != value
            for key, value in model_args.items()
        ):
            raise InspectJudgeError(
                f"Inspect {label} model_args contain unsupported settings"
            )


_CLAUDE_MODEL_VERSION = re.compile(r"^claude-(?:[a-z]+-)?(\d+)(?:-(\d+))?(?:-|$)")
_GEMINI_MODEL_VERSION = re.compile(r"^gemini-(\d+)(?:\.(\d+))?(?:-|$)")


def _require_qualified_live_provider_model(grader: str) -> None:
    """Reject provider families whose pinned SDK wire shape is not qualified."""
    provider, _, model_name = grader.partition("/")
    if provider == "anthropic":
        match = _CLAUDE_MODEL_VERSION.match(model_name)
        if match is None or tuple(int(part or 0) for part in match.groups()) >= (
            4,
            6,
        ):
            raise InspectJudgeError(
                "the pinned Inspect anthropic live wire shape is not qualified for this model"
            )
    elif provider == "google":
        match = _GEMINI_MODEL_VERSION.match(model_name)
        if match is None or int(match.group(1)) >= 3:
            raise InspectJudgeError(
                "the pinned Inspect google live wire shape is not qualified for this model"
            )


def _frozen_rows(
    baseline_run: dict[str, Any],
    subject_run: dict[str, Any],
    *,
    per_case_reference: bool = False,
) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for side, run in (("baseline", baseline_run), ("subject", subject_run)):
        for record in run.get("records", []):
            if not isinstance(record, dict) or not isinstance(record.get("id"), str):
                raise InspectJudgeError("frozen run contains an invalid record")
            row = rows.setdefault(record["id"], {})
            if "input" in row and row["input"] != record.get("input"):
                raise InspectJudgeError("frozen paired inputs differ")
            if not isinstance(record.get("input"), str) or not isinstance(
                record.get("output"), str
            ):
                raise InspectJudgeError("frozen runs require text inputs and outputs")
            row["input"] = record["input"]
            row[side] = record["output"]
            if per_case_reference:
                expected = record.get("expected")
                if not isinstance(expected, str):
                    raise InspectJudgeError(
                        "per-case judging requires a string reference"
                    )
                if "expected" in row and row["expected"] != expected:
                    raise InspectJudgeError("frozen paired references differ")
                row["expected"] = expected
    return rows


async def _call_one(
    model: Any,
    *,
    request: dict[str, Any],
    config: Any,
    options: CollectionOptions,
    pacer: _Pacer,
    check_directory: Callable[[], None],
) -> dict[str, Any]:
    await pacer.wait()
    check_directory()
    model_module = importlib.import_module("inspect_ai.model")
    sink_module = importlib.import_module("inspect_ai.model._model")
    sink = _EventSink()
    messages = []
    for message in request["messages"]:
        classes = {
            "system": model_module.ChatMessageSystem,
            "user": model_module.ChatMessageUser,
            "assistant": model_module.ChatMessageAssistant,
        }
        cls = classes[message["role"]]
        messages.append(cls(content=message["content"]))
    failure_status = None
    failure_error = None
    try:
        with (
            sink_module.use_model_event_sink(sink),
            request_deadline(options.request_timeout_seconds),
        ):
            await model.generate(
                input=messages,
                tools=[],
                tool_choice="none",
                config=config,
                cache=False,
            )
    except TimeoutError as exc:
        failure_status, failure_error = _safe_failure(exc)
    except Exception as exc:
        if (
            sink.complete is None
            or getattr(sink.complete, "error", None) is not None
            or getattr(getattr(sink.complete, "output", None), "error", None)
        ):
            failure_status, failure_error = _safe_failure(exc)
    event = sink.complete or sink.pending
    if event is None:
        detail = f"; {failure_error['message']}" if failure_error is not None else ""
        raise InspectJudgeError(
            "Inspect did not expose a model event for the call" + detail
        ) from None
    return _project_event(
        event,
        expected_request=request,
        options=options,
        failure_status=failure_status,
        failure_error=failure_error,
    )


async def _retain_batch_results(
    tasks: list[asyncio.Task[tuple[str, dict[str, Any]]]],
    *,
    remaining: float,
    write_result: Callable[[str, dict[str, Any]], None],
    stopped: Callable[[str], JudgeMeasurements],
) -> JudgeMeasurements | None:
    """Retain finished calls once, including any that finish during cancellation."""
    persisted: set[str] = set()

    def persist(trial_id: str, event: dict[str, Any]) -> None:
        if trial_id not in persisted:
            write_result(trial_id, event)
            persisted.add(trial_id)

    try:
        async with asyncio.timeout(remaining):
            for completed_task in asyncio.as_completed(tasks):
                trial_id, event = await completed_task
                persist(trial_id, event)
    except TimeoutError:
        # Build the deadline result only after draining calls below.
        pass
    else:
        return None
    finally:
        if len(persisted) < len(tasks):
            for task in tasks:
                if not task.done():
                    task.cancel()
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)
            for outcome in outcomes:
                if isinstance(outcome, tuple):
                    persist(*outcome)
    return stopped("deadline")


def _require_single_attempt_model(
    plan: JudgeMeasurementPlan, options: CollectionOptions, model: Any
) -> None:
    """Check the caller's Inspect model before initializing a checkpoint."""
    if plan["schedule"]["max_attempts"] != 1:
        raise InspectJudgeError(
            "live Inspect collection currently requires max_attempts=1"
        )
    if importlib.metadata.version("inspect-ai") != INSPECT_VERSION:
        raise InspectJudgeError("unsupported installed Inspect version")
    if str(model) != options.grader:
        raise InspectJudgeError(
            "Inspect model identity differs from the approved grader"
        )
    _require_provider_retries_disabled(model)
    _require_clean_model_configuration(model)


async def _collect_pinned(
    *,
    plan: JudgeMeasurementPlan,
    options: CollectionOptions,
    runner: RunnerOptions,
    model: Any,
    baseline_run: dict[str, Any],
    subject_run: dict[str, Any],
    directory_fd: int,
    directory_bindings: tuple[tuple[Path, tuple[int, int, int]], ...],
    on_stop: Callable[[str], None] | None = None,
    status: dict[str, Any] | None = None,
) -> JudgeMeasurements:
    """Collect or resume fixed-answer judgments with durable attempt shards.

    The caller creates the Inspect model and therefore owns provider credentials.
    This function never accepts or writes credentials, provider URLs, or headers.
    """
    _check_options(plan, options)
    _require_qualified_live_provider_model(options.grader)
    runner.validate()
    _require_single_attempt_model(plan, options, model)

    def check_directory() -> None:
        for path, identity in directory_bindings:
            if entry_identity(path.stat(follow_symlinks=False)) != identity:
                raise PathChangedError("checkpoint directory ancestry changed")

    check_directory()
    _initialize_checkpoint(plan, options, runner, directory_fd)
    check_directory()
    with _collection_lock(directory_fd):
        config = prepare_inspect_config(plan, options)
        rows = _frozen_rows(
            baseline_run,
            subject_run,
            per_case_reference=plan["prompt"].get("reference_mode") == "per_case",
        )
        pacer = _Pacer(60 / options.requests_per_minute)
        started = time.monotonic()

        def replay() -> tuple[dict[str, Any], JudgeMeasurements]:
            check_directory()
            exported = _checkpoint_export(plan, options, runner, directory_fd)
            checkpoint = import_export(
                canonical_payload(exported),
                plan=plan,
                options=options,
                baseline_run=baseline_run,
                subject_run=subject_run,
            )
            check_directory()
            return exported, checkpoint

        def stopped(reason: str) -> JudgeMeasurements:
            result = replay()[1]
            if status is not None:
                status["stop_reason"] = reason
                if reason == "capacity_exhausted":
                    status["capacity"] = state.capacity_details()
            if on_stop is not None:
                on_stop(reason)
            return result

        exported, checkpoint = replay()
        state = _LiveCheckpoint(
            plan=plan,
            options=options,
            exported=exported,
            checkpoint=checkpoint,
            frozen_inputs=rows,
        )
        pending = deque(
            trial for trial in checkpoint["trials"] if not trial["attempts"]
        )
        # State holds the validated samples and trials. Release the initial source
        # text before dispatch and the independent replay at the end.
        del exported, checkpoint
        attempt = 1  # Live collection admits one attempt per trial.

        def write_event(prefix: str, trial_id: str, event: dict[str, Any]) -> None:
            state.replace_event(trial_id, event)
            record = {"trial_id": trial_id, "attempt": attempt, "event": event}
            write_file_no_replace(
                _checkpoint_path(runner, prefix, trial_id, attempt),
                canonical_payload(record),
            )
            check_directory()

        def write_result(trial_id: str, event: dict[str, Any]) -> None:
            check_directory()
            write_event(_RESULT_PREFIX, trial_id, event)

        async def run_item(
            trial_id: str, request: dict[str, Any]
        ) -> tuple[str, dict[str, Any]]:
            check_directory()
            event = await _call_one(
                model,
                request=request,
                config=config,
                options=options,
                pacer=pacer,
                check_directory=check_directory,
            )
            return trial_id, event

        completed_batches = 0
        while True:
            check_directory()
            admitted = min(len(pending), options.concurrency, state.capacity())
            remaining = runner.invocation_timeout_seconds - (time.monotonic() - started)
            # Report a terminal schedule before any invocation-specific stop.
            if not admitted:
                return stopped("capacity_exhausted" if pending else "complete")
            if remaining <= 0:
                return stopped("deadline")
            if (
                runner.stop_after_batches is not None
                and completed_batches >= runner.stop_after_batches
            ):
                return stopped("requested")

            scheduled: list[tuple[str, dict[str, Any]]] = []
            for _ in range(admitted):
                trial = pending.popleft()
                check_directory()
                trial_id = trial["trial_id"]
                row = rows[trial["case_id"]]
                request = _render_request(
                    plan,
                    input_text=row["input"],
                    answer=row[trial["side"]],
                    reference_text=row.get("expected"),
                )
                admission = _admission_event(
                    trial_id=trial_id,
                    attempt=attempt,
                    request=request,
                    options=options,
                )
                if len(canonical_payload(admission)) > MAX_RETAINED_EVENT_BYTES:
                    raise InspectJudgeError("admission event exceeds byte allowance")
                write_event(_ADMISSION_PREFIX, trial_id, admission)
                scheduled.append((trial_id, request))

            result = await _retain_batch_results(
                [
                    asyncio.create_task(run_item(trial_id, request))
                    for trial_id, request in scheduled
                ],
                remaining=remaining,
                write_result=write_result,
                stopped=stopped,
            )
            if result is not None:
                return result
            completed_batches += 1


async def collect(
    *,
    plan: JudgeMeasurementPlan,
    options: CollectionOptions,
    runner: RunnerOptions,
    model: Any,
    baseline_run: dict[str, Any],
    subject_run: dict[str, Any],
    on_stop: Callable[[str], None] | None = None,
    status: dict[str, Any] | None = None,
) -> JudgeMeasurements:
    """Collect through a checkpoint whose directory ancestry remains pinned."""
    if status is not None:
        status.clear()
    _check_options(plan, options)
    _require_qualified_live_provider_model(options.grader)
    runner.validate()
    if options.inspect_version != INSPECT_VERSION:
        raise InspectJudgeError("live collection requires current Inspect version")
    directory = runner.checkpoint_directory.absolute()
    runner = replace(runner, checkpoint_directory=directory)
    with pinned_directory(directory, create=True) as descriptor:
        directory_stat = os.fstat(descriptor)
        if (
            directory_stat.st_uid != os.geteuid()
            or stat.S_IMODE(directory_stat.st_mode) & 0o077
        ):
            raise InspectJudgeError(
                "checkpoint directory must be caller-owned and private"
            )
        paths = (*reversed(directory.parents), directory)
        bindings = tuple(
            (path, entry_identity(path.stat(follow_symlinks=False))) for path in paths
        )
        if entry_identity(os.fstat(descriptor)) != bindings[-1][1]:
            raise PathChangedError("checkpoint directory changed while initializing")
        return await _collect_pinned(
            plan=plan,
            options=options,
            runner=runner,
            model=model,
            baseline_run=baseline_run,
            subject_run=subject_run,
            directory_fd=descriptor,
            directory_bindings=bindings,
            on_stop=on_stop,
            **({"status": status} if status is not None else {}),
        )
