"""Validate Inspect options and prepare frozen requests without selecting a model."""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.metadata
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, cast

from invarlock.evidence_pack_json import parse_json_bytes, read_regular_file_bytes
from invarlock.judge_measurement_types import JudgeMeasurementPlan
from invarlock.judge_measurements._inspect_contract import (
    _validate_inspect_grader,
    _validate_inspect_plan_collection_identity,
)
from invarlock.judge_measurements.contracts import (
    JUDGE_REQUEST_MAX_BYTES,
    JudgeMeasurementContractError,
    canonical_payload,
    measurement_plan_digest,
    render_judge_request,
)

INSPECT_VERSION = "0.3.263"
REPLAY_INSPECT_VERSIONS = {"0.3.254", INSPECT_VERSION}
EXPORT_PROFILE = "inspect-text-frozen-answer-v1"


class InspectJudgeError(ValueError):
    """Collection configuration or exported material is unsupported."""


def read_collection_input(path: Path, *, maximum: int) -> dict[str, Any]:
    """Read one bounded plan, collection configuration or frozen run."""
    label = str(path)
    payload = read_regular_file_bytes(path, label=label, max_bytes=maximum)
    value = parse_json_bytes(payload, label=label)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise InspectJudgeError(message)


def _object(value: Any, required: set[str], label: str) -> dict[str, Any]:
    _require(
        isinstance(value, dict) and set(value) == required, f"invalid {label} fields"
    )
    return cast(dict[str, Any], value)


def _int(value: Any, low: int, high: int, label: str) -> None:
    _require(type(value) is int and low <= value <= high, f"invalid {label}")


def _text(value: Any, maximum: int, label: str) -> None:
    _require(isinstance(value, str) and 0 < len(value) <= maximum, f"invalid {label}")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


@dataclass(frozen=True)
class CollectionOptions:
    """Explicit resource reservations; none of these values inherit SDK defaults."""

    grader: str
    inspect_version: str
    profile: str
    epochs: int
    log_model_api: bool
    log_samples: bool
    sdk_max_retries: int
    tools: bool
    concurrency: int
    requests_per_minute: int
    request_timeout_seconds: int
    max_calls: int
    max_input_tokens: int
    max_output_tokens: int
    max_cost_microusd: int
    input_tokens_per_call: int
    cost_microusd_per_call: int

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> CollectionOptions:
        _require(isinstance(value, dict), "collection options must be an object")
        _text(value.get("grader"), 256, "explicit grader")
        _object(value, {field.name for field in fields(cls)}, "collection options")
        result = cls(**value)
        result.validate()
        return result

    def validate(self) -> None:
        _text(self.grader, 256, "explicit grader")
        try:
            _validate_inspect_grader(self.grader)
        except JudgeMeasurementContractError as exc:
            raise InspectJudgeError(str(exc)) from exc
        _require(
            isinstance(self.inspect_version, str)
            and self.inspect_version in REPLAY_INSPECT_VERSIONS,
            "unsupported Inspect version",
        )
        _require(self.profile == EXPORT_PROFILE, "unsupported Inspect profile")
        _require(
            type(self.epochs) is int and self.epochs == 1, "only epoch one is supported"
        )
        _require(
            self.log_model_api is True and self.log_samples is True,
            "complete API and sample logging is required",
        )
        _require(
            type(self.sdk_max_retries) is int and self.sdk_max_retries == 0,
            "SDK retries must be disabled",
        )
        _require(self.tools is False, "tools are unsupported")
        for name, maximum in (
            ("concurrency", 32),
            ("requests_per_minute", 10000),
            ("request_timeout_seconds", 3600),
            ("max_calls", 600000),
            ("max_input_tokens", 10**12),
            ("max_output_tokens", 10**12),
            ("max_cost_microusd", 10**12),
            ("input_tokens_per_call", 1048576),
            ("cost_microusd_per_call", 10**9),
        ):
            _int(getattr(self, name), 1, maximum, name)


def _check_options(plan: JudgeMeasurementPlan, options: CollectionOptions) -> str:
    digest = measurement_plan_digest(plan)
    options.validate()
    try:
        _validate_inspect_plan_collection_identity(
            plan,
            grader=options.grader,
            inspect_version=options.inspect_version,
        )
    except JudgeMeasurementContractError as exc:
        raise InspectJudgeError(str(exc)) from exc
    return digest


def render_request(
    plan: JudgeMeasurementPlan,
    *,
    input_text: str,
    answer: str,
    reference_text: object = None,
) -> dict[str, Any]:
    """Return the core normalized request with data isolated in JSON fields.

    Templates are literal instructions, never executable formatting expressions.
    JSON field separation does not establish prompt injection immunity.
    """
    measurement_plan_digest(plan)
    return _render_request(
        plan, input_text=input_text, answer=answer, reference_text=reference_text
    )


def _render_request(
    plan: JudgeMeasurementPlan,
    *,
    input_text: str,
    answer: str,
    reference_text: object = None,
) -> dict[str, Any]:
    """Render after the caller has validated the plan once."""
    _require(
        isinstance(input_text, str)
        and len(input_text.encode("utf-8")) <= JUDGE_REQUEST_MAX_BYTES,
        "input must be bounded text",
    )
    _require(
        isinstance(answer, str)
        and len(answer.encode("utf-8")) <= JUDGE_REQUEST_MAX_BYTES,
        "answer must be bounded text",
    )
    content = render_judge_request(
        plan, input_text=input_text, answer_text=answer, reference_text=reference_text
    )
    _require(
        len(content) <= JUDGE_REQUEST_MAX_BYTES,
        "rendered request exceeds byte allowance",
    )
    return cast(
        dict[str, Any], parse_json_bytes(content, label="normalized judge request")
    )


def bind_requests(
    plan: JudgeMeasurementPlan, frozen_inputs: dict[str, dict[str, str]]
) -> JudgeMeasurementPlan:
    """Return a plan with exact rendered-request pins for independent approval.

    This preparation helper changes the plan digest. Its return value must be
    approved before collection; it does not mutate an already approved design.
    """
    result = copy.deepcopy(plan)
    _require(isinstance(frozen_inputs, dict), "frozen inputs must be an object")
    _require(
        set(frozen_inputs)
        == {binding["case_id"] for binding in result["answer_bindings"]},
        "frozen input membership differs from plan",
    )
    measurement_plan_digest(result)
    for binding in cast(dict[str, Any], result)["answer_bindings"]:
        for side in ("baseline", "subject"):
            binding[f"{side}_request_sha256"] = "0" * 64
    for binding in cast(dict[str, Any], result)["answer_bindings"]:
        row = _object(
            frozen_inputs[binding["case_id"]],
            {"input", "baseline", "subject"}
            | (
                {"expected"}
                if result["prompt"].get("reference_mode") == "per_case"
                else set()
            ),
            "frozen input",
        )
        for side in ("baseline", "subject"):
            _require(
                isinstance(row[side], str)
                and _sha(row[side].encode()) == binding[f"{side}_answer_sha256"],
                "frozen answer digest mismatch",
            )
            request = _render_request(
                result,
                input_text=row["input"],
                answer=row[side],
                reference_text=row.get("expected"),
            )
            binding[f"{side}_request_sha256"] = _sha(canonical_payload(request))
    measurement_plan_digest(result)
    return result


def _expected_event_config(
    config: Mapping[str, Any], options: CollectionOptions
) -> dict[str, Any]:
    """Translate approved request settings into Inspect event fields."""
    return {
        "temperature": float(config["temperature"]),
        "top_p": float(config["top_p"]),
        "max_tokens": config["max_output_tokens"],
        "seed": config["seed"],
        "reasoning_effort": config["reasoning_effort"],
        "max_retries": 0,
        "timeout": options.request_timeout_seconds,
        "attempt_timeout": options.request_timeout_seconds,
        "max_connections": options.concurrency,
        "adaptive_connections": False,
        "num_choices": 1,
        "internal_tools": False,
        "parallel_tool_calls": False,
        "reasoning_summary": "none",
        "reasoning_history": "none",
        "cache": False,
        "batch": False,
    }


def prepare_inspect_config(
    plan: JudgeMeasurementPlan, options: CollectionOptions
) -> Any:
    """Construct the pinned SDK's GenerateConfig; never select or call a model."""
    _check_options(plan, options)
    _require(
        options.inspect_version == INSPECT_VERSION,
        "live collection requires current Inspect version",
    )
    try:
        version = importlib.metadata.version("inspect-ai")
    except importlib.metadata.PackageNotFoundError as exc:
        raise InspectJudgeError(
            'install "invarlock[judge]" to construct SDK configuration'
        ) from exc
    _require(version == INSPECT_VERSION, "unsupported installed Inspect version")
    module = importlib.import_module("inspect_ai.model")
    return module.GenerateConfig(
        **_expected_event_config(plan["judge"]["config"], options)
    )


def _frozen_inputs(
    plan: JudgeMeasurementPlan,
    baseline_run: dict[str, Any],
    subject_run: dict[str, Any],
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, Any]]]:
    """Bind both text runs and optional references before reading exported samples."""
    _require(
        isinstance(baseline_run, dict) and isinstance(subject_run, dict),
        "import requires both frozen runs",
    )
    frozen_inputs: dict[str, dict[str, str]] = {}
    for side, run in (("baseline", baseline_run), ("subject", subject_run)):
        _require(isinstance(run.get("records"), list), "frozen run requires records")
        seen: set[str] = set()
        for record in run["records"]:
            _require(
                isinstance(record, dict) and isinstance(record.get("id"), str),
                "invalid frozen record",
            )
            case_id = record["id"]
            _require(case_id not in seen, "duplicate frozen case")
            seen.add(case_id)
            _require(
                isinstance(record.get("input"), str)
                and isinstance(record.get("output"), str)
                and record.get("error") is None,
                "frozen records require successful text answers",
            )
            row = frozen_inputs.setdefault(case_id, {"input": record["input"]})
            _require(row["input"] == record["input"], "frozen paired inputs differ")
            row[side] = record["output"]
            if plan["prompt"].get("reference_mode") == "per_case":
                expected = record.get("expected")
                _require(
                    isinstance(expected, str),
                    "per-case judging requires a string reference",
                )
                _require(
                    "expected" not in row or row["expected"] == expected,
                    "frozen paired references differ",
                )
                row["expected"] = expected
    bindings = {
        item["case_id"]: cast(dict[str, Any], item) for item in plan["answer_bindings"]
    }
    _require(
        set(frozen_inputs) == set(bindings), "frozen input membership differs from plan"
    )
    for case_id, row in frozen_inputs.items():
        _object(
            row,
            {"input", "baseline", "subject"}
            | (
                {"expected"}
                if plan["prompt"].get("reference_mode") == "per_case"
                else set()
            ),
            "frozen input",
        )
        for side in ("baseline", "subject"):
            _require(
                isinstance(row[side], str)
                and _sha(row[side].encode())
                == bindings[case_id][f"{side}_answer_sha256"],
                "frozen answer digest mismatch",
            )
    return frozen_inputs, bindings
