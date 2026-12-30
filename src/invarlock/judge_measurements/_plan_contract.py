"""Bind the judge plan and normalized requests to the two frozen runs."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from functools import cached_property
from typing import Any, cast

from invarlock.evaluation_comparison.comparison import _check_run
from invarlock.evaluation_record_contracts.contracts import digest as record_digest
from invarlock.evaluation_records.cases import _check_case_membership
from invarlock.evidence_pack_json import StrictJsonError, parse_json_bytes
from invarlock.judge_measurement_types import JudgeMeasurementPlan

from ._contract_support import (
    JUDGE_REQUEST_MAX_BYTES,
    PLAN_MAX_BYTES,
    JudgeMeasurementContractError,
    _bounded_canonical,
    _bounded_canonical_payload,
    _fail,
    _require_integer,
    _sha256,
    _text_sha256,
    _validate_schema,
    canonical_payload,
)

TRIAL_ID_SCHEME = "plan-case-side-repetition-sha256-v1"


def measurement_plan_digest(plan: JudgeMeasurementPlan) -> str:
    """Return the canonical SHA-256 digest of one validated plan value."""

    validate_measurement_plan(plan)
    return _sha256(canonical_payload(plan))


@dataclass(frozen=True)
class _PlanSnapshot:
    """Share a validated digest only within one operation on one owned plan."""

    value: JudgeMeasurementPlan

    @cached_property
    def sha256(self) -> str:
        return measurement_plan_digest(self.value)


def render_judge_request(
    plan: JudgeMeasurementPlan,
    *,
    input_text: object,
    answer_text: object,
    reference_text: object = None,
) -> bytes:
    """Render the closed normalized request used by the first judge profile."""

    if not isinstance(input_text, str) or not isinstance(answer_text, str):
        _fail("the text-frozen-answer profile requires string inputs and answers")
    prompt = plan["prompt"]
    reference_mode = prompt.get("reference_mode", "none")
    if reference_mode not in ("none", "per_case"):
        _fail("unsupported judge reference mode")
    if reference_mode == "per_case":
        if not isinstance(reference_text, str):
            _fail("per-case judging requires a string reference")
        _bounded_canonical(
            reference_text, JUDGE_REQUEST_MAX_BYTES, "per-case judge reference"
        )
    references = [
        {"id": item["id"], "text": item["text"]} for item in prompt["references"]
    ]

    content_bytes = len(prompt["system"].encode("utf-8"))

    def encode_content(value: object) -> str:
        nonlocal content_bytes
        encoded = _bounded_canonical_payload(
            value, JUDGE_REQUEST_MAX_BYTES, "normalized judge request"
        )
        content_bytes += len(encoded)
        if content_bytes > JUDGE_REQUEST_MAX_BYTES:
            _fail(
                f"normalized judge request exceeds the {JUDGE_REQUEST_MAX_BYTES}-byte limit"
            )
        return encoded.decode("utf-8")

    def user_content(
        input_value: str, answer_value: str, *, include_reference: bool = False
    ) -> str:
        return encode_content(
            {
                "answer": answer_value,
                "input": input_value,
                "instruction": prompt["template"],
                "references": references,
                "rubric": plan["rubric"]["text"],
                **({"reference": reference_text} if include_reference else {}),
            }
        )

    messages: list[dict[str, str]] = []
    if prompt["system"]:
        messages.append({"role": "system", "content": prompt["system"]})
    for demonstration in prompt["demonstrations"]:
        assistant = encode_content({"rating": demonstration["rating"]})
        messages.extend(
            (
                {
                    "role": "user",
                    "content": user_content(
                        demonstration["input"], demonstration["answer"]
                    ),
                },
                {
                    "role": "assistant",
                    "content": assistant,
                },
            )
        )
    messages.append(
        {
            "role": "user",
            "content": user_content(
                input_text,
                answer_text,
                include_reference=reference_mode == "per_case",
            ),
        }
    )
    return _bounded_canonical_payload(
        {
            "config": plan["judge"]["config"],
            "format": "invarlock/judge-request-v1",
            "messages": messages,
            "model": plan["judge"]["requested_model"],
            "model_role": "judge",
            "response_format": {
                "additional_properties": False,
                "rating_labels": [
                    rating["label"] for rating in plan["scale"]["ratings"]
                ],
                "required": ["rating"],
                "type": "json_object",
            },
            "tools": [],
        },
        JUDGE_REQUEST_MAX_BYTES,
        "normalized judge request",
    )


def render_runtime_prompt(
    plan: JudgeMeasurementPlan, normalized_request: bytes
) -> bytes:
    """Render one plan-bound direct-runtime prompt without tokenizer execution."""

    runtime_format = plan["prompt"].get("runtime_format", "canonical-json-v1")
    if runtime_format == "canonical-json-v1":
        return normalized_request
    if runtime_format != "chatml-v1":
        _fail("unsupported direct judge runtime prompt format")
    try:
        request = parse_json_bytes(
            normalized_request, label="normalized direct judge request"
        )
    except StrictJsonError as exc:
        raise JudgeMeasurementContractError(str(exc)) from exc
    if not isinstance(request, dict) or not isinstance(request.get("messages"), list):
        _fail("normalized direct judge request must contain messages")
    messages = request["messages"]
    if not messages or not isinstance(messages[-1], dict):
        _fail("normalized direct judge request must end with a user message")
    reserved = ("<|im_start|>", "<|im_end|>", "<|im_sep|>")
    rendered: list[str] = []
    for message in messages:
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            _fail("normalized direct judge messages have an unsupported shape")
        role = message["role"]
        content = message["content"]
        if (
            not isinstance(role, str)
            or role not in {"system", "user", "assistant"}
            or not isinstance(content, str)
        ):
            _fail("normalized direct judge messages require closed text roles")
        if any(marker in content for marker in reserved):
            _fail("direct judge prompt content contains a reserved ChatML delimiter")
        rendered.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if messages[-1]["role"] != "user":
        _fail("normalized direct judge request must end with a user message")
    rendered.append("<|im_start|>assistant\n")
    payload = "".join(rendered).encode("utf-8")
    if len(payload) > JUDGE_REQUEST_MAX_BYTES:
        _fail(f"direct judge prompt exceeds the {JUDGE_REQUEST_MAX_BYTES}-byte limit")
    return payload


def _precheck_plan_counts(raw: dict[str, Any]) -> None:
    sampling = raw.get("sampling")
    bindings = raw.get("answer_bindings")
    if isinstance(sampling, dict):
        cases = sampling.get("case_units")
        if isinstance(cases, list) and len(cases) > 10_000:
            _fail("judge measurement plan exceeds the case limit")
    if isinstance(bindings, list) and len(bindings) > 10_000:
        _fail("judge measurement plan exceeds the answer-binding limit")


def _validate_plan_prompt(plan: JudgeMeasurementPlan) -> None:
    rubric = plan["rubric"]
    if _text_sha256(rubric["text"]) != rubric["sha256"]:
        _fail("rubric digest does not match its UTF-8 text")

    prompt = plan["prompt"]
    reference_ids: set[str] = set()
    for reference in prompt["references"]:
        reference_id = reference["id"]
        if reference_id in reference_ids:
            _fail("prompt reference IDs must be unique")
        reference_ids.add(reference_id)
        if _text_sha256(reference["text"]) != reference["sha256"]:
            _fail(f"prompt reference {reference_id!r} digest does not match")

    rating_labels: set[str] = set()
    rating_values: set[Decimal] = set()
    for rating in plan["scale"]["ratings"]:
        label = rating["label"]
        numeric_value = Decimal(str(rating["value"]))
        if label in rating_labels:
            _fail("rating labels must be unique")
        if numeric_value in rating_values:
            _fail("rating numeric values must be unique")
        rating_labels.add(label)
        rating_values.add(numeric_value)
    for demonstration in prompt["demonstrations"]:
        if demonstration["rating"] not in rating_labels:
            _fail("every demonstration rating must exist in the declared scale")


def validate_measurement_plan(value: JudgeMeasurementPlan) -> None:
    """Validate the closed plan and all cross-field scheduling invariants."""

    raw = cast(dict[str, Any], value)
    _precheck_plan_counts(raw)
    _bounded_canonical(raw, PLAN_MAX_BYTES, "judge measurement plan")
    _validate_schema(raw, "plan")

    _validate_plan_prompt(value)

    judge = raw["judge"]
    identity = judge["model_identity"]
    if identity["kind"] == "hosted_api" and identity["weights_sha256"] is not None:
        _fail("hosted API judge identity must not claim a weights digest")
    if identity["kind"] == "local_weights" and identity["weights_sha256"] is None:
        _fail("local judge identity requires a weights digest")
    service_identity = judge.get("service_identity")
    if judge["provider"] == "openai_compatible":
        if service_identity is None:
            _fail("OpenAI-compatible judge plans require a service identity")
    elif service_identity is not None:
        _fail("service identity is only valid for OpenAI-compatible judge plans")
    runtime_format = raw["prompt"].get("runtime_format")
    if runtime_format is not None and judge["provider"] not in {
        "hf_transformers",
        "llama_cpp",
        "vllm_offline",
    }:
        _fail("runtime prompt format is only valid for direct runtime judge plans")

    cases = raw["sampling"]["case_units"]
    case_ids = {item["case_id"] for item in cases}
    if len(case_ids) != len(cases):
        _fail("sampling case IDs must be unique")
    binding_ids = {item["case_id"] for item in raw["answer_bindings"]}
    if len(binding_ids) != len(raw["answer_bindings"]):
        _fail("answer-binding case IDs must be unique")
    if case_ids != binding_ids:
        _fail("sampling and answer bindings must contain the same case IDs")

    schedule = raw["schedule"]
    for field in ("repetitions", "max_attempts", "expected_trials"):
        _require_integer(schedule[field], f"schedule {field}")
    config = judge["config"]
    _require_integer(config["max_output_tokens"], "judge max_output_tokens")
    if config["seed"] is not None:
        _require_integer(config["seed"], "judge seed")
    if schedule.get("trial_id_scheme") != TRIAL_ID_SCHEME:
        _fail("unsupported judge trial ID scheme")
    expected = len(case_ids) * 2 * schedule["repetitions"]
    if schedule["expected_trials"] != expected:
        _fail("expected_trials must equal cases × two sides × repetitions")
    if schedule["max_attempts"] > 1 and schedule["retry_on"] != ["transport_error"]:
        _fail("multiple attempts require transport_error as the sole retry condition")
    # Reject plans whose fixed prompt material already exceeds the request
    # envelope. Frozen case inputs and answers are checked when rendered.
    request = render_judge_request(
        value, input_text="", answer_text="", reference_text=""
    )
    render_runtime_prompt(value, request)


def _frozen_run_records(
    plan: dict[str, Any],
    baseline_run: dict[str, Any],
    subject_run: dict[str, Any],
) -> dict[str, dict[str, dict[str, Any]]]:
    try:
        for side, run in (("baseline", baseline_run), ("subject", subject_run)):
            _check_run(run)
            if record_digest(run) != plan[f"{side}_run_sha256"]:
                _fail(f"{side} run does not match the approved plan digest")
            _check_case_membership(run, plan["case_set_sha256"])
    except JudgeMeasurementContractError:
        raise
    except (TypeError, ValueError) as exc:
        raise JudgeMeasurementContractError(
            f"frozen answer run is invalid: {str(exc)[:240]}"
        ) from exc
    records = {
        "baseline": {row["id"]: row for row in baseline_run["records"]},
        "subject": {row["id"]: row for row in subject_run["records"]},
    }
    planned = {item["case_id"] for item in plan["answer_bindings"]}
    if any(set(side_records) != planned for side_records in records.values()):
        _fail("frozen run membership must exactly match the judging plan")
    from invarlock.evaluator_capture import verify_input_pair

    for case_id in planned:
        verify_input_pair(records["baseline"][case_id], records["subject"][case_id])
    return records


def _validate_frozen_answer_bindings(
    plan: JudgeMeasurementPlan,
    baseline_run: dict[str, Any],
    subject_run: dict[str, Any],
) -> None:
    plan_raw = cast(dict[str, Any], plan)
    records = _frozen_run_records(plan_raw, baseline_run, subject_run)
    for binding in plan_raw["answer_bindings"]:
        case_id = binding["case_id"]
        for side in ("baseline", "subject"):
            record = records[side][case_id]
            if record["error"] is not None:
                _fail(f"case {case_id!r} cannot grade a failed frozen answer")
            if not isinstance(record["input"], str) or not isinstance(
                record["output"], str
            ):
                _fail(
                    "the text-frozen-answer profile requires string inputs and answers"
                )
            answer_key = f"{side}_answer_sha256"
            if binding[answer_key] != _text_sha256(record["output"]):
                _fail(f"case {case_id!r} does not bind the frozen {side} answer")
            request = render_judge_request(
                plan,
                input_text=record["input"],
                answer_text=record["output"],
                reference_text=record["expected"],
            )
            request_key = f"{side}_request_sha256"
            if binding[request_key] != _sha256(request):
                _fail(f"case {case_id!r} request binding does not match frozen inputs")
    return None
