"""Bounded presentation of retained judge evidence without recipient acceptance."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast
from xml.etree.ElementTree import Element, SubElement, tostring

from invarlock.evaluation_records.io import run_digest
from invarlock.evidence_pack_json import parse_json_bytes
from invarlock.evidence_reporting import EvidenceReportError, EvidenceReportV2
from invarlock.judge_measurements.contracts import canonical_payload
from invarlock.report_data import bind_report
from invarlock.report_presentation import (
    ReportView,
    decision_label,
    number,
    render_html,
    render_markdown,
    xml_text,
)
from invarlock.report_publication import (
    _publish_report_view,
    _requested_report_outputs,
    validate_report_destinations,
)

from ._report_metrics import _baseline_mean, _count_label, _judge_metric
from ._report_metrics import _policy_checks as _policy_checks
from ._report_sources import (
    TEXT_DETAIL_LIMIT,
    _captured_comparison,
    _Comparison,
    _native_comparison,
)
from ._report_sources import _captured_record_context as _captured_record_context

_REPORT_FORMAT = "invarlock/judge-evidence-report-v1"

CASE_DETAIL_LIMIT = 50


@dataclass(frozen=True)
class JudgeEvidenceReport(EvidenceReportV2):
    facts: dict[str, Any] = field(default_factory=dict)

    def as_json(self) -> str:
        return canonical_payload(
            {
                "format_version": _REPORT_FORMAT,
                "kind": "judge",
                "ok": not self.errors,
                "evidence_digest": self.pack_manifest_digest,
                "requested_outputs": self.requested_outputs,
                "written_outputs": self.written_outputs,
                "errors": list(self.errors),
                **self.facts,
            }
        ).decode()


def is_judge_evidence(path: Path) -> bool:
    """Recognize the additive envelope filename without falling back on errors."""
    candidate = Path(path) / "envelope.json"
    return candidate.exists() or candidate.is_symlink()


def _snapshot(path: Path) -> tuple[Any, dict[str, dict[str, Any]]]:
    from invarlock.judge_measurements.evidence import (
        object_sha256,
        read_object,
        replay_judge_evidence,
    )

    publication = replay_judge_evidence(path)
    artifacts: dict[str, dict[str, Any]] = {}
    retained = [
        ("plan", "plan_sha256"),
        ("measurements", "measurements_sha256"),
        ("analysis_policy", "analysis_policy_sha256"),
        ("baseline_run", "baseline_run_sha256"),
        ("subject_run", "subject_run_sha256"),
    ]
    if "native_capture_sha256" in publication.envelope["bindings"]:
        retained.append(("native_capture", "native_capture_sha256"))
    for name, digest_field in retained:
        value = read_object(Path(path) / f"{name}.json")
        digest = run_digest(value) if name.endswith("_run") else object_sha256(value)
        if (
            digest
            != cast(dict[str, str], publication.envelope["bindings"])[digest_field]
        ):
            raise EvidenceReportError(
                "judge evidence changed between replay and rendering"
            )
        artifacts[name] = value
    return publication, artifacts


def _selected_case_ids(
    requested: tuple[str, ...], available: tuple[str, ...]
) -> tuple[str, ...]:
    if len(requested) > CASE_DETAIL_LIMIT:
        raise EvidenceReportError(
            f"at most {CASE_DETAIL_LIMIT} --case-id values may be requested"
        )
    if len(set(requested)) != len(requested):
        raise EvidenceReportError("--case-id values must be unique")
    missing = sorted(set(requested) - set(available))
    if missing:
        preview = ", ".join(repr(value) for value in missing[:5])
        suffix = "" if len(missing) <= 5 else f" and {len(missing) - 5} more"
        raise EvidenceReportError(
            f"requested case IDs are not in the judge plan: {preview}{suffix}"
        )
    return requested or available[:CASE_DETAIL_LIMIT]


def _case_details(
    artifacts: dict[str, dict[str, Any]],
    selected: tuple[str, ...],
    *,
    per_case_references: bool,
) -> tuple[tuple[str, dict[str, Any]], ...]:
    baseline_rows = {row["id"]: row for row in artifacts["baseline_run"]["records"]}
    subject_rows = {row["id"]: row for row in artifacts["subject_run"]["records"]}
    trials_by_case: dict[str, list[dict[str, Any]]] = {
        case_id: [] for case_id in selected
    }
    for trial in artifacts["measurements"]["trials"]:
        if trial["case_id"] in trials_by_case:
            trials_by_case[trial["case_id"]].append(
                {
                    "side": trial["side"],
                    "repetition": trial["repetition"],
                    "status": trial["status"],
                    "parse": trial["parse"],
                    "attempts": [
                        {
                            "status": attempt["status"],
                            "resolved_model": attempt["resolved_model"],
                            "response_excerpt": attempt["response"]["text"][
                                :TEXT_DETAIL_LIMIT
                            ]
                            if attempt["response"] is not None
                            else None,
                            "error": attempt["error"],
                        }
                        for attempt in trial["attempts"]
                    ],
                }
            )
    details = []
    for case_id in selected:
        baseline = baseline_rows[case_id]
        detail = {
            "input_excerpt": str(baseline["input"])[:TEXT_DETAIL_LIMIT],
            "baseline_answer_excerpt": str(baseline["output"])[:TEXT_DETAIL_LIMIT],
            "subject_answer_excerpt": str(subject_rows[case_id]["output"])[
                :TEXT_DETAIL_LIMIT
            ],
            "trials": trials_by_case[case_id],
        }
        if per_case_references:
            detail["reference_excerpt"] = baseline["expected"][:TEXT_DETAIL_LIMIT]
        details.append((case_id, detail))
    return tuple(details)


def _judge_service(measurements: dict[str, Any]) -> dict[str, str] | None:
    if measurements["source_profile"] != "retained-openai-compatible-judge-v1":
        return None
    # Replay has already checked every source against the same collection.
    source = parse_json_bytes(
        measurements["sources"][0]["content"].encode("utf-8"),
        label="retained judge service",
    )
    collection = source["collection"]
    return {
        "service": collection["service"],
        "base_url": collection["base_url"],
        "endpoint_sha256": source["service_identity"]["endpoint_sha256"],
        "model_identity_basis": "service_assertion",
        "response_format": collection.get("response_format", "json_object"),
    }


def _judge_context(
    plan: dict[str, Any],
    scheduled_cases: int,
    resolved_models: list[str],
    service: dict[str, str] | None,
    *,
    local: bool,
) -> tuple[tuple[str, str], ...]:
    rows: list[tuple[str, str]] = []
    if service is not None:
        service_names = {
            "vllm": "vLLM",
            "ollama": "Ollama",
            "lm_studio": "LM Studio",
            "openai_compatible": "OpenAI-compatible service",
        }
        rows.extend(
            (
                ("Judge service", service_names[service["service"]]),
                ("Judge endpoint", service["base_url"]),
                (
                    "Judge response format",
                    "JSON schema"
                    if service["response_format"] == "json_schema"
                    else "JSON object",
                ),
            )
        )
    elif local:
        rows.append(
            (
                "Judge prompt format",
                "ChatML"
                if plan["prompt"].get("runtime_format") == "chatml-v1"
                else "Canonical JSON",
            )
        )
    if plan["prompt"].get("reference_mode") == "per_case":
        rows.append(
            (
                "Per-case references",
                "Enabled; each judge request includes its case reference separately from the model input.",
            )
        )
    return (
        *rows,
        (
            "Judge provider",
            {
                "hf_transformers": "Hugging Face Transformers",
                "llama_cpp": "llama.cpp",
                "openai_compatible": "OpenAI-compatible service",
                "openai": "OpenAI",
                "anthropic": "Anthropic",
                "google": "Google",
                "openrouter": "OpenRouter",
            }.get(plan["judge"]["provider"], plan["judge"]["provider"]),
        ),
        ("Requested judge", plan["judge"]["requested_model"]),
        ("Resolved judges", ", ".join(resolved_models) or "Unavailable"),
        (
            "Reasoning effort",
            plan["judge"]["config"]["reasoning_effort"] or "Not configured",
        ),
        ("Rubric", plan["rubric"]["text"][:TEXT_DETAIL_LIMIT]),
        ("Judge prompt", plan["prompt"]["template"][:TEXT_DETAIL_LIMIT]),
        ("Prompt demonstrations", str(len(plan["prompt"]["demonstrations"]))),
        ("Prompt references", str(len(plan["prompt"]["references"]))),
        (
            "Scale",
            ", ".join(
                f"{rating['label']} = {rating['value']}"
                for rating in plan["scale"]["ratings"]
            ),
        ),
        ("Coverage", _count_label(scheduled_cases, "case")),
    )


def _report_assurance(
    comparison: _Comparison, decision: str, *, local: bool, hosted: bool, signed: bool
) -> tuple[tuple[str, str], ...]:
    rows = [comparison.assurance]
    if local:
        rows.append(
            (
                "Judge execution evidence",
                "Local artifact, runtime receipt, prompts and responses replayed offline. This does not rerun the judge or establish rating correctness.",
            )
        )
    elif hosted:
        rows.append(
            (
                "Judge service evidence",
                "The configured endpoint, model labels, requests and responses are retained. Model labels are service assertions; the judge's model files and execution environment are not authenticated. Offline verification does not call the service again.",
            )
        )
    return (
        *rows,
        (
            "Authentication",
            "Signature present; recipient signer authorization has not been performed."
            if signed
            else "Unsigned evidence; no signer authentication.",
        ),
        (
            "Measurement and analysis replay",
            "Completed offline against the retained plan and source records.",
        ),
        ("Policy result", decision_label(decision)),
        ("Recipient acceptance", "Not performed by report."),
    )


def _report_identity(
    comparison: _Comparison,
    envelope: dict[str, Any],
    plan: dict[str, Any],
    service: dict[str, str] | None,
    *,
    local: bool,
) -> tuple[tuple[str, str], ...]:
    rows = list(comparison.identity)
    if service is not None:
        rows.append(("Judge endpoint digest", service["endpoint_sha256"]))
    elif local:
        rows.append(
            (
                "Judge artifact identity",
                plan["judge"]["model_identity"]["weights_sha256"],
            )
        )
    rows.extend(
        (side.title() + " artifact", run["artifact_digest"])
        for side, run in comparison.sides.items()
        if run["artifact_digest"] is not None
    )
    signer = envelope["signer"]
    return (
        *rows,
        ("Plan", envelope["bindings"]["plan_sha256"]),
        ("Intended subject", envelope["intended_subject"]),
        (
            "Signer",
            signer["identity"] if signer is not None else "Unsigned",
        ),
        (
            "Signer key",
            signer["public_key_sha256"] if signer is not None else "Unavailable",
        ),
    )


def _next_steps(decision: str, *, signed: bool) -> tuple[str, ...]:
    steps = []
    if not signed:
        steps.append(
            "For recipient verification, republish the same retained inputs to a new evidence destination with evaluate --signing-key and the declared signer identity. Do not modify this evidence bundle."
        )
    if decision == "regression":
        steps.append(
            "Inspect the unmet bounds and retained answers with report --case-id before changing the model or prompt."
        )
    elif decision == "insufficient_evidence":
        steps.append(
            "Inspect schedule completeness, independent-unit count, interval-width checks and unresolved decision bounds. Preserve this result; declare any new collection before measuring again."
        )
    if signed:
        steps.append(
            "Use verify with an independently maintained judge recipient policy before relying on this result."
        )
    return tuple(steps)


def _judge_facts(
    plan: dict[str, Any], measurements: dict[str, Any], *, local: bool
) -> dict[str, Any]:
    prompt = plan["prompt"]
    prompt_facts: dict[str, Any] = {}
    if prompt.get("reference_mode") == "per_case":
        prompt_facts["reference_mode"] = "per_case"
    if local:
        prompt_facts["runtime_format"] = prompt.get(
            "runtime_format", "canonical-json-v1"
        )
    prompt_facts.update(
        {
            "system_excerpt": prompt["system"][:TEXT_DETAIL_LIMIT],
            "template_excerpt": prompt["template"][:TEXT_DETAIL_LIMIT],
            "demonstrations": len(prompt["demonstrations"]),
            "references": [
                {"id": item["id"], "sha256": item["sha256"]}
                for item in prompt["references"]
            ],
        }
    )
    resolved_models = sorted(
        {
            attempt["resolved_model"]
            for trial in measurements["trials"]
            for attempt in trial["attempts"]
            if attempt["resolved_model"] is not None
        }
    )
    return {
        "judge": plan["judge"],
        "prompt": prompt_facts,
        "resolved_models": resolved_models,
        "rubric": {
            "sha256": plan["rubric"]["sha256"],
            "excerpt": plan["rubric"]["text"][:TEXT_DETAIL_LIMIT],
        },
        "scale": plan["scale"],
    }


def _assurance_facts(
    envelope: dict[str, Any], decision: str, role: str
) -> dict[str, Any]:
    signed = envelope["signature"] is not None
    signer = envelope["signer"]
    return {
        "authentication": "signature_present_not_recipient_authorized"
        if signed
        else "unsigned",
        "replay": "completed_without_recipient_authorization",
        "policy_decision": decision,
        "decision_role": role,
        "recipient_acceptance": "not_performed",
        "signer_identity": signer["identity"] if signer is not None else None,
        "signer_public_key_sha256": signer["public_key_sha256"]
        if signer is not None
        else None,
    }


def _view(
    publication: Any,
    artifacts: dict[str, dict[str, Any]],
    *,
    case_ids: tuple[str, ...] = (),
) -> tuple[ReportView, dict[str, Any]]:
    plan = artifacts["plan"]
    per_case_references = plan["prompt"].get("reference_mode") == "per_case"
    policy = artifacts["analysis_policy"]
    analysis = publication.analysis_result.to_dict()
    effect = analysis["effect_interval"]
    subject = analysis["subject_interval"]
    counts = analysis["counts"]
    measurements = artifacts["measurements"]
    envelope = publication.envelope
    signed = envelope["signature"] is not None
    local = measurements["source_profile"] == "retained-runtime-provider-judge-v1"
    baseline_mean = _baseline_mean(plan, measurements) if subject is not None else None
    metric = _judge_metric(analysis, policy, baseline_mean)

    available_case_ids = tuple(
        sorted(item["case_id"] for item in plan["sampling"]["case_units"])
    )
    selected_case_ids = _selected_case_ids(case_ids, available_case_ids)
    details = _case_details(
        artifacts, selected_case_ids, per_case_references=per_case_references
    )
    service = _judge_service(measurements)
    runs = {side: artifacts[f"{side}_run"] for side in ("baseline", "subject")}
    native = artifacts.get("native_capture")
    comparison = (
        _native_comparison(
            runs,
            native["normalized_request"],
            envelope["bindings"]["native_capture_sha256"],
        )
        if native is not None
        else _captured_comparison(runs)
    )

    facts: dict[str, Any] = {
        "assurance": _assurance_facts(
            envelope, analysis["decision"], policy["decision_role"]
        ),
        **{
            side: info.get("model_id", info["run_id"])
            for side, info in comparison.sides.items()
        },
        "comparison": comparison.sides,
        **_judge_facts(plan, measurements, local=local),
        "analysis": analysis,
        "descriptive_means": {
            "baseline": baseline_mean,
            "subject": subject["mean"] if subject is not None else None,
            "change": effect["mean"] if effect is not None else None,
            "weighting": "equal_independent_units",
        },
        "detail_limits": {
            "shown_cases": len(details),
            "total_cases": len(available_case_ids),
            "text_excerpt_characters": TEXT_DETAIL_LIMIT,
            "selection": "requested" if case_ids else "first_by_case_id",
            "case_ids": list(selected_case_ids),
        },
    }
    if service is not None:
        facts["judge_service"] = service
    if per_case_references:
        facts["per_case_references"] = [
            {"case_id": case_id, "reference_excerpt": detail["reference_excerpt"]}
            for case_id, detail in details
        ]
    facts.update(comparison.technical)

    from invarlock.report_insights import judge_review
    from invarlock.report_outputs import compare_outputs
    from invarlock.report_resources import measured_resources

    resources = measured_resources(runs["baseline"], runs["subject"], explain_gaps=True)
    subjects = {r["id"]: r["output"] for r in runs["subject"]["records"]}
    cases, guidance = judge_review(
        plan,
        policy,
        analysis,
        measurements["trials"],
        {r["id"]: r.get("metadata", {}) for r in runs["baseline"]["records"]},
        outputs=compare_outputs(
            {
                r["id"]: (r["output"], subjects[r["id"]])
                for r in runs["baseline"]["records"]
            }
        ),
        resources=resources,
    )
    metric = replace(metric, cases=cases, guidance=guidance)
    unit_label = (
        "independent unit" if counts["complete_units"] == 1 else "independent units"
    )
    view = ReportView(
        unsigned=not signed,
        resources=resources,
        title="InvarLock bounded judge report"
        if metric.required
        else "InvarLock advisory judge report",
        family="Bounded judge measurement evidence"
        if metric.required
        else "Advisory judge measurement evidence",
        decision=analysis["decision"],
        decision_scope=(
            "Required judge comparison. A pass covers only the recorded judge requirements."
            if metric.required
            else "Advisory judge result. It cannot satisfy a required release check."
        ),
        summary=metric.display_explanation
        + (
            f" Across {counts['complete_units']:,} complete {unit_label}, the candidate's mean rubric score was {metric.candidate.removesuffix(' score')}, "
            f"compared with {metric.baseline.removesuffix(' score')} for the baseline, "
            f"a change of {number(float(effect['mean']), signed=True)} score points."
            if effect is not None and subject is not None and baseline_mean is not None
            else " Mean scores and a paired effect are unavailable for the incomplete schedule."
        ),
        metrics=(metric,),
        assurance=_report_assurance(
            comparison,
            metric.decision,
            local=local,
            hosted=service is not None,
            signed=signed,
        ),
        subjects=comparison.subjects,
        context=comparison.context
        + _judge_context(
            plan,
            counts["scheduled_cases"],
            facts["resolved_models"],
            service,
            local=local,
        ),
        identity=_report_identity(comparison, envelope, plan, service, local=local),
        next_steps=_next_steps(metric.decision, signed=signed),
        limitations=(
            analysis["estimand"],
            (
                f"Details show the {len(selected_case_ids)} requested cases and at most {TEXT_DETAIL_LIMIT} characters per text excerpt; complete data remains in evidence."
                if case_ids
                else f"Details show the first {len(selected_case_ids)} cases by case ID and at most {TEXT_DETAIL_LIMIT} characters per text excerpt; use report --case-id to select any retained case."
            ),
            (
                "Native runtime provenance binds the captured model answers. Judge measurements do not establish immunity to prompt injection."
                if native is not None
                else "A retained judgment does not establish model execution or immunity to prompt injection."
            ),
            "Verification replays retained measurements offline; it does not remeasure the evaluated service or independently establish that every judge rating is correct.",
        ),
        details=details + comparison.details,
        technical={
            **comparison.technical,
            "method": analysis["method"],
            "assumptions": analysis["assumptions"],
            "policy": policy,
            "effect_interval": effect,
            "subject_interval": subject,
        },
    )
    return view, facts


def _render_junit(view: ReportView, *, required: bool) -> bytes:
    suite = Element(
        "testsuite",
        name="InvarLock bounded judge policy",
        tests="1",
        failures=str(int(required and view.decision == "regression")),
        errors=str(int(required and view.decision == "insufficient_evidence")),
        skipped=str(int(not required)),
    )
    properties = SubElement(suite, "properties")
    SubElement(
        properties,
        "property",
        name="decision_role",
        value="required" if required else "advisory",
    )
    SubElement(properties, "property", name="policy_decision", value=view.decision)
    case = SubElement(
        suite,
        "testcase",
        name=xml_text(view.metrics[0].name),
        classname="bounded-judge-fixed-benchmark-v1",
    )
    if not required:
        SubElement(
            case,
            "skipped",
            message=f"Advisory metric: {view.decision}; required decisions are not gated.",
        )
    elif view.decision != "pass":
        SubElement(
            case,
            "failure" if view.decision == "regression" else "error",
            message=xml_text(view.metrics[0].explanation),
        )
    SubElement(
        case, "system-out"
    ).text = "Offline replay completed. Recipient signer authorization and acceptance were not performed."
    return cast(bytes, tostring(suite, encoding="utf-8", xml_declaration=True))


def render_judge_evidence(
    evidence: Path,
    *,
    html_path: Path | None = None,
    markdown_path: Path | None = None,
    junit_path: Path | None = None,
    insights_path: Path | None = None,
    explain: bool = False,
    case_ids: tuple[str, ...] = (),
) -> JudgeEvidenceReport:
    from invarlock.judge_measurements.evidence import object_sha256

    requested = _requested_report_outputs(
        html=html_path, markdown=markdown_path, junit=junit_path, insights=insights_path
    )
    try:
        validate_report_destinations(requested, evidence=evidence)
        publication, artifacts = _snapshot(evidence)
        view, facts = _view(publication, artifacts, case_ids=case_ids)
        digest = object_sha256(publication.envelope)
        view = bind_report(view, digest, case_ids)
        text = render_markdown(view, include_details=explain)
        required = facts["assurance"]["decision_role"] == "required"
        written = _publish_report_view(
            requested,
            evidence=evidence,
            view=view,
            text=text,
            html=render_html,
            junit=lambda: _render_junit(view, required=required),
        )
        return JudgeEvidenceReport(
            text=text,
            _terminal_view=view,
            kind="judge",
            pack_manifest_digest=digest,
            requested_outputs=requested,
            written_outputs=written,
            facts=facts,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise EvidenceReportError._from_render_failure(
            exc,
            format_version=_REPORT_FORMAT,
            kind="judge",
            requested=requested,
        ) from exc
