"""Bounded presentation of retained judge evidence without recipient acceptance."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any, cast
from xml.etree.ElementTree import Element, SubElement, tostring

from invarlock.engine import run_digest
from invarlock.evaluation_record_contracts.contracts import digest as record_digest
from invarlock.evidence_pack_json import parse_json_bytes
from invarlock.evidence_reporting import EvidenceReportError, EvidenceReportV2
from invarlock.judge_measurements.contracts import canonical_payload
from invarlock.record_reporting import (
    _captured_context,
    _captured_identities,
    _configuration_preview,
    _short_context,
)
from invarlock.report_data import bind_report, export_insights
from invarlock.report_presentation import (
    CheckView,
    IntervalView,
    MetricView,
    ReportView,
    ScoreView,
    decision_label,
    number,
    render_html,
    render_markdown,
    xml_text,
)
from invarlock.report_publication import (
    ReportPublicationError,
    publish_report_outputs,
    validate_report_destinations,
)

CASE_DETAIL_LIMIT = 50
TEXT_DETAIL_LIMIT = 2000


def _count_label(value: int, singular: str) -> str:
    suffix = "" if value == 1 else "s"
    return f"{value} {singular}{suffix}"


@dataclass(frozen=True)
class JudgeEvidenceReport(EvidenceReportV2):
    facts: dict[str, Any] = field(default_factory=dict)

    def as_json(self) -> str:
        return canonical_payload(
            {
                "format_version": "invarlock/judge-evidence-report-v1",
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


def _baseline_mean(plan: dict[str, Any], measurements: dict[str, Any]) -> str:
    """Describe a complete replay with the same equal-unit weighting as analysis."""
    case_units = {
        case["case_id"]: case["unit_id"] for case in plan["sampling"]["case_units"]
    }
    case_scores: dict[str, list[Fraction]] = {case_id: [] for case_id in case_units}
    for trial in measurements["trials"]:
        if trial["side"] == "baseline":
            case_scores[trial["case_id"]].append(Fraction(trial["parse"]["value"]))
    unit_scores: dict[str, list[Fraction]] = {}
    for case_id, scores in case_scores.items():
        unit_scores.setdefault(case_units[case_id], []).append(
            sum(scores, Fraction()) / len(scores)
        )
    mean = sum(
        (sum(scores, Fraction()) / len(scores) for scores in unit_scores.values()),
        Fraction(),
    ) / len(unit_scores)
    # Display-only rounding is independent of the caller's Decimal context.
    with localcontext(Context(prec=100, rounding=ROUND_HALF_EVEN)):
        return str(
            (Decimal(mean.numerator) / Decimal(mean.denominator)).quantize(
                Decimal("0.000000000000001")
            )
        )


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


def _captured_record_context(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize source settings and projection identities without source prompts."""
    settings: dict[str, Any] = {}
    settings_count = 0
    projections: dict[str, dict[str, str]] = {}
    projection_count = 0
    for record in records:
        context = record.get("context")
        if not isinstance(context, dict):
            continue
        if "settings" in context:
            settings_count += 1
            identity = record_digest(context["settings"])
            if identity not in settings:
                settings[identity] = context["settings"]
        projection = context.get("input_projection")
        if isinstance(projection, dict):
            projection_count += 1
            identity = projection["configuration_digest"]
            projections[identity] = {
                "configuration_digest": identity,
                "kind": projection["configuration"]["kind"],
                "pointer": _short_context(projection["configuration"]["pointer"]),
            }
    result: dict[str, Any] = {}
    if settings_count:
        result["settings"] = {
            "status": "common"
            if len(settings) == 1 and settings_count == len(records)
            else "mixed_or_incomplete",
            "present_records": settings_count,
            "included_records": len(records),
        }
        if result["settings"]["status"] == "common":
            identity, value = next(iter(settings.items()))
            result["settings"].update(
                digest=identity,
                preview=_short_context(
                    _configuration_preview(value)["text"], TEXT_DETAIL_LIMIT
                ),
            )
    if projection_count:
        result["input_projection"] = {
            "present_records": projection_count,
            "included_records": len(records),
            "configuration_count": len(projections),
            "configurations": [projections[key] for key in sorted(projections)[:8]],
            "note": "At most eight mapping identities are shown; original structured inputs remain in retained records.",
        }
    return result


def _interval_observed(interval: dict[str, Any] | None) -> str:
    if interval is None:
        return "Unavailable; incomplete planned schedule"
    return (
        f"mean {interval['mean']}; lower {interval['lower']}; upper {interval['upper']}"
    )


def _reason_text(reason: str) -> str:
    return {
        "incomplete_planned_schedule": "Some planned ratings did not complete.",
        "minimum_units_not_met": "There are fewer independent units than the policy requires.",
        "maximum_interval_width_exceeded": "The interval is wider than the policy permits.",
        "interval_crosses_decision_threshold": "The interval includes outcomes that meet the bound and outcomes that do not.",
    }.get(reason, reason.replace("_", " "))


def _judge_policy_explanation(analysis: dict[str, Any], policy: dict[str, Any]) -> str:
    """Describe recorded gate outcomes without inferring decisions from numbers."""
    higher = policy["direction"] == "higher"
    allowance = policy["allowed_degradation"]
    subject_bound = policy["subject_bound"]
    if analysis["decision"] == "pass":
        text = f"The interval for the score change stays within the allowed loss of {allowance} score points."
        if subject_bound is not None:
            text += (
                f" The subject's score interval also stays at or above the required minimum of {subject_bound}."
                if higher
                else f" The subject's score interval also stays at or below the required maximum of {subject_bound}."
            )
        return text
    if analysis["decision"] == "regression":
        descriptions = []
        for gate in analysis["gates"]:
            if gate["decision"] != "regression":
                continue
            if gate["name"] == "paired_effect":
                descriptions.append(
                    f"The interval for the score change puts the loss beyond the allowance of {allowance} score points."
                )
            else:
                descriptions.append(
                    f"The subject's score interval lies entirely below the required minimum of {subject_bound}."
                    if higher
                    else f"The subject's score interval lies entirely above the required maximum of {subject_bound}."
                )
        return " ".join(descriptions)
    counts = analysis["counts"]
    if counts["incomplete_trials"]:
        return f"Only {counts['completed_trials']:,} of {counts['expected_trials']:,} planned ratings completed, so the paired comparison could not be calculated."
    descriptions = []
    if "minimum_units_not_met" in analysis["reasons"]:
        descriptions.append(
            f"The complete schedule contains {_count_label(counts['complete_units'], 'independent unit')}; the policy requires at least {policy['minimum_units']:,}."
        )
    for gate in analysis["gates"]:
        if gate["decision"] != "insufficient_evidence":
            continue
        label = (
            "interval for the score change"
            if gate["name"] == "paired_effect"
            else "subject's score interval"
        )
        if "maximum_interval_width_exceeded" in gate["reasons"]:
            descriptions.append(
                f"The {label} is wider than the permitted {policy['maximum_interval_width']} score points."
            )
        if "interval_crosses_decision_threshold" in gate["reasons"]:
            descriptions.append(
                "The interval for the score change includes losses both within and beyond the policy allowance."
                if gate["name"] == "paired_effect"
                else f"The subject's score interval includes values that meet the required {'minimum' if higher else 'maximum'} of {subject_bound} and values that do not."
            )
    return " ".join(descriptions)


def _policy_checks(
    analysis: dict[str, Any], policy: dict[str, Any]
) -> tuple[CheckView, ...]:
    """Expose numerical requirements without recomputing inference decisions."""
    counts = analysis["counts"]
    role = policy["decision_role"]
    complete = counts["incomplete_trials"] == 0
    checks = [
        CheckView(
            name="Schedule completeness",
            observed=f"{counts['completed_trials']}/{counts['expected_trials']} completed trials",
            required=f"{counts['expected_trials']}/{counts['expected_trials']} completed trials ({role})",
            passed=True if complete else None,
        ),
        CheckView(
            name="Independent units",
            observed=f"{counts['complete_units']} complete / {counts['scheduled_units']} scheduled",
            required=f"at least {policy['minimum_units']} complete independent units ({role})",
            passed=True
            if complete and counts["complete_units"] >= policy["minimum_units"]
            else None,
        ),
    ]
    gates = {gate["name"]: gate for gate in analysis["gates"]}
    names = ["paired_effect"]
    if policy["subject_bound"] is not None:
        names.append("subject_bound")
    for name in names:
        label = (
            "Paired score change" if name == "paired_effect" else "Subject score bound"
        )
        interval = analysis[
            "effect_interval" if name == "paired_effect" else "subject_interval"
        ]
        gate = gates.get(name)
        decision = gate["decision"] if gate else "insufficient_evidence"
        width = None
        if interval is not None:
            with localcontext(Context(prec=100)):
                width = Decimal(interval["upper"]) - Decimal(interval["lower"])
        checks.append(
            CheckView(
                name=f"{label} interval width",
                observed=str(width) if width is not None else "Unavailable",
                required=f"interval width <= {policy['maximum_interval_width']} ({role})",
                passed=(width <= Decimal(policy["maximum_interval_width"]))
                if width is not None
                else None,
            )
        )
        threshold = Decimal(
            policy["allowed_degradation"]
            if name == "paired_effect"
            else policy["subject_bound"]
        )
        if name == "paired_effect" and policy["direction"] == "higher":
            threshold = threshold.copy_negate()
        requirement = (
            f"lower >= {threshold}; adverse if upper < {threshold}"
            if policy["direction"] == "higher"
            else f"upper <= {threshold}; adverse if lower > {threshold}"
        )
        outcome = {
            "pass": "satisfied",
            "regression": "adverse",
            "insufficient_evidence": "inconclusive",
        }[decision]
        checks.append(
            CheckView(
                name=label,
                observed=f"{_interval_observed(interval)}; {outcome}",
                required=f"{requirement} ({role})",
                passed=True
                if decision == "pass"
                else False
                if decision == "regression"
                else None,
                explanation=" ".join(
                    _reason_text(reason)
                    for reason in (gate["reasons"] if gate else analysis["reasons"])
                ),
            )
        )
    return tuple(checks)


def _judge_metric(
    analysis: dict[str, Any], policy: dict[str, Any], baseline_mean: str | None
) -> MetricView:
    effect = analysis["effect_interval"]
    subject = analysis["subject_interval"]
    counts = analysis["counts"]
    required = policy["decision_role"] == "required"
    explanation = _judge_policy_explanation(analysis, policy)
    if not required:
        explanation = (
            "This metric is advisory and does not gate required decisions. "
            + explanation
        )
    checks = _policy_checks(analysis, policy)
    with localcontext(Context(prec=100)):
        confidence = (
            format((1 - Decimal(policy["alpha"])) * 100, "f").rstrip("0").rstrip(".")
        )
    # Floats are display geometry only. Decision arithmetic and exact strings are retained.
    interval = None
    if effect is not None:
        threshold = Decimal(policy["allowed_degradation"])
        if policy["direction"] == "higher":
            threshold = -threshold
        interval = IntervalView(
            lower=float(effect["lower"]),
            upper=float(effect["upper"]),
            estimate=float(effect["mean"]),
            threshold=float(threshold),
            label="Paired independent-unit effect interval",
            unit="score",
            threshold_direction="minimum"
            if policy["direction"] == "higher"
            else "maximum",
            neutral=0.0,
            method="Two-sided Hoeffding bound",
            basis=(
                f"The complete schedule contains {_count_label(counts['scheduled_cases'], 'case')} grouped into {_count_label(counts['complete_units'], 'independent unit')}, with {_count_label(counts['repetitions'], 'rating')} per side for each case. Repeated ratings are averaged within each case, then cases within each unit; units receive equal weight.",
                "Two-sided Hoeffding bounds use the declared score range and the number of independent units. Repetitions and cases within a unit do not add independent units. The paired effect is candidate minus baseline in normalized rubric score points, not accuracy percentage points.",
                f"The declared family error budget is alpha {policy['alpha']}, shared across {policy['comparison_family_size']} interval claims. Each interval receives alpha / family size ({policy['alpha']} / {policy['comparison_family_size']}); family confidence is at least {confidence}% under the declared independence and bounded-score assumptions.",
                "This concerns expected judge scores on the fixed benchmark. It does not establish representative production performance or the correctness of the judge's ratings.",
            ),
        )
    return MetricView(
        quality_floor="configured" if policy["subject_bound"] is not None else "absent",
        required=required,
        evidence_source="analysis_result.json#",
        name=policy["metric_name"],
        scores=ScoreView(
            "rubric",
            float(baseline_mean) if baseline_mean is not None else None,
            float(subject["mean"]) if subject is not None else None,
            policy["direction"],
        ),
        scope="Fixed benchmark; equal independent-unit weights"
        if required
        else "Advisory metric; fixed benchmark; equal independent-unit weights",
        decision=analysis["decision"],
        baseline=number(float(baseline_mean)) + " score"
        if baseline_mean is not None
        else "Unavailable",
        candidate=number(float(subject["mean"])) + " score"
        if subject is not None
        else "Unavailable",
        change=number(float(effect["mean"]), signed=True) + " score"
        if effect is not None
        else "Unavailable",
        count=f"{counts['complete_units']:,}",
        count_label="Complete independent units",
        terminal_notes=(
            f"Rubric scores range from 0 to 1. {policy['direction'].title()} is better. Repetitions do not add independent units.",
            f"Two-sided Hoeffding intervals · family confidence at least {confidence}%.",
        ),
        count_detail=(
            f"{counts['scheduled_units']:,} scheduled units; "
            f"{counts['scheduled_cases']:,} cases; "
            f"{counts['completed_trials']:,}/{counts['expected_trials']:,} completed trials"
        ),
        baseline_detail="Mean normalized rubric score",
        candidate_detail="Mean normalized rubric score",
        explanation=explanation,
        checks=checks,
        interval=interval,
        notes=(
            "Scores use the rubric mapped to 0 through 1; they are not percentages of correct answers. Changes and policy limits use the same score units.",
            f"{_count_label(counts['scheduled_units'], 'independent unit')}; "
            f"{counts['completed_trials']}/{counts['expected_trials']} completed "
            f"{'trial' if counts['expected_trials'] == 1 else 'trials'}.",
            "Decision role: required."
            if required
            else "Decision role: advisory; this metric does not gate required decisions.",
            f"Allowed degradation: {policy['allowed_degradation']} ({policy['direction']} is better).",
            f"Minimum units: {policy['minimum_units']}; maximum interval width: {policy['maximum_interval_width']}.",
            f"Two-sided Hoeffding intervals; family confidence at least {confidence}% "
            f"(alpha {policy['alpha']}; comparison family size {policy['comparison_family_size']}); "
            "Bonferroni error allocation alpha / comparison family size per interval.",
            "Effect is candidate minus baseline; tabulated interval endpoints and widths retain analysis precision.",
            "Inconclusive checks do not establish a bound: completeness, minimum units and precision must be met before an interval can establish satisfaction or an adverse result.",
            *(
                (
                    f"Candidate interval (descriptive; no candidate bound configured): {_interval_observed(subject)}.",
                )
                if policy["subject_bound"] is None
                else ()
            ),
            "Baseline and candidate means describe the same complete schedule with equal independent-unit weights.",
            "Repetitions do not increase the number of independent units.",
        ),
    )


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


@dataclass(frozen=True)
class _Comparison:
    """Presentation fields for the two answer sources, independent of the judge."""

    sides: dict[str, dict[str, Any]]
    subjects: tuple[tuple[str, str], ...]
    context: tuple[tuple[str, str], ...]
    identity: tuple[tuple[str, str], ...]
    assurance: tuple[str, str]
    technical: dict[str, Any]
    details: tuple[tuple[str, Any], ...] = ()


def _run_facts(run: dict[str, Any]) -> dict[str, Any]:
    return {key: run[key] for key in ("run_id", "artifact_digest", "source")}


def _native_comparison(
    runs: dict[str, dict[str, Any]], request: dict[str, Any], capture_digest: str
) -> _Comparison:
    requested = request["comparison"]
    same_artifact = (
        runs["baseline"]["artifact_digest"] == runs["subject"]["artifact_digest"]
    )
    same_settings = requested["baseline"]["runtime"] == requested["subject"]["runtime"]
    intent = (
        ("Same artifacts" if same_artifact else "Different artifacts")
        + "; "
        + ("same runtime settings" if same_settings else "different runtime settings")
    )
    observations = request.get("observations", [])
    capture = {
        "sha256": capture_digest,
        "execution_mode": request["execution"]["mode"],
        "same_artifact": same_artifact,
        "same_runtime_settings": same_settings,
        "comparison_intent": intent,
        "observations": observations,
    }
    context = [("Comparison inputs", intent)]
    identity: list[tuple[str, str]] = []
    sides = {}
    for side, run in runs.items():
        runtime = requested[side]["runtime"]
        runtime_digest = run["records"][0]["context"]["runtime_digest"]
        sides[side] = {
            **_run_facts(run),
            "model_id": requested[side]["artifact"]["model_id"],
            "runtime": runtime,
            "runtime_digest": runtime_digest,
        }
        context.append((f"{side.title()} provider", runtime["provider"]))
        context.append(
            (
                f"{side.title()} runtime settings",
                canonical_payload(runtime["settings"]).decode("utf-8"),
            )
        )
        identity.extend(
            (
                (f"{side.title()} runtime", runtime_digest),
                (f"{side.title()} run", run["run_id"]),
            )
        )
    context.append(
        (
            "Retained observations",
            "; ".join(
                f"{item['id']} ({item['scope']}, {item['kind']})"
                for item in observations
            )
            or "None",
        )
    )
    identity.append(("Native capture", capture_digest))
    return _Comparison(
        sides=sides,
        subjects=tuple(
            (side.title(), values["model_id"]) for side, values in sides.items()
        ),
        context=tuple(context),
        identity=tuple(identity),
        assurance=(
            "Native runtime provenance",
            "Replayed offline from retained provider reports, runtime manifests, configurations, receipts, artifact identities, and scoring observations.",
        ),
        technical={"native_capture": capture},
    )


def _captured_comparison(runs: dict[str, dict[str, Any]]) -> _Comparison:
    subjects, context, changes, context_details = _captured_context(runs)
    rows = list(context)
    rows.extend(("Captured comparison", change) for change in changes)
    identity = list(_captured_identities(runs))
    details = list(context_details)
    captured_facts: dict[str, Any] = {"context": dict(context), "changes": changes}
    sides = {}
    for side, run in runs.items():
        sides[side] = {
            **_run_facts(run),
            "run_digest": run_digest(run),
            "source_digest": run["source_digest"],
        }
        if "service_identity" in run:
            service = run["service_identity"]
            sides[side]["service_identity"] = {
                key: value for key, value in service.items() if key != "configuration"
            }
        identity.append(
            (
                side.title() + " source digest",
                run["source_digest"] or "Unavailable in captured run",
            )
        )
        recorded = _captured_record_context(run["records"])
        captured_facts[side] = recorded
        for label, value in recorded.items():
            heading = side.title() + " recorded " + label.replace("_", " ")
            details.append((heading, value))
            if label == "settings":
                rows.append(
                    (
                        heading,
                        value.get("preview", "Mixed or incomplete across records"),
                    )
                )
                if "digest" in value:
                    identity.append((heading, value["digest"]))
            else:
                rows.append(
                    (
                        heading,
                        f"{value['present_records']} of {value['included_records']} records; {value['configuration_count']} mapping configurations",
                    )
                )
                for configuration in value["configurations"]:
                    rows.append(
                        (
                            side.title() + " projection pointer",
                            configuration["pointer"],
                        )
                    )
                    identity.append(
                        (
                            side.title() + " projection configuration",
                            configuration["configuration_digest"],
                        )
                    )
    return _Comparison(
        sides=sides,
        subjects=subjects,
        context=tuple(rows),
        identity=tuple(identity),
        assurance=(
            "Captured answer provenance",
            "Evaluator, artifact, configuration and model labels are source assertions retained with the captured runs; runtime execution has not been independently established.",
        ),
        technical={"captured_context": captured_facts},
        details=tuple(details),
    )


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
            f" Across {counts['complete_units']:,} complete {unit_label}, the candidate's mean rubric score was {number(float(subject['mean']))}, "
            f"compared with {number(float(baseline_mean))} for the baseline, "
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

    requested = {
        name: str(path)
        for name, path in (
            ("html", html_path),
            ("markdown", markdown_path),
            ("junit", junit_path),
            ("insights", insights_path),
        )
        if path is not None
    }
    written: dict[str, str] = {}
    failed: str | None = None
    try:
        validate_report_destinations(requested, evidence=evidence)
        publication, artifacts = _snapshot(evidence)
        view, facts = _view(publication, artifacts, case_ids=case_ids)
        view = bind_report(view, object_sha256(publication.envelope), case_ids)
        text = render_markdown(view, include_details=explain)
        required = facts["assurance"]["decision_role"] == "required"

        def render_junit() -> bytes:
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
            SubElement(
                properties, "property", name="policy_decision", value=view.decision
            )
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

        written.update(
            publish_report_outputs(
                requested,
                {
                    "html": lambda: render_html(view).encode(),
                    "markdown": lambda: text.encode(),
                    "junit": render_junit,
                    "insights": lambda: export_insights(view),
                },
                evidence=evidence,
            )
        )
        return JudgeEvidenceReport(
            text=text,
            _terminal_view=view,
            kind="judge",
            pack_manifest_digest=object_sha256(publication.envelope),
            requested_outputs=requested,
            written_outputs=written,
            facts=facts,
        )
    except ReportPublicationError as exc:
        written.update(exc.written_outputs)
        failed = exc.failed_output
        payload = {
            "format_version": "invarlock/judge-evidence-report-v1",
            "kind": "judge",
            "ok": False,
            "errors": [str(exc)[:1024]],
            "requested_outputs": requested,
            "written_outputs": written,
            "failed_output": failed,
        }
        raise EvidenceReportError(str(exc), payload=payload) from exc
    except (OSError, ValueError, RuntimeError) as exc:
        payload = {
            "format_version": "invarlock/judge-evidence-report-v1",
            "kind": "judge",
            "ok": False,
            "errors": [str(exc)[:1024]],
            "requested_outputs": requested,
            "written_outputs": written,
            "failed_output": failed,
        }
        raise EvidenceReportError(str(exc), payload=payload) from exc
