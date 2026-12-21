"""Describe the answer sources separately from the judge and its decision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from invarlock.evaluation_record_contracts.contracts import digest as record_digest
from invarlock.evaluation_records.io import run_digest
from invarlock.judge_measurements.contracts import canonical_payload
from invarlock.record_reporting import (
    _captured_context,
    _captured_identities,
    _configuration_preview,
    _short_context,
)

TEXT_DETAIL_LIMIT = 2000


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
