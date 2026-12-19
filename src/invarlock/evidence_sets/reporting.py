"""One comparison view with distinct component methods and trust scopes."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast
from xml.etree.ElementTree import Element, SubElement, tostring

from invarlock.captured_contracts import read_file, secure_directory, sha
from invarlock.captured_reporting import _load as captured_snapshot
from invarlock.captured_reporting import _view as captured_view
from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.evidence_reporting import EvidenceReportError, EvidenceReportV2
from invarlock.evidence_sets.contracts import (
    CONTROL_LIMIT,
    INDEX_FILE,
    STATISTICAL_SCOPE,
    EvidenceSetError,
    check_statements,
    load_index,
    member_path,
    read_object,
)
from invarlock.evidence_sets.verification import (
    _require_shared_inputs,
    require_deterministic_policy,
    shared_captured_inputs,
)
from invarlock.judge_measurements.reporting import _snapshot as judge_snapshot
from invarlock.judge_measurements.reporting import _view as judge_view
from invarlock.report_data import bind_report, export_insights
from invarlock.report_presentation import (
    ReportView,
    decision_label,
    render_html,
    render_markdown,
    xml_text,
)
from invarlock.report_publication import (
    ReportPublicationError,
    publish_report_outputs,
    validate_report_destinations,
)


@dataclass(frozen=True)
class EvidenceSetReport(EvidenceReportV2):
    facts: dict[str, Any] = field(default_factory=dict)

    def as_json(self) -> str:
        return canonical_json_bytes(
            {
                "format_version": "invarlock/evidence-set-report-v1",
                "kind": "evidence_set",
                "ok": not self.errors,
                "index_sha256": self.pack_manifest_digest,
                "requested_outputs": self.requested_outputs,
                "written_outputs": self.written_outputs,
                "errors": list(self.errors),
                **self.facts,
            }
        ).decode()


def build_evidence_set_view(
    root: Path, *, case_ids: tuple[str, ...] = ()
) -> tuple[ReportView, dict[str, Any], str]:
    """Check shared retained inputs; rendering never authorizes recipients."""
    root = Path(root).absolute()
    with secure_directory(root):
        index, raw = load_index(root)
        check_statements(root, index)
        captured_path = member_path(root, index["members"]["deterministic"]["path"])
        judge_path = member_path(root, index["members"]["judge"]["path"])
        manifest, payloads, signer, _ = captured_snapshot(captured_path)
        if (
            sha(canonical_json_bytes(manifest))
            != index["members"]["deterministic"]["statement_sha256"]
        ):
            raise EvidenceSetError(
                "captured statement changed during report preparation"
            )
        require_deterministic_policy(payloads["policy"])
        shared = shared_captured_inputs(payloads)
        expected_envelope, envelope_raw = read_object(judge_path / "envelope.json")
        if sha(envelope_raw) != index["members"]["judge"]["statement_sha256"]:
            raise EvidenceSetError("judge statement changed before rendering")
        publication, artifacts = judge_snapshot(judge_path)
        if canonical_json_bytes(publication.envelope) != canonical_json_bytes(
            expected_envelope
        ):
            raise EvidenceSetError("judge statement changed during rendering")
        run_fields = ("baseline_run_sha256", "subject_run_sha256", "case_set_sha256")
        _require_shared_inputs(
            {field: publication.envelope["bindings"][field] for field in run_fields},
            {field: shared[field] for field in run_fields},
            message="component runs or case sets differ",
        )
        subject_field = (
            "subject_service_identity_sha256"
            if "subject_service_identity_sha256" in shared
            else "subject_artifact_sha256"
        )
        _require_shared_inputs(
            {subject_field: publication.envelope["intended_subject"]},
            {subject_field: shared[subject_field]},
            message="component subject identities differ",
        )
        if artifacts["analysis_policy"]["decision_role"] != "required":
            raise EvidenceSetError("evidence set requires a required judge policy")
        first = captured_view(manifest, payloads, signer)
        second, judge_facts = judge_view(publication, artifacts, case_ids=case_ids)
        check_statements(root, index)
        if read_file(root / INDEX_FILE, CONTROL_LIMIT) != raw:
            raise EvidenceSetError("evidence set index changed during rendering")
    decisions = {first.decision, second.decision}
    decision = (
        "regression"
        if "regression" in decisions
        else "insufficient_evidence"
        if "insufficient_evidence" in decisions
        else "pass"
    )
    metrics = tuple(
        replace(
            metric,
            name=f"Deterministic · {metric.name}",
            evidence_source=f"{index['members']['deterministic']['path']}/{metric.evidence_source}",
            notes=(
                *metric.notes,
                "Original cases; each interval applies to this component only.",
            ),
        )
        for metric in first.metrics
    )
    metrics += tuple(
        replace(
            metric,
            name=f"Judge · {metric.name}",
            evidence_source=f"{index['members']['judge']['path']}/{metric.evidence_source}",
        )
        for metric in second.metrics
    )
    assurance = (
        (
            "Deterministic signature",
            "Signed manifest verified; no recipient-owned key was supplied."
            if manifest["authentication"] == "signed"
            else "Unsigned local evidence.",
        ),
        (
            "Deterministic scoring replay",
            "Not performed by report; recorded component result shown.",
        ),
        (
            "Judge signature",
            "Signature present; recipient authorization not performed."
            if publication.envelope["signature"] is not None
            else "Unsigned local evidence.",
        ),
        ("Judge measurement replay", "Recomputed offline from retained measurements."),
        (
            "Shared inputs",
            "Same complete baseline and candidate runs, original case set, and evaluated candidate identity.",
        ),
        ("Recipient acceptance", "Not performed by report."),
    )
    facts = {
        "decision": decision,
        "statistical_scope": STATISTICAL_SCOPE,
        "recipient_acceptance": "not_performed",
        "shared_inputs": shared,
        "component_decisions": {
            "deterministic": first.decision,
            "judge": second.decision,
        },
        "judge": judge_facts["judge"],
    }
    causes = []
    for label, component in (("Deterministic", first), ("Judge", second)):
        if component.decision == "pass":
            continue
        affected = next(
            (
                metric
                for metric in component.metrics
                if metric.decision == component.decision
            ),
            None,
        )
        if affected is not None and affected.explanation:
            causes.append(
                f"{label} finding for {affected.display_name} ({affected.display_scope}): {affected.display_explanation}"
            )
    findings = " ".join(causes)
    unsigned = first.unsigned or second.unsigned
    view = ReportView(
        unsigned=unsigned,
        title="InvarLock combined comparison report",
        family="Deterministic and bounded judge evidence",
        decision=decision,
        decision_scope=(
            f"Direct-score comparison: {decision_label(first.decision)}. "
            f"Judge comparison: {decision_label(second.decision)}. "
            "Both comparisons must meet their own requirements for the combined result to pass."
        ),
        summary=(
            f"Deterministic comparison: {decision_label(first.decision).lower()}. "
            f"Judge comparison: {decision_label(second.decision).lower()}. "
            + (findings + " " if findings else "")
            + "Both components must satisfy their recorded policies for the combined result to pass. "
            "They compare the same frozen baseline and candidate answers using separate statistical methods."
        ),
        metrics=metrics,
        assurance=assurance,
        subjects=first.subjects,
        context=tuple(dict.fromkeys((*first.context, *second.context))),
        changes=first.changes,
        identity=(
            ("Evidence set", sha(raw)),
            ("Baseline run", shared["baseline_run_sha256"]),
            ("Subject run", shared["subject_run_sha256"]),
            ("Original case set", shared["case_set_sha256"]),
            (
                "Subject service identity"
                if "subject_service_identity_sha256" in shared
                else "Subject artifact",
                shared.get(
                    "subject_service_identity_sha256", shared["subject_artifact_sha256"]
                ),
            ),
        ),
        next_steps=(
            "Request a new evidence set with every component signed using --signing-key and the original inputs. Keep this set unchanged."
            if unsigned
            else "Before accepting the combined result, verify both components with your own evidence-set recipient policy and trust inputs.",
        ),
        limitations=(
            "Both required components must pass. Their separate intervals provide no joint confidence guarantee.",
            "Deterministic metrics count original cases. Judge repetitions do not increase that count or the number of independent units.",
            *first.limitations,
            *second.limitations,
        ),
        resources=first.resources,
        captured_runs=first.captured_runs,
        explanations=first.explanations + second.explanations,
        details=tuple(
            (f"Deterministic · {name}", detail) for name, detail in first.details
        )
        + tuple((f"Judge · {name}", detail) for name, detail in second.details),
        technical={
            "statistical_scope": STATISTICAL_SCOPE,
            "deterministic": first.technical,
            "judge": second.technical,
        },
    )
    return view, facts, sha(raw)


def render_evidence_set(
    evidence: Path,
    *,
    html_path: Path | None = None,
    markdown_path: Path | None = None,
    junit_path: Path | None = None,
    insights_path: Path | None = None,
    explain: bool = False,
    case_ids: tuple[str, ...] = (),
) -> EvidenceSetReport:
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
    failed = None
    try:
        validate_report_destinations(requested, evidence=evidence)
        view, facts, digest = build_evidence_set_view(evidence, case_ids=case_ids)
        view = bind_report(view, digest, case_ids)
        text = render_markdown(view, include_details=explain)

        def render_junit() -> bytes:
            suite = Element(
                "testsuite",
                name="InvarLock combined component policy",
                tests=str(len(view.metrics)),
                failures=str(sum(m.decision == "regression" for m in view.metrics)),
                errors=str(
                    sum(m.decision == "insufficient_evidence" for m in view.metrics)
                ),
            )
            for metric in view.metrics:
                case = SubElement(
                    suite,
                    "testcase",
                    name=xml_text(metric.name),
                    classname="same-answer-component-conjunction-v1",
                )
                if metric.decision != "pass":
                    SubElement(
                        case,
                        "failure" if metric.decision == "regression" else "error",
                        message=xml_text(metric.explanation),
                    )
                SubElement(
                    case, "system-out"
                ).text = "Component policy result only; recipient acceptance not performed. No joint confidence guarantee."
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
        return EvidenceSetReport(
            text=text,
            _terminal_view=view,
            kind="evidence_set",
            pack_manifest_digest=digest,
            requested_outputs=requested,
            written_outputs=written,
            facts=facts,
        )
    except ReportPublicationError as exc:
        written.update(exc.written_outputs)
        failed = exc.failed_output
        raise EvidenceReportError(
            str(exc),
            payload={
                "format_version": "invarlock/evidence-set-report-v1",
                "kind": "evidence_set",
                "ok": False,
                "errors": [str(exc)[:1024]],
                "requested_outputs": requested,
                "written_outputs": written,
                "failed_output": failed,
            },
        ) from exc
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise EvidenceReportError(
            str(exc),
            payload={
                "format_version": "invarlock/evidence-set-report-v1",
                "kind": "evidence_set",
                "ok": False,
                "errors": [str(exc)[:1024]],
                "requested_outputs": requested,
                "written_outputs": written,
                "failed_output": failed,
            },
        ) from exc
