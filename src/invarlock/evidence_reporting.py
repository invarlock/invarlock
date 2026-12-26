"""Route evidence families to their readers and publish the requested report formats."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast
from xml.etree.ElementTree import Element, SubElement, tostring

from invarlock._native_report.bindings import read_signed_report
from invarlock._native_report.cases import attach_insights
from invarlock._native_report.context import read_context, read_subjects
from invarlock._native_report.view import _report_view
from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.evidence_pack_snapshot import PackSnapshot
from invarlock.report_data import bind_report
from invarlock.report_presentation import (
    ReportView,
    xml_text,
)
from invarlock.report_presentation import (
    render_html as render_report_html,
)
from invarlock.report_presentation import (
    render_markdown as render_report_markdown,
)
from invarlock.report_publication import (
    _publish_report_view,
    _requested_report_outputs,
    validate_report_destinations,
)
from invarlock.report_result import (
    _REPORT_FORMAT,
    EvidenceReportError,
    EvidenceReportV2,
)

if TYPE_CHECKING:
    from invarlock.report_presentation import CaseComparison
    from invarlock.report_trajectory import Trace


def _render_native_evidence(evidence_path: Path) -> tuple[ReportView, str]:
    view, digest, _ = _native_snapshot(evidence_path, compare=False)
    return view, digest


def _native_snapshot(
    evidence_path: Path, *, compare: bool
) -> tuple[ReportView, str, Trace | None]:
    """Derive any comparison from the same authenticated, stable snapshot."""
    trace = None
    evidence = Path(evidence_path)
    snapshot, capture_errors = PackSnapshot.capture(
        evidence, validate_structural_json=False
    )
    if snapshot is None:
        raise EvidenceReportError("; ".join(capture_errors))
    try:
        with snapshot.files.materialized() as snapshot_root:
            report, evidence_signer, observations = read_signed_report(snapshot_root)
            subjects, identities = read_subjects(snapshot_root)
            context, changes = read_context(snapshot_root, report, identities)
            view = _report_view(
                report,
                evidence_signer=evidence_signer,
                observations=observations,
                subjects=subjects,
                context=context,
                changes=changes,
            )
            view = attach_insights(snapshot_root, view, report, observations)
            if compare:
                from invarlock.report_trajectory import native_trace

                trace = native_trace(snapshot_root, view)
            materialized_errors = snapshot.files.materialized_stability_errors(
                snapshot_root
            )
    except RuntimeError as exc:
        raise EvidenceReportError(str(exc)) from exc
    stability_errors = [*materialized_errors, *snapshot.stability_errors()]
    if stability_errors:
        raise EvidenceReportError("; ".join(stability_errors))
    manifest_entry = snapshot.files.entry("manifest.json")
    if manifest_entry is None:  # pragma: no cover - capture contract owns inventory
        raise EvidenceReportError("evidence manifest snapshot is unavailable")
    return view, "sha256:" + manifest_entry.sha256, trace


def _captured_snapshot(
    evidence: Path, previous: Path | None
) -> tuple[ReportView, str, CaseComparison | None]:
    """Release both packs' input records before rendering the selected outputs."""
    from invarlock.captured_contracts import sha
    from invarlock.captured_reporting import _load, _view

    manifest, values, signer, _ = _load(evidence)
    view = _view(manifest, values, signer)
    digest = sha(canonical_json_bytes(manifest))
    if previous is None:
        return view, digest, None

    from invarlock.report_comparisons import evidence_comparison
    from invarlock.report_trajectory import compare_captured

    prior, prior_values, prior_signer, _ = _load(previous)
    earlier = _view(prior, prior_values, prior_signer)
    comparison = evidence_comparison(
        compare_captured(earlier, view, prior_values, values),
        sha(canonical_json_bytes(prior)),
    )
    return view, digest, comparison


def _render_junit(view: ReportView) -> bytes:
    suite = Element(
        "testsuite",
        name="InvarLock recorded policy checks",
        tests=str(len(view.metrics)),
        failures=str(sum(m.decision in {"fail", "regression"} for m in view.metrics)),
        errors=str(sum(m.decision == "insufficient_evidence" for m in view.metrics)),
    )
    for metric in view.metrics:
        case = SubElement(
            suite,
            "testcase",
            name=xml_text(metric.name),
            classname=xml_text(metric.scope),
        )
        if metric.decision != "pass":
            SubElement(
                case,
                "error" if metric.decision == "insufficient_evidence" else "failure",
                message=xml_text(metric.explanation),
            )
    return cast(bytes, tostring(suite, encoding="utf-8", xml_declaration=True))


def render_evidence(
    evidence_path: Path,
    *,
    html_path: Path | None = None,
    explain: bool = False,
    markdown_path: Path | None = None,
    junit_path: Path | None = None,
    insights_path: Path | None = None,
    case_ids: tuple[str, ...] = (),
    compare_with: Path | None = None,
) -> EvidenceReportV2:
    """Render either evidence family without replay or implicit receipt discovery."""
    from invarlock.captured_reporting import CapturedReportError, is_captured_manifest

    evidence = Path(evidence_path)
    if not evidence.is_dir() or evidence.is_symlink():
        raise EvidenceReportError("evidence must be a real directory")
    from invarlock.evidence_sets.contracts import is_evidence_set, is_judge_evidence

    previous = Path(compare_with) if compare_with is not None else None
    if previous is not None and (not previous.is_dir() or previous.is_symlink()):
        raise EvidenceReportError("Earlier evidence must be a real directory.")
    if is_evidence_set(evidence):
        if previous is not None:
            raise EvidenceReportError("--compare-with does not accept evidence sets.")
        from invarlock.evidence_sets.reporting import render_evidence_set

        return render_evidence_set(
            evidence,
            html_path=html_path,
            markdown_path=markdown_path,
            junit_path=junit_path,
            insights_path=insights_path,
            explain=explain,
            case_ids=case_ids,
        )

    if is_judge_evidence(evidence):
        from invarlock.judge_measurements.reporting import render_judge_evidence

        if previous is not None:
            raise EvidenceReportError("--compare-with does not accept judge packs.")
        return render_judge_evidence(
            evidence,
            html_path=html_path,
            markdown_path=markdown_path,
            junit_path=junit_path,
            insights_path=insights_path,
            explain=explain,
            case_ids=case_ids,
        )
    try:
        captured = is_captured_manifest(evidence)
    except CapturedReportError as exc:
        raise EvidenceReportError(
            f"evidence manifest schema failed: {exc}", exit_code=exc.exit_code
        ) from exc
    requested = _requested_report_outputs(
        html=html_path, markdown=markdown_path, junit=junit_path, insights=insights_path
    )
    kind = "captured" if captured else "runtime"
    bound_digest = None
    try:
        validate_report_destinations(requested, evidence=evidence)
        comparison = None
        if previous is not None:
            validate_report_destinations(requested, evidence=previous)
            if is_captured_manifest(previous) != captured:
                raise ValueError("Comparison requires the same evidence family.")
        if captured:
            view, manifest_digest, comparison = _captured_snapshot(evidence, previous)
        elif previous is not None:
            from invarlock.report_comparisons import evidence_comparison
            from invarlock.report_trajectory import compare_traces

            view, manifest_digest, current = _native_snapshot(evidence, compare=True)
            _, previous_digest, previous_trace = _native_snapshot(
                previous, compare=True
            )
            assert previous_trace and current
            comparison = evidence_comparison(
                compare_traces(previous_trace, current), previous_digest
            )
        else:
            view, manifest_digest = _render_native_evidence(evidence)
        view = bind_report(view, manifest_digest, case_ids, comparison)
        bound_digest = manifest_digest
        text = render_report_markdown(view, include_details=explain)
        written = _publish_report_view(
            requested,
            evidence=evidence,
            view=view,
            text=text,
            html=render_report_html,
            junit=lambda: _render_junit(view),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise EvidenceReportError._from_render_failure(
            exc,
            format_version=_REPORT_FORMAT,
            kind=kind,
            requested=requested,
            manifest_digest=bound_digest,
        ) from exc
    return EvidenceReportV2(
        text=text,
        _terminal_view=view,
        kind=kind,
        pack_manifest_digest=manifest_digest,
        requested_outputs=requested,
        written_outputs=written,
    )


__all__ = [
    "EvidenceReportV2",
    "EvidenceReportError",
    "render_evidence",
]
