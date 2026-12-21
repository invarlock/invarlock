"""HTML for the standalone review and the technical appendix opening."""

from __future__ import annotations

import re

from .context import _comparison_view, comparison_label
from .formatting import escape
from .html_metrics import _boundary_html, _score_parts
from .interpretation import (
    _DECISION_CONTEXT,
    _MISSING_ASSURANCE,
    _MISSING_LIMITATIONS,
    _NEXT_DECISION,
    _UNSIGNED_DECISION,
    UNSIGNED_ACTION,
    _change_summary,
    _findings,
    _interpretation_note,
    _recommendation,
    _result_counts,
    _review_action,
    _review_sections,
    _status,
    _tone,
    decision_label,
    decision_reading,
)
from .views import MetricView, ReportView


def _comparison_context(view: ReportView) -> str:
    context = _comparison_view(view)
    rows = context.rows
    parts = [
        '<section class="panel" aria-labelledby="comparison-context"><h2 id="comparison-context">What was compared</h2>'
    ]
    if rows:
        parts.append(
            '<table class="comparison-table"><thead><tr><th scope="col">Recorded field</th><th scope="col">Baseline</th><th scope="col">Candidate</th></tr></thead><tbody>'
        )
        for label, baseline, subject, changed in rows:
            style = ' class="different"' if changed else ""
            annotation = (
                '<span class="different-label">Differs</span>' if changed else ""
            )
            parts.append(
                f'<tr{style}><th scope="row">{escape(label)}{annotation}</th><td data-side="Baseline"><span class="side-label" aria-hidden="true">Baseline</span>{escape(baseline)}</td><td data-side="Subject"><span class="side-label" aria-hidden="true">Candidate</span>{escape(subject)}</td></tr>'
            )
        parts.append("</tbody></table>")
    if context.matching or context.additional:
        if rows:
            parts.append(
                f'<details class="shared-context"><summary>Additional recorded context ({len(context.matching) + len(context.additional)})</summary><div class="detail-content">'
            )
        for label, note, entries in context.field_sections():
            parts.append(f'<h3 class="context-heading">{label}</h3>')
            if note:
                parts.append(f'<p class="scope">{note}</p>')
            parts.append('<dl class="context-list">')
            parts.extend(
                f"<dt>{escape(name)}</dt><dd>{escape(value)}</dd>"
                for name, value in entries
            )
            parts.append("</dl>")
        if rows:
            parts.append("</div></details>")
    if view.changes:
        parts.append(
            '<ul class="change-notes" aria-label="Recorded changes">'
            + "".join(f"<li>{escape(note)}</li>" for note in view.changes)
            + "</ul>"
        )
    parts.append("</section>")
    return "".join(parts)


def _summary_html(view: ReportView) -> str:
    """Emphasize supplied display values without interpreting summary markup."""
    if len(view.metrics) != 1:
        return escape(view.summary)
    metric = view.metrics[0]
    values = {metric.display_name, metric.baseline, metric.candidate, metric.change}
    if metric.interval:
        values.update(
            metric.interval.display(value)
            for value in (
                metric.interval.lower,
                metric.interval.upper,
                metric.interval.estimate,
                metric.interval.threshold,
            )
            if value is not None
        )
    tokens = sorted((value for value in values if value), key=len, reverse=True)
    if not tokens:
        return escape(view.summary)
    pattern = re.compile(
        r"(?<![\w.+-])("
        + "|".join(re.escape(value) for value in tokens)
        + r")(?![\w%]|\.\d)"
    )
    return "".join(
        "<strong>" + escape(part) + "</strong>" if index % 2 else escape(part)
        for index, part in enumerate(pattern.split(view.summary))
    )


def _review_context_html(view: ReportView) -> str:
    if view.review:
        review = view.review
        return (
            '<section class="review-context" aria-labelledby="review-context"><h2 id="review-context">Decision context</h2>'
            f'<p class="eyebrow">{escape(review.label)}</p>'
            f"<p><strong>Owner decision.</strong> {escape(review.decision)}</p>"
            f'<p class="scope">{escape(review.byline)}</p>'
            "</section>"
            f'<p class="change-summary"><strong>Change context.</strong> {escape(_change_summary(view))}</p>'
        )
    return (
        '<section class="review-context" aria-labelledby="review-context"><h2 id="review-context">Decision context</h2>'
        + (
            '<dl class="review-subjects">'
            + "".join(
                f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>"
                for label, value in view.subjects
            )
            + "</dl>"
            if view.subjects
            else ""
        )
        + '<details><summary>Decision scope and ownership</summary><div class="detail-content"><ul class="context-status">'
        + "".join(
            f"<li>{item}</li>"
            for item in (() if view.critical_facts else _DECISION_CONTEXT)
        )
        + '</ul><p class="scope">The recorded task, cases and requirements define the evaluated scope. A policy result does not supply a business recommendation.</p></div></details></section>'
        + f'<p class="change-summary"><strong>Change context.</strong> {escape(_change_summary(view))}</p>'
    )


def _findings_html(view: ReportView) -> str:
    from invarlock.report_links import result_links
    from invarlock.report_reading import suggested_action

    findings, note = _findings(view)
    heading = '<section class="panel findings"><h2>Findings to review</h2>'
    counts = (
        f'<p class="result-counts">{_result_counts(view)}</p>'
        if len(view.metrics) > 1
        else ""
    )
    if not findings:
        return f"{heading}<p>{note}</p>{counts}</section>"
    case_links = result_links(view)
    return (
        f"{heading}<p>{note}</p>{counts}<ul>"
        + "".join(
            f'<li><span class="finding-status {_tone(metric.decision)}">{escape(decision_label(metric.decision))}</span> <a href="#metric-result-{index}">Result {index}: {escape(metric.display_name)} · {escape(metric.display_scope)}</a> ({"required" if metric.required else "advisory"}) — {escape(metric.display_explanation)}<p><strong>Suggested follow-up.</strong> {escape(suggested_action(metric))}{case_links.get(index, "")}</p></li>'
            for index, metric in findings
        )
        + '</ul><p><a href="#results-and-requirements">Supporting evidence: results and decision checks</a></p></section>'
    )


def _review_details_html(view: ReportView, *, include_findings: bool = True) -> str:
    e = escape
    parts = [_findings_html(view)] if include_findings else []
    for heading, rows in _review_sections(view):
        expanded = heading == "Owner scope and conditions"
        parts.append(
            (
                f'<section class="panel"><h2>{heading}</h2>'
                if expanded
                else f'<details><summary>{heading}</summary><div class="detail-content">'
            )
            + "".join(
                f'<dl class="fact-record"><dt>{e(k)}</dt><dd>{e(v)}</dd></dl>'
                for k, v in rows
            )
            + ("</section>" if expanded else "</div></details>")
        )
    if view.explanations:
        parts.append(
            '<details><summary>Case and operational explanations</summary><div class="detail-content">'
            + "".join(
                f"<p><strong>{e(k)}.</strong> {e(v)}</p>" for k, v in view.explanations
            )
            + "</div></details>"
        )
    return "".join(parts)


def _appendix_header(view: ReportView) -> str:
    e = escape
    findings, note = _findings(view)
    verification = dict(view.critical_facts).get(
        "Recipient verification", _MISSING_ASSURANCE
    )
    parts = [
        f'<div class="appendix-title"><h1>Technical appendix</h1><b class="{_tone(view.decision)}">{decision_label(view.decision)}</b></div>',
        f'<p class="scope"><strong>Recipient verification</strong> · {e(verification)}</p>',
    ]
    if view.unsigned:
        parts.append(
            f'<p class="scope"><strong>Unsigned local evidence</strong> · {UNSIGNED_ACTION}</p>'
        )
    if links := _insight_links(view):
        parts.append(
            f'<nav class="report-jumps" aria-label="Report sections">{links}</nav>'
        )
    for label, target in view.handoff_links:
        if target == "verification.receipt.json":
            parts.append(f'<p class="scope"><a href="{target}">{e(label)}</a></p>')
    if view.subjects:
        parts.append(
            '<details class="subjects"><summary>Baseline and candidate identities</summary>'
            '<div class="detail-content"><dl class="subject-pair">'
            + "".join(
                f"<div><dt>{e(k)}</dt><dd>{e(v)}</dd></div>" for k, v in view.subjects
            )
            + "</dl></div></details>"
        )
    if view.decision_scope:
        parts.append(f"<p>{e(view.decision_scope)}</p>")
    if len(view.metrics) != 1:
        parts.append(f"<h2>Findings to review</h2><p>{note}</p>")
        if findings:
            from invarlock.report_links import result_links

            case_links = result_links(view)
            parts.append('<ul class="exceptions">')
            for index, metric in findings:
                role = "required" if metric.required else "advisory"
                parts.append(
                    f'<li><a href="#metric-result-{index}">{e(metric.display_name)} / {e(metric.display_scope)}</a> ({role}) · {decision_label(metric.decision)}{case_links.get(index, "")}</li>'
                )
            parts.append("</ul>")
    else:
        parts.append(
            '<h2 class="visually-hidden" id="results-and-requirements">Findings to review</h2>'
        )
        checks = view.metrics[0].checks
        if checks:
            passed = sum(c.passed is True for c in checks)
            missing = sum(c.passed is None for c in checks)
            failed = len(checks) - passed - missing
            counts = [f"{passed} of {len(checks)} checks passed"]
            if failed:
                counts.append(f"{failed} failed")
            if missing:
                counts.append(f"{missing} unavailable")
            parts.append(
                '<div class="check-overview"><strong>'
                + " · ".join(counts)
                + '</strong><a class="check-jump" href="#decision-checks">Inspect decision checks</a></div>'
            )
    return "".join(parts)


def _comparison_details(view: ReportView) -> str:
    if not (view.context or view.subjects or view.changes):
        return ""
    return (
        '<details><summary>Compare recorded fields and changes</summary><div class="detail-content">'
        + _comparison_context(view)
        + "</div></details>"
    )


def _appendix_support(view: ReportView) -> str:
    e = escape
    sections = _review_details_html(view, include_findings=False)
    assurance = "".join(
        f'<dl class="fact-record"><dt>{e(k)}</dt><dd>{e(v)}</dd></dl>'
        for k, v in view.assurance
    )
    return (
        sections
        + '<details><summary>Verification and provenance</summary><div class="detail-content">'
        + (assurance or _MISSING_ASSURANCE)
        + "</div></details>"
        + '<details><summary>Scope and limitations</summary><div class="detail-content"><ul>'
        + "".join(
            f"<li>{e(v)}</li>" for v in (view.limitations or (_MISSING_LIMITATIONS,))
        )
        + "</ul></div></details>"
        + '<details><summary>Comparison and next steps</summary><div class="detail-content">'
        + f"<p>{e(view.summary)}</p><p>{e(_review_action(view))}</p>"
        + "".join(f"<p>{e(v)}</p>" for v in view.next_steps)
        + "</div></details>"
        + _comparison_details(view)
    )


def _opening_scores(metric: MetricView, *, index: int | None = None) -> str:
    """Keep the named measure and units alongside the policy boundary."""

    def score(label: str, value: str, detail: str = "") -> str:
        value, detail = _score_parts(value, detail)
        if index is not None and not detail:
            for unit in ("score", "milliseconds"):
                if value.endswith(" " + unit):
                    value, detail = value.removesuffix(" " + unit), unit
                    break
        note = f"<small>{escape(detail)}</small>" if detail else ""
        return f"<div><dt>{label}</dt><dd>{escape(value)}{note}</dd></div>"

    role = "Required" if metric.required else "Advisory"
    name = escape(metric.display_name)
    if index is not None:
        name = f'<a href="#metric-result-{index}">{name} · {escape(metric.display_scope)}</a>'
    heading = (
        f'<p class="reading-label"><strong>{name}</strong>'
        f"<span>{role} · {escape(metric.count_label)} {escape(metric.count)}</span></p>"
    )
    if (
        metric.scores
        and metric.scores.baseline is None
        and metric.scores.candidate is None
        and metric.interval is None
    ):
        return heading
    return (
        heading
        + '<dl class="scores-at-a-glance">'
        + score("Baseline", metric.baseline, metric.baseline_detail)
        + score("Candidate", metric.candidate, metric.candidate_detail)
        + score("Change", metric.change)
        + "</dl>"
    )


def _opening_comparison(metric: MetricView, *, compact: bool, finding: str) -> str:
    from invarlock.report_reading import observation

    lead = observation(metric) if compact else ""
    headline = f'<p class="observation">{escape(lead)}</p>' if lead else ""
    pairs = metric.match_changes
    turnover = (
        f'<p class="turnover">Matches lost {pairs.lost:,} · Gained {pairs.gained:,}</p>'
        if pairs and (pairs.lost or pairs.gained)
        else ""
    )
    return (
        '<div class="opening-comparison"><div>'
        + headline
        + _opening_scores(metric)
        + turnover
        + finding
        + "</div>"
        + _boundary_html(metric)
        + "</div>"
    )


def _priority_result(view: ReportView, finding: str) -> str:
    """Point at the first unresolved requirement without changing result order."""
    from invarlock.report_reading import change_boundary, needs_review

    index, metric = min(
        enumerate(view.metrics, 1),
        key=lambda item: (not needs_review(item[1]), not item[1].required),
    )
    parts = [
        f'<p class="scope">{len(view.metrics)} results · {_result_counts(view)} · Scopes may overlap.</p>',
        '<div class="opening-comparison"><div>',
        _opening_scores(metric, index=index),
        finding,
        "</div>",
    ]
    checks = [
        check
        for check in metric.checks
        if check.passed is not True
        or check.reason_id in {"change", "quality", "baseline_quality"}
    ]
    if checks:
        parts.append(
            f'<div class="priority-checks"><strong>{escape(metric.display_name)} · {decision_label(metric.decision)}</strong><dl>'
        )
        for check in checks:
            label, observed, limit = (
                check.display_name,
                check.observed,
                "Required " + check.required,
            )
            # Use the same rounded bound and units as the chart unless they
            # would conceal a difference, or the full judge rule is needed.
            if (
                check.reason_id == "change"
                and (not metric.scores or metric.scores.kind != "rubric")
                and (boundary := change_boundary(metric))
            ):
                label, observed = boundary[0]
                limit = " ".join(boundary[1])
            parts.append(
                f"<div><dt>{escape(label)} · {_status(check)}</dt><dd>{escape(observed)} <span>{escape(limit)}</span></dd></div>"
            )
        parts.append("</dl></div>")
    return "".join(parts) + "</div>"


def _insight_links(view: ReportView) -> str:
    links = []
    if len(view.metrics) > 1:
        links.append('<a href="#all-results">Compare results</a>')
    if view.resources or any(m.cases or m.guidance for m in view.metrics):
        links.append('<a href="#case-review">Cases and resource use</a>')
    for index, metric in enumerate(view.metrics, 1):
        if metric.cases and metric.cases.shortlist:
            links.append(
                f'<a href="#case-shortlist-{index}">Regression test shortlist</a>'
            )
            break
    return "".join(links)


def _opening_findings_html(
    view: ReportView,
    findings: tuple[tuple[str, str], ...],
    *,
    companion: bool = False,
) -> str:
    from invarlock.report_links import lead_link

    if not findings:
        return ""
    rows = []
    links = set()
    for label, detail in findings:
        link = lead_link(view, detail, companion=companion)
        # Both comparison summaries lead to the same case review.
        rows.append(
            f"<strong>{escape(label)} · exploratory</strong> {escape(detail)}"
            + ("" if link in links else link)
        )
        links.add(link)
    style = "readout" if companion else "sensitivity"
    separator = "<br>" if companion else ""
    return f'<p class="{style}">' + separator.join(rows) + "</p>"


def _compact_accuracy_note(view: ReportView, metric: MetricView) -> str:
    from invarlock.report_links import MISSED, filters, jump

    if (
        metric.quality_floor != "absent"
        or not metric.scores
        or metric.scores.kind != "accuracy"
    ):
        return ""
    pairs = metric.match_changes
    missed = (
        pairs.lost + pairs.both_missed if pairs and pairs.both_missed is not None else 0
    )
    caveat = (
        f"<strong>Candidate missed {missed:,} of {escape(metric.count)}.</strong> "
        if missed
        else ""
    )
    missed_link = (
        jump(1, filters(metric.cases, view), MISSED, "Inspect misses")
        if missed and metric.cases
        else ""
    )
    return f'<p class="scope">{caveat}No minimum accuracy required.{missed_link}</p>'


def _assurance_html(view: ReportView) -> str:
    parts = ['<aside class="assurance" aria-labelledby="assurance-heading">']
    parts.append('<h2 id="assurance-heading">What was checked</h2>')
    # Keep the trust boundary visible when the columns stack on small screens.
    recipient_labels = {
        "Independent recipient acceptance",
        "Independent recipient verification",
        "Recipient acceptance",
        "Recipient verification",
    }
    for recipient in (True, False):
        rows = [
            (k, v) for k, v in view.assurance if (k in recipient_labels) == recipient
        ]
        if not rows:
            continue
        # Keep unsigned, unavailable and failed checks in view, including on phones.
        parts.append('<dl class="recipient-status">' if recipient else "<dl>")
        parts.extend(
            f"<div><dt>{escape(k)}</dt><dd>{escape(v)}</dd></div>" for k, v in rows
        )
        parts.append("</dl>")
    if not view.assurance:
        parts.append(f"<p>{_MISSING_ASSURANCE}</p>")
    parts.append("</aside>")
    return "".join(parts)


def _standalone_intro(view: ReportView, *, compact: bool) -> str:
    from invarlock import report_explorer
    from invarlock.report_links import action_link

    e = escape
    identity = comparison_label(view)
    parts = [
        f'<div class="report-heading"><h1>{e(view.title) if view.review else "Model change review"}</h1><p>{"Client review" if view.review else e(view.title)}</p></div>',
        f'<p class="comparison-id"><bdi>{e(identity)}</bdi></p>' if identity else "",
        f'<p class="interpretation-note">{_interpretation_note(view)}</p>'
        if view.review or view.unsigned
        else '<p class="interpretation-note">Generated interpretation · Verify evidence and decide on release separately.</p>',
        _review_context_html(view) if view.review else "",
        f'<section class="hero {_tone(view.decision)}" aria-labelledby="decision"><div class="verdict"><p class="eyebrow">Recorded policy result</p><h2 id="decision">{e(decision_label(view.decision))}</h2>',
    ]
    if view.unsigned:
        parts.append(
            '<p class="scope"><strong>Unsigned local evidence</strong> · Inspect this copy locally.</p>'
        )
    finding = _opening_findings_html(view, report_explorer.opening_findings(view))
    label, step = _recommendation(view)
    recommendation = e(step)
    if not view.review:
        link = action_link(view, step)
        if link not in finding:
            recommendation += link
    action = f'<p class="review-action"><strong>{label}</strong> {recommendation}</p>'
    explanation = f'<p class="decision-summary">{_summary_html(view)}</p>'
    if not compact and (
        not view.metrics
        or not view.summary
        or view.decision
        not in {
            "fail",
            "regression",
            "insufficient_evidence",
        }
    ):
        explanation = (
            f'<p class="result-reading">{e(decision_reading(view.decision))}</p>'
            + explanation
        )
    if len(view.metrics) == 1:
        metric = view.metrics[0]
        parts.append(_opening_comparison(metric, compact=compact, finding=finding))
        if compact:
            if view.decision != "pass":
                parts.append(
                    f'<p class="result-reading">{e(metric.display_explanation)}</p>'
                )
            parts.append(_compact_accuracy_note(view, metric))
    elif len(view.metrics) > 1:
        parts.append(_priority_result(view, finding))
    parts.append(action)
    if compact or len(view.metrics) > 1:
        explanation = (
            '<details class="decision-notes"><summary>Comparison summary</summary>'
            f'<div class="detail-content">{explanation}</div></details>'
        )
    parts.append(explanation)
    if view.metrics:
        parts.append('<nav class="report-jumps" aria-label="Report sections">')
        parts.append(_insight_links(view))
        parts.append(
            '<a href="#results-and-requirements">Inspect checks</a>'
            '<a href="#review-context">View context</a></nav>'
        )
    parts.extend(("</div>", _assurance_html(view), "</section>"))
    parts.append(report_explorer.html(view))
    if not view.review:
        parts.append(_review_context_html(view))
    parts.append(_review_details_html(view))
    support = [
        f'<section class="panel next-steps"><h2>Decision follow-up</h2><p>{e(view.review.next_action)}</p>'
        if view.review
        else f'<details class="next-steps"><summary>Next decision</summary><div class="detail-content"><p>{_UNSIGNED_DECISION if view.unsigned else _NEXT_DECISION}</p>'
    ]
    if view.next_steps and not view.review:
        support.append("<h3>Next steps</h3><ol>")
        support.extend(f"<li>{e(step)}</li>" for step in view.next_steps)
        support.append("</ol>")
    support.append("</section>" if view.review else "</div></details>")
    parts.append(
        '<details class="limits"><summary>Scope and limitations</summary><div class="detail-content"><ul>'
        + "".join(f"<li>{e(n)}</li>" for n in view.limitations)
        + "</ul></div></details>"
        if view.limitations
        else f'<section class="panel"><h2>Scope and limitations</h2><p>{_MISSING_LIMITATIONS}</p></section>'
    )
    parts.extend(support)
    if view.review:
        parts.append(
            '<details class="review-basis"><summary>Review rationale</summary><div class="detail-content">'
            + "".join(
                f"<p><strong>{e(label)}.</strong> {e(value)}</p>"
                for label, value in view.review.basis
            )
            + "</div></details>"
        )
    parts.append(_comparison_details(view))
    return "".join(parts)
