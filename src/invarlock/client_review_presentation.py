"""Decision briefs and recipient instructions kept outside signed evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from invarlock._report.client_results import (
    _case_grid as _case_grid,
)
from invarlock._report.client_results import (
    _case_links as _case_links,
)
from invarlock._report.client_results import (
    _change_plot as _change_plot,
)
from invarlock._report.client_results import (
    _includes_neutral,
    _metric_detail,
    _quick_result,
    _rows,
    _supporting_record,
)
from invarlock._report.client_results import (
    _score_chart as _score_chart,
)
from invarlock._report.client_style import _STYLE
from invarlock.report_explorer import opening_findings, summary_lines
from invarlock.report_facts import is_owner_exception
from invarlock.report_presentation import (
    _BRAND_MARK,
    UNSIGNED_ACTION,
    MatchChanges,
    MetricView,
    ReportView,
    _handoff_footer,
    _handoff_links,
    _opening_findings_html,
    _review_navigation,
    decision_label,
    escape,
    markdown_text,
)
from invarlock.report_reading import (
    change_boundary,
    needs_review,
    observation,
    observed_change,
    range_reading,
    score_caption,
    suggested_action,
)


def _document(title: str, body: str, *, style: str = "") -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'\">"
        f'<title>{escape(title)}</title><style>{_STYLE}{style}</style></head><body><main id="top">{body}</main></body></html>\n'
    )


_STATUS_KEYS = {"Recorded policy result", "Recipient verification"}
_MISSING_INTERPRETATION = "An application-specific interpretation was not supplied. Ask the review owner how these results apply to the intended use."
_Rows = tuple[tuple[str, str], ...]
ReceiptState = Literal[
    "not_supplied", "unverified_attachment", "authenticated_snapshot"
]


@dataclass(frozen=True)
class _ClientContent:
    """Shared selection for print, HTML and Markdown. Keep original result indices."""

    metrics: list[tuple[int, MetricView]]
    more: str
    conditions: _Rows
    owner_detail: _Rows
    facts: dict[str, str]
    essentials: _Rows
    deferred: _Rows
    limits: list[str]
    recipient: str
    authenticated: bool
    receipt_note: str


def brief(
    view: ReportView,
    *,
    digest: str,
    html: bool,
    receipt_state: ReceiptState = "not_supplied",
    full: bool = False,
) -> str:
    """One ordered content model, with full conditions and stable result indices."""
    from invarlock.report_facts import generated_facts

    review = view.review
    assert review is not None
    facts = view.critical_facts or generated_facts(view)
    recipient = dict(facts).get(
        "Recipient verification", "Not performed for this recipient."
    )
    authenticated = receipt_state == "authenticated_snapshot"
    receipt_note = (
        "The retained receipt snapshot was checked against independent expectations. See verification-snapshot.json."
        if authenticated
        else "Not authenticated by packaging. The attached historical receipt has not been checked for this recipient."
        if receipt_state == "unverified_attachment"
        else "No historical receipt supplied."
    )
    indexed = list(enumerate(view.metrics, 1))
    blockers = sorted(((i, m) for i, m in indexed if needs_review(m)), key=_priority)
    others = [(i, m) for i, m in indexed if not needs_review(m)]
    metrics = blockers + (others if full else others[: max(0, 6 - len(blockers))])
    more = (
        f"Showing {len(metrics)} of {len(view.metrics)} measure / test-group results. All results and checks are in the technical appendix."
        if len(metrics) < len(view.metrics)
        else ""
    )
    limits = list(view.limitations)
    limits += [
        "Results cover the recorded tests. Workload performance and safety need separate evidence."
    ]
    if any(m.scores and m.scores.kind == "rubric" for m in view.metrics):
        limits.append(
            "Judge ratings do not establish correctness. Repeated ratings are not extra independent test units."
        )
    if len(view.metrics) > 1:
        limits.append(
            "Overlapping groups cannot be added; separate ranges provide no combined confidence guarantee."
        )
    # Put trust, blockers and requirements before unbounded authored narrative.
    essentials = tuple((k, v) for k, v in facts if k != "Evidence limit")

    owner = dict(view.owner_facts)
    required = {
        "Owner decision state",
        "Intended use",
        "Excluded uses",
        "Decision conditions",
    }
    if not review.decision_state or not required <= owner.keys():
        raise ValueError("a client brief requires explicit owner state and scope")
    conditions = tuple(
        (k, v)
        for k, v in view.owner_facts
        if k
        not in {
            "Authored review date",
            "Review attribution",
            "Owner decision state",
            "Owner next action",
        }
    )
    owner_detail = (
        ("Owner decision state", owner["Owner decision state"]),
        ("Recommendation", review.recommendation),
    ) + review.context
    subject_keys = {k for k, _ in view.subjects}
    deferred = tuple(
        (k, v)
        for k, v in essentials
        if k
        not in _STATUS_KEYS | subject_keys | {"Comparison", "Report snapshot identity"}
        and not k.startswith("Result ")
    )

    content = _ClientContent(
        metrics=metrics,
        more=more,
        conditions=conditions,
        owner_detail=owner_detail,
        facts=dict(essentials) | owner,
        essentials=essentials,
        deferred=deferred,
        limits=limits,
        recipient=recipient,
        authenticated=authenticated,
        receipt_note=receipt_note,
    )
    if html:
        return _client_html(view, content, digest=digest, full=full)
    return _brief_markdown(view, content, digest=digest)


def _brief_markdown(view: ReportView, content: _ClientContent, *, digest: str) -> str:
    review = view.review
    assert review is not None

    clean = markdown_text
    # Keep unbounded commentary and exceptions behind the recorded checks and scope.
    lead_with_owner = (
        len(review.decision) <= 160
        and len(review.next_action) <= 160
        and not is_owner_exception(review.decision_state, view.decision)
    )
    decision = clean(review.decision)
    lines = [
        f"# Decision brief · {clean(review.label)}",
        "",
        f"{clean(view.title)} · {clean(review.byline)}",
        "",
    ]
    action = f"**Next action:** {clean(review.next_action)}"
    if lead_with_owner:
        lines += [f"**Owner decision:** {decision}", "", action, ""]
    lines += ["## Generated facts", ""]
    lines += [
        f"- **{clean(k)}:** {clean(v)}"
        for k, v in content.essentials
        if k in _STATUS_KEYS
    ]
    if len(view.metrics) == 1 and (lead := observation(view.metrics[0])):
        lines += [
            "",
            f"**{clean(lead)}** {clean(range_reading(view.metrics[0], concise=True, include_requirement=False))}",
        ]
    requirements = [
        f"- **{clean(k)}:** {clean(v)}"
        for k, v in content.essentials
        if k.startswith("Result ") and " check:" in k
    ]
    if len(view.metrics) == 1:
        requirements += [
            f"- **{clean(k)}** {clean(v)}" for k, v in change_boundary(view.metrics[0])
        ]
    if requirements:
        lines += ["", "## Requirements", "", *requirements]
    if view.decision_scope:
        lines += ["", clean(view.decision_scope)]
    lines += [
        "",
        "## Scope and conditions"
        if lead_with_owner
        else "## Intended use and owner decision",
        "",
    ]
    lines += [
        f"- **{clean(k)}:** {clean(v)}"
        for k, v in view.owner_facts
        if k == "Owner decision state"
    ]
    lines += [f"- **{clean(k)}:** {clean(v)}" for k, v in content.conditions]
    if not lead_with_owner:
        lines += [f"- **Owner decision:** {decision}", f"- {action}"]
    lines += ["", "## Results at a glance", ""]
    if content.more:
        lines += [content.more, ""]
    for index, m in content.metrics:
        lines += [
            f"### {clean(m.display_name)} / {clean(m.display_scope)}",
            "",
            clean(score_caption(m)),
            "",
            f"- Baseline: {clean(m.baseline)}"
            + (f" · {clean(m.baseline_detail)}" if m.baseline_detail else ""),
            f"- Candidate: {clean(m.candidate)}"
            + (f" · {clean(m.candidate_detail)}" if m.candidate_detail else ""),
            f"- Change: {clean(observed_change(m))} · {clean(decision_label(m.decision))} ({'required' if m.required else 'advisory'})",
            f"- {clean(m.count_label)}: {clean(m.count)}. {clean(m.count_detail)}",
            "",
            *[
                f"- **{clean(k)}** {clean(v)}"
                for k, v in change_boundary(m)
                if len(view.metrics) > 1
            ],
            "",
            clean(range_reading(m)),
            "",
        ]
        if pairs := m.match_changes:
            lines.append(
                f"- Matches lost: {pairs.lost:,} · Matches gained: {pairs.gained:,}"
            )
            if pairs.both_matched is not None and pairs.both_missed is not None:
                lines.append(
                    f"- Both matched: {pairs.both_matched:,} · Both missed: {pairs.both_missed:,}"
                )
            lines.append("")
        if needs_review(m):
            lines += [f"**Suggested follow-up:** {clean(suggested_action(m))}", ""]
        lines += [
            f"[See result {index}: evidence and checks](technical-report.html#metric-result-{index})",
            "",
        ]
    if insights := summary_lines(view):
        lines += [
            "## Exploratory observations",
            "",
            "The recorded policy result is unchanged.",
            "",
        ]
        lines += [f"- **{clean(k)}** {clean(v)}" for k, v in insights]
        lines += [
            "",
            "[Inspect cases in this report](technical-report.html#case-review)",
            "",
        ]
    lines += [
        "<details><summary>Analysis and evidence</summary>",
        "",
        clean(view.summary),
        "",
    ]
    lines += [
        f"- **{clean(k)}:** {clean(v)}"
        for k, v in view.subjects + content.owner_detail[1:]
    ]
    lines += [
        f"- **{clean(k)}:** {clean(v)}"
        for k, v in content.essentials
        if k.startswith("Result ") and " check:" not in k
    ]
    lines += ["## Decision limits", ""] + [f"- {clean(v)}" for v in content.limits]
    lines += [
        "",
        "## Recipient check",
        "",
        content.receipt_note,
        "",
    ]
    if review.summary:
        lines += ["## Decision rationale", ""]
        lines += [f"- **{clean(k)}:** {clean(v)}" for k, v in review.summary]
    else:
        lines += [clean(_MISSING_INTERPRETATION), ""]
    lines += ["", "## Evidence record", ""]
    lines += [f"- **{clean(k)}:** {clean(v)}" for k, v in content.deferred]
    if "Report snapshot identity" in content.facts:
        lines += [
            "",
            f"Report snapshot identity: {clean(content.facts['Report snapshot identity'])}",
        ]
    lines += [
        "",
        f"Evidence statement identity (not approval): {digest}",
        "",
        "</details>",
        "",
        _handoff_links(view, markdown=True),
        "",
    ]
    return "\n".join(lines)


def _entries(rows: _Rows) -> str:
    return "".join(
        f'<dl class="entry"><dt>{escape(k)}</dt><dd>{escape(v)}</dd></dl>'
        for k, v in rows
    )


def _owner_html(view: ReportView, content: _ClientContent) -> tuple[str, str]:
    """Keep long decisions and exceptions with their scope before the next action."""
    review = view.review
    assert review is not None
    conditions = content.conditions
    e = escape
    is_exception = is_owner_exception(review.decision_state, view.decision)
    use_headline = len(review.decision) <= 160 and not is_exception
    if use_headline:
        title, subtitle = review.decision, view.title
    else:
        title = view.title
        subtitle = "Owner exception" if is_exception else "Decision brief"
        conditions = (("Owner decision", review.decision),) + conditions
    if is_exception:
        conditions = (
            ("Decision status", content.facts["Owner decision state"]),
        ) + conditions
    else:
        conditions = tuple(
            ("Owner scope", f"{review.decision_state.capitalize()} · {v}")
            if k == "Intended use"
            else (k, v)
            for k, v in conditions
        )
    action = (
        f'<div class="action"><strong>Next action</strong>{e(review.next_action)}</div>'
    )
    heading = (
        f'<h1>{e(title)}</h1><div class="subhead"><span>{e(subtitle)}</span>'
        f"<span>{e(review.byline)}</span></div>"
    )
    follow_up = _entries(conditions)
    if use_headline:
        return f'<div class="decision"><div>{heading}</div>{action}</div>', follow_up
    return heading, follow_up + action


def _recipient_html(view: ReportView, content: _ClientContent) -> str:
    trust = (
        content.recipient
        if content.authenticated
        else "Not performed for this recipient."
    )
    if view.unsigned:
        trust += " Unsigned local evidence. A signed copy is required."
    if content.authenticated:
        trust += " Current authorization and freshness are unconfirmed."
    guide = (
        f'<a class="screen-only" href="verification.html">{"How to request signed evidence" if view.unsigned else "How to verify"}</a>'
        if any(target == "verification.html" for _, target in view.handoff_links)
        else ""
    )
    return f'<div class="recipient"><p><strong>Recipient verification</strong> {escape(trust)}</p>{guide}</div>'


def _supporting_html(
    view: ReportView,
    content: _ClientContent,
    *,
    current: str,
    identities: str,
    full: bool,
) -> str:
    review = view.review
    assert review is not None
    e = escape
    rationale = (
        _entries(review.summary)
        if review.summary
        else f'<p class="scope">{e(_MISSING_INTERPRETATION)}</p>'
    )
    owner = rationale + _rows(content.owner_detail)
    navigation = _handoff_links(view, omit=(current, "verification.receipt.json"))
    attachments = _handoff_links(
        view,
        omit=(
            "brief.html",
            "review.html",
            "technical-report.html",
            "verification.html",
            "changes.html",
            "policy.html",
        ),
    )
    facts = tuple((k, v) for k, v in content.essentials if k.startswith("Result "))
    tools = (
        '<details><summary>Generated facts</summary><div class="detail">'
        f"{attachments}<p>{e(content.receipt_note)}</p>"
        f"{_rows(facts + content.deferred)}{identities}</div></details>"
        f'<nav aria-label="Review package">{navigation}</nav>'
    )
    limits = "<ul>" + "".join(f"<li>{e(v)}</li>" for v in content.limits) + "</ul>"
    if full:
        basis = (
            '<details class="support print-open"><summary>Review basis</summary>'
            '<div><section class="basis"><h2>Review basis</h2>'
            f"{_rows(review.basis)}</section></div></details>"
            if review.basis
            else ""
        )
        return (
            f"<h2>Decision rationale</h2>{owner}{basis}"
            f"{_supporting_record(view, content.metrics)}"
            f'<h2>Scope and limitations</h2>{limits}<div class="tools">{tools}</div>'
        )

    details = "".join(
        _metric_detail(m)
        + f'<a href="technical-report.html#metric-result-{i}">See result {i}: evidence and checks</a>'
        for i, m in content.metrics
    )
    return (
        '<div class="tools"><details><summary>Results at a glance</summary><div class="detail">'
        f"<p>{e(view.summary)}</p>{_rows(view.subjects)}{details}{limits}</div></details>"
        '<details><summary>Decision rationale</summary><div class="detail">'
        f"{owner}</div></details>{tools}</div>"
        f'<section class="paper"><h2>Decision rationale</h2>{rationale}</section>'
    )


def _client_html(
    view: ReportView, content: _ClientContent, *, digest: str, full: bool
) -> str:
    review = view.review
    assert review is not None
    e = escape
    current = "review.html" if full else "brief.html"
    heading, follow_up = _owner_html(view, content)
    single = len(view.metrics) == 1
    policy = ""
    if (
        not single
        or not view.metrics[0].required
        or view.metrics[0].decision != view.decision
    ):
        policy = f"<h2>Recorded policy result · {decision_label(view.decision)}</h2><p>{e(view.summary)}</p>"
    if not view.metrics:
        policy += "<p>No metric results supplied.</p>"
    if view.decision_scope:
        policy += f"<p>{e(view.decision_scope)}</p>"
    results = "".join(
        _quick_result(m, multiple=not single, mode="review" if full else "owner")
        for _, m in content.metrics
    )

    identities = (
        f'<strong>Evidence statement</strong><div class="identity">{e(digest)}</div>'
    )
    if snapshot := content.facts.get("Report snapshot identity"):
        identities += (
            f'<strong>Report snapshot</strong><div class="identity">{e(snapshot)}</div>'
        )
    insights = ""
    leads = opening_findings(view)
    finding = _opening_findings_html(view, leads, companion=True)
    if findings := summary_lines(view, shown=tuple(detail for _, detail in leads)):
        insights = (
            '<details class="support"><summary>Case changes and resource use</summary><div>'
            + "<p>The recorded policy result is unchanged.</p>"
            + _rows(tuple(findings))
            + '<a href="technical-report.html#case-review">Inspect cases in this report</a></div></details>'
        )
    body = (
        f'<header class="masthead">{_BRAND_MARK}InvarLock<span class="family">{e(review.label)}</span></header>'
        + _review_navigation(view, current)
        + heading
        + _recipient_html(view, content)
        + f'<section aria-label="Recorded policy result" class="{"single" if single else "multi"}">'
        + policy
        + finding
        + results
        + (f'<p class="scope">{content.more}</p>' if content.more else "")
        + "</section>"
        + follow_up
        + insights
        + _supporting_html(
            view, content, current=current, identities=identities, full=full
        )
        + '<footer class="identity-block paper">Use the companion package for the original evidence and verification instructions.'
        + identities
        + "</footer>"
        + _handoff_footer(view)
    )
    document = "Full review" if full else "Release decision"
    return _document(f"{document} · {view.title}", body)


def _page_start(view: ReportView, current: str, label: str) -> str:
    return (
        f'<header class="masthead">{_BRAND_MARK}InvarLock<span class="family">{label}</span></header>'
        + _review_navigation(view, current)
        + f'<p class="scope">{escape(view.title)}</p>'
    )


def answer_page(view: ReportView, changes: MatchChanges) -> str:
    from invarlock.client_review_answers import ANSWER_STYLE, answer_matrix

    regression = any(
        metric.decision == "regression" and metric.match_changes == changes
        for metric in view.metrics
    )

    return _document(
        "Changed answers · " + view.title,
        _page_start(view, "changes.html", "Changed answers")
        + answer_matrix(changes, regression=regression)
        + _handoff_footer(view),
        style=ANSWER_STYLE,
    )


def policy_page(view: ReportView) -> str:
    """Show the original requirement, uncertainty and coverage for every result."""
    heading = escape(decision_label(view.decision))
    if len(view.metrics) == 1:
        metric = view.metrics[0]
        if (
            view.decision == "pass"
            and metric.required
            and not needs_review(metric)
            and change_boundary(metric)
            and _includes_neutral(metric)
        ):
            heading = "The change cleared the limit. <em>An improvement remains uncertain.</em>"
    body = (
        _page_start(view, "policy.html", "Recorded policy")
        + f"<h1>{heading}</h1>"
        + (
            f'<p class="lead">{escape(view.decision_scope)}</p>'
            if view.decision_scope
            else ""
        )
        + '<section class="single policy-results" aria-label="Recorded policy result">'
    )
    if not view.metrics:
        body += f"<p>{escape(view.summary)}</p><p>No metric results supplied.</p>"
    for index, m in sorted(enumerate(view.metrics, 1), key=_priority):
        body += (
            _quick_result(m, multiple=len(view.metrics) > 1, mode="policy")
            + f'<p class="scope">{escape(m.count_detail)}</p>'
            + f'<p class="screen-only"><a href="technical-report.html#metric-result-{index}">Inspect result {index} and its checks</a></p>'
        )
    body += "</section>" + _handoff_footer(view)
    return _document("Policy check · " + view.title, body)


def _priority(pair: tuple[int, MetricView]) -> int:
    m = pair[1]
    return (0 if m.required else 1) if needs_review(m) else 2


def _verification_status(view: ReportView) -> str:
    status = dict(view.critical_facts)["Recipient verification"]
    receipt = next(
        (
            (label, url)
            for label, url in view.handoff_links
            if url == "verification.receipt.json"
        ),
        None,
    )
    attachment = (
        f'<a href="verification.receipt.json">{escape(receipt[0])}</a>'
        if receipt
        else "No historical receipt supplied."
    )
    checks = tuple(
        (k, v)
        for k, v in view.assurance
        if k
        in {
            "Signing",
            "Replay and scoring",
            "Bundle integrity",
            "Receipt authentication time",
        }
    )
    return (
        '<div class="verify-state"><section><h2>Recipient verification</h2>'
        f'<p>{escape(status)}</p><p><a href="#inputs">{"Request signed evidence" if view.unsigned else "Check with independent inputs"}</a></p></section>'
        "<div>"
        + _rows(checks)
        + f'<dl class="fact-row"><dt>Receipt</dt><dd>{attachment}</dd></dl>'
        + f'<dl class="fact-row"><dt>Recorded policy</dt><dd>{escape(decision_label(view.decision))}</dd></dl></div></div>'
    )


def verification_guide(
    kind: str,
    *,
    version: str,
    decision: str,
    html: bool,
    view: ReportView | None = None,
) -> str:
    profiles = {
        "runtime": "Native trust-inputs profile: approved policy, evidence signer, baseline and candidate artifact identities, schedule, runtime identities, and request digest when required. The profile contains your verifier identity and private-key path.",
        "captured": "Captured trust-inputs-v2 profile: approved policy, evidence signer, complete baseline and candidate run digests and request digest. The profile contains your verifier identity and private-key path.",
        "judge": "Judge recipient policy: independently approved signer, intended candidate and all required plan, measurement, run and policy bindings. Supply your own verifier signing key and identity separately below.",
        "evidence_set": "Composition recipient policy: approved index digest, shared-input bindings, and independently maintained captured and judge recipient profiles. The captured profile supplies the verifier key and identity for the component receipts.",
    }
    outcomes = {
        "runtime": (
            "Integrity checks passed and the policy rejected the comparison.",
            "Exit 4 indicates a format error. Exit 6 indicates an integrity failure.",
        ),
        "captured": (
            "Integrity checks passed and the policy rejected the result, possibly due to insufficient evidence.",
            "Exit 4 indicates a structural or contract error. Exit 6 indicates a binding or source integrity failure.",
        ),
        "judge": (
            "The verified result may be adverse, inconclusive or advisory.",
            "Exit 4 means verification failed. Check authentication and replay.",
        ),
        "evidence_set": (
            "Both components verified and at least one required result was adverse or inconclusive.",
            "Exit 4 means verification failed. Check authentication, replay and shared input identity.",
        ),
    }
    adverse, failure = outcomes[kind]
    results = (
        (
            "Accepted",
            "Exit 0 confirms acceptance under your inputs. It grants no release approval.",
        ),
        (
            "Not accepted",
            f"Exit 7 means verification completed without acceptance. {adverse}",
        ),
        ("Verification failed", failure),
    )
    recorded = f"Recorded result · {decision_label(decision)}."
    follow_up = "Check the JSON for details. Investigate any other error."
    result_heading = "4. Read the JSON result"
    setup = f'python -m pip install "invarlock=={version}"\ninvarlock --version'
    command = """(
  : "${TRUST_PROFILE:?Set an absolute path to your independently approved trust profile}"
  : "${RESULT_DIR:?Set a new absolute result directory outside this package}"
"""
    if kind == "judge":
        command += """  : "${VERIFIER_KEY:?Set the absolute path to your private verifier key outside this package}"
  : "${VERIFIER_IDENTITY:?Set your approved verifier identity}"
"""
    command += '''  mkdir "$RESULT_DIR" || exit 1
  verify_status=0
  invarlock verify ./evidence --trust-profile "$TRUST_PROFILE" \\
    --receipt "$RESULT_DIR/verification.receipt.json"'''
    if kind == "judge":
        command += ''' \\
    --verifier-signing-key "$VERIFIER_KEY" --verifier-identity "$VERIFIER_IDENTITY"'''
    command += """ \\
    --json > "$RESULT_DIR/verification.result.json" || verify_status=$?
  printf 'Verification exit code: %s\\n' "$verify_status"
  exit "$verify_status"
)"""
    sections = [
        (
            "1. Install the matching version",
            "Use Python 3.12 or later. For an approved candidate wheel, install it directly and retain its digest. No model access is needed.",
            setup,
        ),
        (
            "2. Set independent inputs",
            profiles[kind]
            + " Set TRUST_PROFILE to the approved profile and RESULT_DIR to a new directory. Use absolute paths outside this package. Keep verifier and evidence signing keys separate.",
            None,
        ),
        (
            "3. Verify the evidence",
            "Run from the extracted folder containing brief.html and evidence/. Existing result directories are refused.",
            command,
        ),
        (
            result_heading,
            " ".join((recorded, *(detail for _, detail in results), follow_up)),
            None,
        ),
        (
            "What to keep",
            "Retain the unchanged package, result, receipt, approved input identities and separate owner decision. Treat historical receipts as unverified unless independently checked. Check the scope and date in verification-snapshot.json when present."
            + (
                " The combined result is not a new signed attestation. Each component receipt retains its own scope."
                if kind == "evidence_set"
                else ""
            ),
            None,
        ),
        (
            "Troubleshooting",
            "Stop on missing keys, mismatched identities or invalid signatures. Obtain approved inputs independently. Never copy trust settings from the submitted evidence. Ask your technical owner about incompatible versions or unsupported replay requirements.",
            None,
        ),
    ]
    heading = "Verify this client package"
    if view and view.unsigned:
        heading = "Unsigned local evidence"
        sections = [
            (
                "1. Inspect this copy locally",
                recorded
                + " This package contains unsigned evidence. Use the technical appendix to inspect results. Independent recipient verification is unavailable for this copy.",
                None,
            ),
            (
                "2. Request signed evidence",
                UNSIGNED_ACTION
                + (
                    " Every component of a combined set must be signed. Ask for a new set and independently approved index."
                    if kind == "evidence_set"
                    else ""
                ),
                None,
            ),
            (
                "3. Check the new package",
                "Follow the recipient guide in the new signed package. Obtain approved trust inputs independently. Keep any historical receipt with its original evidence. Verification cannot grant release approval.",
                None,
            ),
        ]
    if not html:
        return (
            f"# {heading}\n\n"
            + "\n\n".join(
                f"## {title}\n\n{text}" + (f"\n\n```sh\n{code}\n```" if code else "")
                for title, text, code in sections
            )
            + "\n"
        )
    body = (
        _page_start(view, "verification.html", "Recipient guide")
        if view
        else f'<header class="masthead">{_BRAND_MARK}InvarLock<span class="family">Recipient guide</span></header>'
    ) + f"<h1>{heading}</h1>"
    if view:
        body += _verification_status(view)
    body += '<nav><a href="verification.md">Plain-text guide</a></nav>'
    for title, text, code in sections:
        if not title[0].isdigit():
            body += f'<details class="print-open"><summary>{escape(title)}</summary><div>{escape(text)}</div></details>'
            continue
        anchor = ' id="inputs"' if title.startswith("2.") else ""
        body += f"<section{anchor}><h2>{escape(title)}</h2>"
        if title == result_heading:
            body += f'<p>{escape(recorded)}</p><dl class="outcomes">'
            body += "".join(
                f"<div><dt>{escape(label)}</dt><dd>{escape(detail)}</dd></div>"
                for label, detail in results
            )
            body += f"</dl><p>{escape(follow_up)}</p>"
        else:
            body += f"<p>{escape(text)}</p>"
        if code:
            label = (
                "Show installation commands"
                if code == setup
                else "Show verification command"
            )
            body += f'<details class="print-open"><summary>{label}</summary><div><p class="scope screen-only"><strong>Copy command</strong> · Select the block and copy the full text.</p><pre><code tabindex="0">{escape(code)}</code></pre></div></details>'
        body += "</section>"
    if view:
        body += _handoff_footer(view)
    return _document(heading, body)
