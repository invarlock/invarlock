"""Static report summaries with progressive, offline case navigation."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from functools import partial
from typing import TYPE_CHECKING

from invarlock import report_links as links
from invarlock.report_data import retest, selected_cases
from invarlock.report_reading import needs_review
from invarlock.report_resources import missing_resources

if TYPE_CHECKING:
    from invarlock.report_distributions import Distribution
    from invarlock.report_insights import Case, CaseReview
    from invarlock.report_presentation import MetricView, ReportView


_Filters = dict[str, tuple[int, ...]]


def interactive(view: ReportView, metric: MetricView) -> bool:
    # Small unchanged comparisons still need navigation for an adverse slice.
    review = metric.cases
    if not review or not review.population:
        return False
    return (
        len(review.population) > 50
        or bool(review.linked_notes)
        or bool(review.groups and view.case_comparisons)
        or any(m.name == metric.name and needs_review(m) for m in view.metrics)
        or bool(review.variable)
        or any(
            c.outcome != "Unchanged"
            or (not review.reconciled and c.baseline != "—")
            or c.output
            or c.detail
            or c.sensitive
            for c in review.population
        )
    )


def _label(metric: MetricView) -> str:
    return metric.display_name + (
        " · " + metric.display_scope if metric.scope != "overall" else ""
    )


def _counts(metric: MetricView) -> str:
    assert metric.cases
    pairs = metric.match_changes
    if pairs and pairs.both_missed is not None:
        return f"{pairs.gained:,} gained · {pairs.lost:,} lost · {pairs.both_matched:,} both matched · {pairs.both_missed:,} both missed"
    return metric.cases.summary


_GROUP_SCOPE = "These groups have above-average regression rates and may overlap. Wilson ranges assume independent cases and do not adjust for group selection or multiple comparisons. Check them on independent cases."
_ALIAS_NOTE = "Answer and field numbers are local labels. Text spans skip the common prefix and suffix. Original values stay in the evidence."
_OUTLIERS = "Outliers lie more than 1.5 times the interquartile range beyond either quartile. Check the original measurements before excluding any case."
_SHORTLIST = links.SHORTLIST


def reading(metric: MetricView) -> tuple[str, ...]:
    cases = metric.cases
    if not cases:
        return metric.guidance
    return tuple(
        s
        for s in (
            _counts(metric),
            cases.highlight,
            *cases.transitions,
            *cases.notes,
            *metric.guidance,
        )
        if s
    )


def _case_change(view: ReportView) -> tuple[str, str] | None:
    for metric in view.metrics:
        if metric.cases and metric.cases.highlight:
            return "Scoring sensitivity", metric.cases.highlight
    for metric in view.metrics:
        if metric.cases and metric.cases.transitions:
            return f"Repeated change · {_label(metric)}", metric.cases.transitions[0]
    return None


def opening_findings(view: ReportView) -> tuple[tuple[str, str], ...]:
    """Keep the current diagnostic alongside judge and comparison summaries."""
    current = []
    for metric in view.metrics:
        if metric.cases and metric.cases.rating_summary:
            current.append(("Judge ratings", metric.cases.rating_summary))
            break
    if change := _case_change(view):
        current.append(change)
    earlier: list[tuple[str, str]] = []
    for item in view.case_comparisons:
        target = earlier if item.previous_digest else current
        target.append((item.title, item.summary))
    if not current:
        for metric in view.metrics:
            if metric.cases and metric.cases.patterns:
                current.append(
                    (f"Check this group · {_label(metric)}", metric.cases.findings[0])
                )
                break
    return tuple(earlier + current)


def first_check(view: ReportView) -> str:
    """Only suggest a case investigation relevant to the recorded decision."""
    for metric in view.metrics:
        if not metric.required or metric.decision != view.decision:
            continue
        if (
            view.decision in {"fail", "regression", "pass"}
            and metric.cases
            and metric.cases.action
        ):
            return metric.cases.action
        if view.decision == "insufficient_evidence" and metric.guidance:
            # A judge's count is context. Prefer the corresponding design advice.
            return next(
                (
                    s
                    for s in metric.guidance
                    if not s.startswith("Complete independent units ·")
                ),
                metric.guidance[0],
            )
    return ""


def _quality(view: ReportView) -> dict[int, MetricView]:
    measured = {r.key: r for r in view.resources if r.key}
    return {
        i: m
        for i, m in enumerate(view.metrics, 1)
        if m.cases
        and (
            m.measurement_key not in measured
            or (
                measured[m.measurement_key].change == "Unavailable"
                and m.change != "Unavailable"
            )
        )
    }


def _examples(cases: CaseReview) -> tuple[Case, ...]:
    if cases.shortlist:
        return tuple(c for c, _ in cases.shortlist if c.output)
    return tuple(c for c in cases.cases if c.output)[:2]


def _differences(c: Case) -> tuple[tuple[str, str, str], ...]:
    assert c.output
    return (("Output", c.output.before, c.output.after), *c.output.edits)


def _timing(view: ReportView) -> str:
    if any(r.timing_reversal for r in view.resources):
        return "Mean latency and the majority of pairs moved in opposite directions. Check the largest timing changes and repeat under comparable conditions."
    return ""


def _outliers(view: ReportView) -> bool:
    return any(r.paired and r.paired.extremes for r in view.resources) or any(
        m.cases and m.cases.scores and m.cases.scores.extremes for m in view.metrics
    )


def _metric_lines(
    metric: MetricView, shown: tuple[str, ...]
) -> Iterator[tuple[str, str]]:
    cases = metric.cases
    ratings = cases.judge_consistency if cases else None
    separate = ratings.notes() if ratings else ()
    lines = [
        line for line in reading(metric) if line not in shown and line not in separate
    ]
    if lines:
        yield _label(metric), ". ".join(s.rstrip(".") for s in lines) + "."
    for line in separate:
        title, _, detail = line.partition(" · ")
        yield title, detail
    if not cases:
        return
    if cases.scores:
        yield "Paired changes", cases.scores.summary
    if cases.concentrations:
        for label in cases.findings:
            if label not in shown:
                yield "Affected group", label
        yield "Group limits", _GROUP_SCOPE
    if cases.action and cases.action not in shown:
        yield "Investigate", cases.action
    if cases.shortlist:
        yield (
            _SHORTLIST,
            " · ".join(f"{c.key} ({reason})" for c, reason in cases.shortlist),
        )


def _resource_lines(view: ReportView, repeat_scores: bool) -> Iterator[tuple[str, str]]:
    if view.resources and repeat_scores:
        for metric in _quality(view).values():
            yield (
                _label(metric),
                f"{metric.baseline} → {metric.candidate} ({metric.change})",
            )
    for r in view.resources:
        yield r.name, f"{r.baseline} → {r.candidate} · {r.change} · {r.source}"
        if r.issues:
            yield r.name + " · affected cases", r.gap_examples
        if r.paired:
            yield r.name + " by case", r.paired.directions + " · " + r.paired.summary
    if timing := _timing(view):
        yield "Timing check", timing
    if _outliers(view):
        yield "Outlier rule", _OUTLIERS
    if missing := missing_resources(view.resources):
        yield "Coverage", missing


def summary_lines(
    view: ReportView,
    *,
    show_examples: bool = True,
    shown: tuple[str, ...] = (),
    repeat_scores: bool = True,
) -> list[tuple[str, str]]:
    result = []
    for item in view.case_comparisons:
        if item.summary not in shown:
            result.append((item.title, item.summary))
        result.append(("Scope", item.note))
        if item.groups:
            counts = " · ".join(f"{name} {len(ids):,}" for name, ids in item.groups)
            result.append(("Cases", counts))
        if item.previous_digest:
            result.append(("Earlier evidence", item.previous_digest))

    has_examples = False
    for metric in view.metrics:
        result.extend(_metric_lines(metric, shown))
        if show_examples and metric.cases:
            for case in _examples(metric.cases)[:2]:
                changes = " · ".join(
                    f"{label} {a} → {b}" for label, a, b in _differences(case)
                )
                result.append((f"Compare {case.key}", changes))
                has_examples = True
    if has_examples:
        result.append(("Reading differences", _ALIAS_NOTE))
    if result or view.resources:
        result.extend(_resource_lines(view, repeat_scores))
    return result


def markdown(view: ReportView) -> list[str]:
    from invarlock.report_presentation import markdown_text as clean

    lines = summary_lines(view, show_examples=False)
    if not lines:
        return []
    result = [
        "## What changed across cases",
        "",
        "Exploratory observations. These do not change the recorded decision.",
        "",
    ]
    if selected := selected_cases(view):
        result += ["### Selected cases", ""]
        result.extend(
            f"- {clean(name)} · {clean(row.key)} · {row.outcome} · {row.baseline} → {row.candidate} {clean(row.detail)}"
            for name, row in selected
        )
        result += [""]
    result.extend(f"- **{clean(name)}** {clean(body)}" for name, body in lines)
    for metric in view.metrics:
        cases = metric.cases
        if cases:
            result += [
                "",
                f"**{clean(_label(metric))}** · First {min(5, len(cases.cases))} of {cases.total:,} cases, losses and missing results first.",
                "",
            ]
            result.extend(
                f"- {clean(c.key)} · {c.outcome} · {c.baseline} → {c.candidate} {c.detail}".rstrip()
                for c in cases.cases[:5]
            )
            if examples := _examples(cases):
                result.extend(
                    [
                        "",
                        _ALIAS_NOTE,
                        "",
                        "| Case | Difference | Baseline | Candidate |",
                        "| --- | --- | --- | --- |",
                    ]
                )
                for c in examples:
                    result.extend(
                        f"| {clean(c.key)} | {label} | {a} | {b} |"
                        for label, a, b in _differences(c)
                    )
    return result + [""]


def _cases(
    cases: CaseReview,
    view: ReportView,
    metric: MetricView,
    index: int,
    filters: _Filters,
    *,
    indexed: bool,
) -> str:
    runs = view.captured_runs
    from invarlock.report_presentation import escape, visible_controls

    if not indexed:
        # A short list of identical, unscored outputs has no outcomes to filter.
        preview = ", ".join(c.key for c in cases.cases[:5])
        return f'<p class="scope">First {min(5, len(cases.cases))} case IDs · {escape(preview)}</p>'
    rows = [
        (
            visible_controls(c.key),
            c.outcome,
            c.baseline,
            c.candidate,
            c.detail,
            c.output,
            c.delta if c.delta is not None and math.isfinite(c.delta) else None,
        )
        for c in cases.population
    ]
    info = {
        "metric": metric.name,
        "scope": metric.scope,
        "total": cases.total,
        "comparison": dict(view.identity).get("Comparison"),
        "evidence_digest": view.evidence_digest or None,
        "runs": list(runs or ()),
    }
    data = json.dumps(
        [rows, list(filters.items()), info],
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    originals = ""
    if (
        runs
        and any(c.output for c in cases.population)
        and all(visible_controls(c.key) == c.key for c in cases.population)
    ):
        from invarlock.captured_contracts import PAYLOAD_LIMIT

        originals = (
            f'<div class="originals" hidden data-baseline="{escape(runs[0])}" data-candidate="{escape(runs[1])}" data-limit="{PAYLOAD_LIMIT}">'
            '<label>View original answers locally <input type="file" multiple accept=".json"></label>'
            '<button type="button" hidden>Clear originals</button>'
            '<p class="scope" aria-live="polite">To reveal text in Compare outputs, select baseline.json and subject.json from the evidence records folder. Both stay in this browser.</p></div>'
        )
    preview = " · ".join(f"{c.key} ({c.outcome})" for c in cases.cases[:5])
    limit = (
        f"All {len(rows):,} cases are searchable. "
        if len(rows) > len(cases.cases)
        else ""
    )
    return (
        f'<details class="case-browser" id="cases-{index}"><summary>Inspect cases in this report</summary>'
        f'<p class="scope">{limit}Losses and missing results first, then other outcomes. IDs are sorted within each outcome.</p>'
        f'<p class="case-preview">First {min(5, len(rows))} · {escape(preview)}</p>'
        f"<template>{escape(data, quote=False)}</template>"
        '<div class="case-index" hidden><div class="case-options">'
        '<label>Case ID or detail<input type="search" autocomplete="off" placeholder="Find a case"></label>'
        '<label>Outcome<select><option value="">All outcomes</option></select></label>'
        '<label>Group<select><option value="">All cases</option></select></label>'
        "<label>Sort by<select><option>Priority</option><option>Case ID</option><option>Largest absolute change</option></select></label></div>"
        '<div class="case-nav"><button type="button" class="reset">Reset filters</button>'
        '<button type="button" class="export">Download cases (JSON)</button>'
        '<span class="scope">IDs and measurements only. Select a case and use the up and down arrow keys to move.</span></div>'
        f"{originals}"
        "<table><thead><tr><th>Case ID</th><th>Outcome</th><th>Baseline</th><th>Candidate</th><th>Detail</th></tr></thead><tbody></tbody></table>"
        '<div class="case-pages"><span role="status" aria-live="polite" aria-atomic="true"></span>'
        '<button type="button">Previous</button><button type="button">Next</button>'
        '<label>Page <input type="number" value="1" min="1" step="1"></label></div></div></details>'
    )


def _plot(name: str, data: Distribution) -> str:
    from invarlock.report_presentation import escape as e

    n = sum(v for _, v in data.counts)
    segments = "".join(
        f'<span style="width:{v / n * 100:.6f}%"></span>' for _, v in data.counts
    )
    labels = "".join(f"<span>{e(label)}</span>" for label in data.labels)
    return (
        f'<figure class="paired"><figcaption><strong>{e(name)}</strong> · Paired changes</figcaption>'
        f'<div class="bars" aria-hidden="true">{segments}</div>'
        f'<div class="bar-key">{labels}</div>'
        f"<p>{e(data.summary)}</p></figure>"
    )


def _picks(cases: CaseReview, index: int) -> str:
    from invarlock.report_presentation import escape as e

    examples = _examples(cases)
    if not cases.shortlist and not examples:
        return ""
    title = _SHORTLIST if cases.shortlist else "Output changes"
    rows = cases.shortlist or tuple((c, c.outcome) for c in examples)
    parts = [
        f'<details class="case-picks" id="case-shortlist-{index}"><summary>{title} · {len(rows)}</summary>'
    ]
    if cases.shortlist:
        parts.append(
            "<p>Keep these IDs for targeted checks. Rerun the full schedule for a release decision.</p>"
        )
    if examples:
        parts.append(f'<p class="scope">{_ALIAS_NOTE}</p>')
    parts.append(
        '<table class="diffs"><thead><tr><th>Case and reason</th><th>Baseline</th><th>Candidate</th></tr></thead>'
    )
    positions = {row.key: i for i, row in enumerate(cases.population, 1)}
    for c, reason in rows:
        link = (
            f' <a class="case-link" href="#cases-{index}?r={positions[c.key]}">Inspect</a>'
            if c.key in positions
            else ""
        )
        parts.append(
            f'<tbody><tr><th scope="row"><bdi class="case-key">{e(c.key)}</bdi>{link}<small>{e(reason)}</small></th><td>{e(c.baseline)}</td><td>{e(c.candidate)}</td></tr>'
        )
        if c.output:
            parts.extend(
                f'<tr><th scope="row">{e(label)}</th><td>{e(a)}</td><td>{e(b)}</td></tr>'
                for label, a, b in _differences(c)
            )
        parts.append("</tbody>")
    return "".join(parts) + "</table></details>"


def _comparisons_html(view: ReportView) -> tuple[list[str], dict[int, _Filters]]:
    from invarlock.report_presentation import escape as e

    # Comparison links and panels must use the same ordered groups per metric.
    filters: dict[int, _Filters] = {}
    parts = []
    for item in view.case_comparisons:
        parts.append(
            f'<h3>{e(item.title)}</h3><p>{e(item.summary)}</p><p class="scope">{e(item.note)}</p>'
        )
        if item.groups:
            targets = []
            for i, m in enumerate(view.metrics, 1):
                if not m.cases or not item.applies_to(m):
                    continue
                if i not in filters:
                    filters[i] = links.filters(m.cases, view)
                targets.append((i, m.display_name))
            parts.append('<ul class="case-paths">')
            for label, ids in item.groups:
                cases = "".join(
                    links.jump(
                        i,
                        filters[i],
                        label,
                        name if len(targets) > 1 else "Inspect cases",
                    )
                    for i, name in targets
                )
                parts.append(
                    f"<li><strong>{len(ids):,}</strong> {e(label)}{cases}</li>"
                )
            parts.append("</ul>")
        if item.previous_digest:
            parts.append(
                f'<p class="scope">Earlier evidence · <code>{e(item.previous_digest)}</code></p>'
            )
    return parts, filters


def _case_notes_html(cases: CaseReview, index: int, filters: _Filters) -> list[str]:
    from invarlock.report_presentation import escape as e

    jump = partial(links.jump, index, filters)
    parts = []
    for j, transition in enumerate(cases.transitions):
        parts.append(
            f"<p>{e(transition)}{jump(links.REPEATED if j == 0 else links.TRANSITION)}</p>"
        )
    ratings = cases.judge_consistency
    separate = ratings.notes() if ratings else ()
    for note in cases.notes:
        if note in separate:
            continue
        target = links.note_target(cases, note)
        link = jump(target)
        if target == "Latency · regressions":
            link += jump(links.SLOWER, "Inspect slower losses")
        parts.append(f"<p>{e(note)}{link}</p>")
    if separate:
        parts.append('<h4>Judge consistency</h4><dl class="judge-consistency">')
        for note in separate:
            title, _, detail = note.partition(" · ")
            link = jump(links.note_target(cases, note))
            parts.append(f"<div><dt>{e(title)}</dt><dd>{e(detail)}{link}</dd></div>")
        parts.append("</dl>")
    if cases.scores:
        parts.append(_plot("Score", cases.scores))
    if cases.concentrations:
        parts.append("<p><strong>Concentrations of regressions</strong></p><ul>")
        for group, label in zip(cases.concentrations, cases.findings, strict=True):
            link = jump(group.label + " · losses", "Inspect losses")
            parts.append(f"<li>{e(label)}{link}</li>")
        parts.append(f'</ul><p class="scope">{_GROUP_SCOPE}</p>')
    return parts


def _metric_html(
    view: ReportView,
    metric: MetricView,
    index: int,
    filters: _Filters,
    *,
    indexed: bool,
    show_quality: bool,
) -> list[str]:
    from invarlock.report_presentation import escape as e

    cases = metric.cases
    parts = []
    if len(view.metrics) > 1 or not cases or indexed:
        parts.append(f"<h3>{e(_label(metric))}</h3>")

    jump = partial(links.jump, index, filters)
    missing = jump(links.MISSING, "Inspect missing")
    if cases:
        parts.append(
            f"<p><strong>{e(_counts(metric))}</strong>{jump(links.LOSSES, 'Inspect losses')}{missing}</p>"
        )
        if (view.handoff_links or len(view.metrics) > 1) and cases.highlight:
            target = links.note_target(cases, cases.highlight)
            parts.append(f"<p>{e(cases.highlight)}{jump(target)}</p>")
        parts.extend(_case_notes_html(cases, index, filters))
    if metric.guidance:
        parts.append(
            f"<p><strong>Evidence needed</strong> {e(' '.join(metric.guidance))}{missing}</p>"
        )
    if not cases:
        return parts

    if cases.action:
        parts.append(
            f'<p class="inspect"><strong>Investigate</strong> {e(cases.action)}{links.action_link(view, cases.action, index)}</p>'
        )
    parts.append(_picks(cases, index))
    if cases.shortlist:
        parts.append(jump(links.SHORTLIST, "Inspect suggested cases"))
    parts.append(_cases(cases, view, metric, index, filters, indexed=indexed))
    if show_quality:
        parts.append(links.scatter(view, cases))
        parts.append(jump(links.OUTLIERS, "Inspect extreme changes"))
    return parts


def html(view: ReportView) -> str:
    from invarlock.report_presentation import escape as e

    if (
        not view.case_comparisons
        and not view.resources
        and not any(m.cases or m.guidance for m in view.metrics)
    ):
        return ""
    parts = [
        '<section class="insights" id="case-review"><h2>What changed across cases</h2>',
        '<p class="scope">Exploratory observations. These do not change the recorded decision.</p>',
    ]
    comparisons, shared_filters = _comparisons_html(view)
    parts.extend(comparisons)
    if any(m.cases and m.cases.shortlist for m in view.metrics):
        data = json.dumps(retest(view), ensure_ascii=True, separators=(",", ":"))
        parts.append(
            f'<template id="retest-data">{e(data, quote=False)}</template><button class="export retest" type="button" hidden>Download retest IDs (JSON)</button>'
        )
    if selected := selected_cases(view):
        parts.append("<h3>Selected cases</h3><ul>")
        parts.extend(
            f"<li>{e(name)} · <bdi>{e(row.key)}</bdi> · {row.outcome} · {e(row.baseline)} → {e(row.candidate)} {e(row.detail)}</li>"
            for name, row in selected
        )
        parts.append("</ul>")
    quality = _quality(view)
    has_index = False
    resource_links: dict[str, str] = {}
    timing_link = ""
    for index, m in enumerate(view.metrics, 1):
        if not (m.cases or m.guidance):
            continue
        indexed = interactive(view, m)
        has_index = has_index or indexed
        filters = shared_filters.pop(index, None)
        if filters is None:
            filters = links.filters(m.cases, view) if m.cases else {}
        if m.cases:
            jump = partial(links.jump, index, filters)
            for r in view.resources:
                if r.issues and r.name not in resource_links:
                    if link := jump(
                        r.name + " · measurement gaps", "Inspect affected cases"
                    ):
                        resource_links[r.name] = link
            timing_link = timing_link or jump(links.SLOW, "Inspect slower cases")
        parts.extend(
            _metric_html(
                view, m, index, filters, indexed=indexed, show_quality=index in quality
            )
        )
    parts.extend(
        _resource_html(view, resource_links, timing_link, quality, has_index=has_index)
    )
    return "".join(parts) + "</section>"


def _resource_html(
    view: ReportView,
    resource_links: dict[str, str],
    timing_link: str,
    quality: dict[int, MetricView],
    *,
    has_index: bool,
) -> list[str]:
    from invarlock.report_presentation import escape as e

    parts: list[str] = []
    if view.resources and not has_index:
        parts.extend(
            f"<p><strong>{e(r.name)}</strong> {e(r.baseline)} → {e(r.candidate)} · {e(r.change)} · {e(r.source)}</p>"
            for r in view.resources
        )
    elif view.resources:
        parts.append(
            '<h3>Quality and resource use</h3><table class="tradeoffs"><thead><tr><th>Measure</th><th>Baseline</th><th>Candidate</th><th>Change</th></tr></thead><tbody>'
        )
        for m in quality.values():
            parts.append(
                f'<tr><th scope="row">{e(_label(m))}</th><td>{e(m.baseline)}</td><td>{e(m.candidate)}</td><td>{e(m.change)}</td></tr>'
            )
        for r in view.resources:
            examples = f"<small>{e(r.gap_examples)}</small>" if r.issues else ""
            parts.append(
                f'<tr><th scope="row">{e(r.name)}<small>{e(r.source)}</small>{examples}{resource_links.get(r.name, "")}</th><td>{e(r.baseline)}</td><td>{e(r.candidate)}</td><td>{e(r.change)}</td></tr>'
            )
        parts.append("</tbody></table>")
    if timing := _timing(view):
        parts.append(
            f'<p class="inspect"><strong>Timing check</strong> {timing}{timing_link}</p>'
        )
    for r in view.resources:
        if r.paired:
            if has_index:
                parts.append(_plot(r.name, r.paired))
            else:
                parts.append(
                    f"<p>{e(r.name)} · {e(r.paired.directions)} · {e(r.paired.summary)}</p>"
                )
    if _outliers(view):
        parts.append(f'<p class="scope">{_OUTLIERS}</p>')
    if gap := missing_resources(view.resources):
        parts.append(f'<p class="scope">{gap}</p>')
    return parts


STYLE = """
.hero .sensitivity{display:block;background:var(--mist);padding:12px 16px;border-left:3px solid var(--accent);margin:12px 0}
.sensitivity strong{display:block;font-size:14px}
.sensitivity strong:not(:first-child){margin-top:8px}
.insights{margin-bottom:18px;padding:20px 0;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
.insights h3{margin:18px 0 6px}
.insights p{margin:6px 0}
.insights h4{margin:20px 0 6px;font-size:16px}
.judge-consistency{margin:0;font-size:14px;font-variant-numeric:tabular-nums}
.judge-consistency>div{display:grid;grid-template-columns:156px 1fr;gap:6px 16px;border-top:1px solid var(--line);padding:9px 0;break-inside:avoid}
.judge-consistency dt{font-weight:650}
.judge-consistency dd{margin:0;min-width:0}
@media(max-width:680px){.judge-consistency>div{grid-template-columns:1fr;gap:2px}}
.insights table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
.insights th,.insights td{text-align:left;padding:9px 8px;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
.insights small{display:block;font-weight:400;color:var(--muted)}
.insights thead th{background:var(--mist);font-size:13px}
.insights .inspect{margin:12px 0;padding:10px 14px;background:var(--mist);border-left:3px solid var(--accent)}
.paired{margin:18px 0 14px;break-inside:avoid;font-size:14px;font-variant-numeric:tabular-nums}
.paired figcaption{font-size:15px}
.paired .bars,.paired .bar-key{display:flex}
.paired .bars{border-radius:3px;overflow:hidden;height:10px;margin:10px 0 6px}
.bar-key{flex-wrap:wrap;justify-content:space-between;gap:4px 14px}
.bar-key span:before{content:"";display:inline-block;width:9px;height:9px;margin-right:6px;border-radius:2px}
.bars span,.bar-key span:before{background:var(--graph);print-color-adjust:exact}
.bars span:nth-child(2),.bar-key span:nth-child(2):before{background:#aaa29a}
.bars span:nth-child(3),.bar-key span:nth-child(3):before{background:#ba5a2d}
.paired p{color:var(--muted)}
.case-picks{margin-top:12px}
.case-picks[open]{padding:0 16px 16px}
.case-picks[open] summary{padding-inline:0}
.diffs tbody{break-inside:avoid}
.diffs tbody tr:first-child{background:var(--mist)}
.diffs tbody tr:not(:first-child) th{font-weight:400}
.diffs{table-layout:fixed}
.diffs th:first-child{width:44%}
.case-key{user-select:all;-webkit-user-select:all;white-space:pre-wrap}
.case-browser .compare,.originals button,.insights .copy-key{background:none;display:block;border:0;font:600 13px/1.5 var(--sans,system-ui);color:var(--link);padding:4px 0;text-decoration:underline;cursor:pointer;text-align:left}
.originals{font-size:13px;padding:10px 0;border-top:1px solid var(--line)}
.originals input{max-width:100%}
.originals label{font-weight:600}
.originals button[hidden]{display:none}
.case-browser .edits{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:4px 14px;font:14px/1.5 system-ui,sans-serif;background:var(--mist);padding:12px}
.edits strong{grid-column:1/-1}
.edits span{min-width:0;white-space:pre-wrap}
.case-browser{margin:14px 0}
.case-browser[open]{padding:0 16px 8px}
.case-browser[open] summary{padding-inline:0}

.case-browser.no-detail tr>:nth-child(5){display:none}
.case-browser .case-detail{grid-column:1/-1;display:table-cell!important}.case-browser .case-detail:before{display:none}
.case-options,.case-pages{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:12px 0}
.case-options label{flex:1 1 160px;min-width:0;font-weight:600;font-size:13px}
.case-options select,.case-options input,.case-pages button{background:var(--paper);color:var(--ink);font:inherit;font-size:14px;min-height:40px;padding:8px;border:1px solid var(--muted);border-radius:4px}
.case-options select,.case-options input{display:block;width:100%;margin-top:4px;font-weight:400}
.case-pages button:enabled{cursor:pointer;color:var(--link)}
.case-pages button:disabled{opacity:.55}
.case-pages span{margin-right:auto}
.case-browser td:first-child{font-family:var(--mono);font-size:13px}
.case-browser td:nth-child(2){font-weight:600}
.case-browser .loss{color:var(--fail)}
.case-browser .gain{color:var(--pass)}
@media screen{.case-browser.ready .case-preview{display:none}}
@media screen and (max-width:650px){
.insights table,.insights tbody,.insights td,.insights th{display:block;min-width:0}
.insights thead{position:absolute;clip-path:inset(100%);width:1px;height:1px;overflow:hidden}
.insights tr{display:grid;grid-template-columns:1fr 1fr 1fr;padding:8px 0;border-bottom:1px solid var(--line)}
.insights td,.insights th{border:none;padding:4px}
.insights td:before{content:"Baseline";display:block;font-size:12px;color:var(--muted)}
.insights td:nth-child(3):before{content:"Candidate"}
.insights td:nth-child(4):before{content:"Change"}
.insights th,.case-browser td:first-child,.case-browser td:nth-child(5){grid-column:1/-1}
.insights .diffs tr{grid-template-columns:1fr 1fr}
.diffs th:first-child{width:auto}
.case-browser td:empty,.case-browser td:first-child:before,.case-browser td:nth-child(5):before{display:none}
.case-browser td:nth-child(2):before{content:"Outcome"}
.case-browser td:nth-child(3):before{content:"Baseline"}
.case-browser td:nth-child(4):before{content:"Candidate"}
}
.case-paths{list-style:none;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,22rem),1fr));gap:0 24px;padding:0}
.case-paths li{padding:8px 0;border-bottom:1px solid var(--line);break-inside:avoid}
.case-paths strong{font-variant-numeric:tabular-nums;display:inline-block;min-width:3ch}
.case-link{display:none;font-weight:600;font-size:14px;margin-inline-start:4px}
.case-links-ready .case-link{display:inline}
.insights .case-nav{display:flex;flex-wrap:wrap;align-items:center;gap:8px 16px}
.case-nav button,.insights button.export,.case-nav a{border:none;background:none;font:600 14px/1.5 system-ui;color:var(--link);text-decoration:underline;cursor:pointer;padding:5px 0}
.insights button.retest{margin:4px 0}
.insights .case-nav span{font-size:13px}
.case-pages input{width:5em;min-height:36px;font:inherit}
.case-browser tr.current{outline:2px solid var(--link);outline-offset:-2px;background:var(--mist)}
.case-key-link{display:inline-block;font-weight:600}
.joint{max-width:620px;margin:18px 0;font-size:14px;break-inside:avoid}
.joint svg{display:block;width:100%;background:var(--mist);margin-top:8px}
.edits mark{background:#ffe5a1;color:#261a0a}
.edits .case-nav,.edits .edit-mode{grid-column:1/-1}
.edits .edit-mode select{font:inherit;margin-left:8px}
@media print{.case-index,.insights .copy-key,button.export,.case-link{display:none!important}.insights tr{break-inside:avoid}}
"""

# No evidence strings are inserted into code or interpreted as markup.
SCRIPT = r"""(() => {
  // Keep the result, score, change and explanation in view on small screens.
  // Restore the original layout for printing and when there is room to compare.
  const narrow = matchMedia('screen and (max-width:650px)');
  const metrics = document.querySelectorAll('.metric-group .metric');
  function compactResults() {
    for (const metric of metrics) {
      const details = metric.querySelector('.result-details');
      if (narrow.matches && !details) {
        const lead = metric.querySelector('.metric-lead');
        const box = document.createElement('details');
        box.className = 'result-details';
        const summary = document.createElement('summary');
        summary.textContent = metric.querySelector('.interval') ? 'Checks and interval' : 'Checks and evidence';
        const title = metric.querySelector('.metric-heading h4');
        if (title) summary.setAttribute('aria-label', summary.textContent + ' · ' + title.textContent);
        box.append(summary);
        while (lead.nextSibling) box.append(lead.nextSibling);
        box.open = location.hash === '#'+metric.id;
        metric.append(box);
      } else if (!narrow.matches && details) {
        details.firstChild.remove();
        details.replaceWith(...details.childNodes);
      }
    }
  }
  compactResults();
  narrow.addEventListener('change', compactResults);
  function reveal() {
    const target = document.getElementById(location.hash.slice(1));
    if (target && target.matches('.metric')) {
      const details = target.querySelector('.result-details');
      if (details) details.open = true;
    }
    if (target && target.matches('details.case-picks, details.overview-disclosure')) {
      target.open = true;
      const focused = document.activeElement;
      if (focused === document.body || focused === target || focused?.hash === location.hash) {
        target.querySelector('summary').focus({preventScroll:true});
      }
    }
  }
  window.addEventListener('hashchange', reveal);
  reveal();
  function copyControl(key) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'copy-key';
    button.textContent = 'Copy ID';
    button.setAttribute('aria-live','polite');
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(key.textContent);
        button.textContent = 'ID copied';
      } catch {
        const selection = window.getSelection();
        selection.selectAllChildren(key);
        button.textContent = 'ID selected · copy manually';
      }
    });
    button.addEventListener('blur', () => { button.textContent = 'Copy ID'; });
    key.after(button);
  }
  document.querySelectorAll('.case-picks .case-key').forEach(copyControl);
  // Export only explicit references and displayed measurements. Local files
  // and the free-text search box are never serialized into a download or URL.
  function download(name, value) {
    const url = URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = name;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url),30000);
  }
  const retest = document.querySelector('button.retest');
  if (retest) {
    retest.hidden = false;
    retest.onclick = () => download('retest.json',JSON.parse(document.getElementById('retest-data').content.textContent));
  }

  // Preserve exact strings and JSON number spellings. Highlight one changed
  // span per text block, or individual paths for structured values.
  function marked(nodes, a, b, mode) {
    const split = s => mode === 'Words' ? s.match(/\s+|[\p{L}\p{N}_]+|[^\s\p{L}\p{N}_]/gu) || [] : Array.from(s);
    const x = split(a), y = split(b);
    let i=0, j=0;
    while (i < Math.min(x.length,y.length) && x[i] === y[i]) i++;
    while (j < Math.min(x.length,y.length)-i && x[x.length-1-j] === y[y.length-1-j]) j++;
    [x,y].forEach((parts,n) => {
      const node = nodes[n], end = parts.length-j;
      node.replaceChildren(parts.slice(0,i).join(''));
      if (i<end) {
        const mark = document.createElement('mark');
        mark.textContent = parts.slice(i,end).join('');
        node.append(mark);
      }
      node.append(parts.slice(end).join(''));
    });
  }
  function fieldEdits(a,b) {
    const parse = s => JSON.parse(s,(k,v,context) => typeof v === 'number' ? JSON.rawJSON(context.source) : v);
    const tree = v => v && typeof v === 'object' && !JSON.isRawJSON?.(v);
    const out = [[],[]];
    function walk(x,y,path) {
      if (out[0].length >= 32 || JSON.stringify(x) === JSON.stringify(y)) return;
      if (tree(x) && tree(y) && Array.isArray(x) === Array.isArray(y)) {
        const keys = new Set([...Object.keys(x),...Object.keys(y)]);
        for (const key of keys) {
          walk(Object.hasOwn(x,key) ? x[key] : undefined, Object.hasOwn(y,key) ? y[key] : undefined,
               path+'/'+key.replaceAll('~','~0').replaceAll('/','~1'));
        }
      } else {
        [x,y].forEach((v,i) => out[i].push((path || 'Value')+'  '+(v===undefined?'Absent':JSON.stringify(v))));
      }
    }
    walk(parse(a),parse(b),'');
    return out.map(rows => rows.join('\n') || 'No differing fields');
  }
  function renderAnswers(box, values) {
    const label=document.createElement('label'), mode=document.createElement('select');
    label.className='edit-mode';
    label.append('Original answers · Highlight',mode);
    for(const name of ['Characters','Words','Changed fields (up to 32)','Off']) mode.add(new Option(name));
    const nodes=values.map(()=>document.createElement('span'));
    box.append(label,...nodes);
    function redraw() {
      if (mode.selectedIndex===2) {
        try { fieldEdits(...values).forEach((s,i)=>{nodes[i].textContent=s;}); }
        catch { nodes.forEach(node=>{node.textContent='Field view unavailable. See the original record.';}); }
      } else if (mode.selectedIndex===3) values.forEach((s,i)=>{nodes[i].textContent=s;});
      else marked(nodes,...values,mode.value);
    }
    mode.onchange=redraw;
    redraw();
  }

  function initialize(panel) {
    const template = panel.querySelector('template');
    const [rows, groups, info] = JSON.parse(template.content.textContent);
    template.remove();
    if (!rows.some(r => r[4] || r[5])) panel.classList.add('no-detail');
    const input = panel.querySelector('input[type=search]');
    const [outcome, group, sort] = panel.querySelectorAll('.case-options select');
    const [prev, next] = panel.querySelectorAll('.case-pages button');
    const page = panel.querySelector('.case-pages input');
    const save = panel.querySelector('.export');
    const body = panel.querySelector('tbody');
    const count = panel.querySelector('[role=status]');
    const step = 10;
    let start = 0, current = null, matches = rows, originals = null;
    for (const name of new Set(rows.map(r => r[1]))) outcome.add(new Option(name, name));
    groups.forEach(([name], i) => group.add(new Option(name, String(i))));
    group.parentElement.hidden = !groups.length;
    const path = '#'+panel.id+'?';
    const searchable = rows.map(row=>[row[0],row[4],...(row[5] ? row[5].flat(2) : [])].map(s=>s.toLowerCase()));
    const index = new Map(rows.map((r,i)=>[r,i]));
    let ref='';
    function address(row) {
      const state = new URLSearchParams();
      for(const [key,value] of [['g',group.selectedIndex],['o',outcome.selectedIndex],['s',sort.selectedIndex],['p',start/step],['q',ref],['r',row ? index.get(row)+1 : 0]]) {
        if (value) state.set(key,String(value));
      }
      return path+state.toString();
    }
    function remember() {
      try {history.replaceState(null,'',address(current));} catch {}
    }
    function choose(row,focus) {
      current=row;
      if(row) start=Math.floor(matches.indexOf(row)/step)*step;
      show();
      remember();
      if(focus && row) body.querySelector('tr.current a').focus();
    }
    function show() {
      body.replaceChildren();
      for (const row of matches.slice(start, start+step)) {
        const line = body.insertRow();
        const pos = index.get(row);
        const link = document.createElement('a');
        link.className = 'case-key-link';
        link.href = address(row);
        const selected = current===row;
        if(selected) {
          line.className='current';
          link.setAttribute('aria-current','true');
        }
        const move = by => {
          const target=matches[matches.indexOf(row)+by];
          if(target) choose(target,true);
        };
        link.onkeydown=e=>{
          if(e.key==='ArrowDown' || e.key==='ArrowUp'){
            e.preventDefault();
            move(e.key==='ArrowDown'?1:-1);
          }
        };
        row.slice(0,5).forEach((value, i) => {
          const cell = line.insertCell();
          if(i===0){
            const key = document.createElement('bdi');
            key.textContent=value;
            key.className='case-key';
            link.append(key);
            cell.append(link);
            copyControl(link);
          } else cell.textContent=value;
          if(i===1 && ['Lost','Regressed'].includes(value)) cell.className='loss';
          if(i===1 && ['Gained','Improved'].includes(value)) cell.className='gain';
        });
        if (row[5]) {
          const toggle = document.createElement('button');
          toggle.className='compare';
          toggle.type='button';
          toggle.textContent='Compare outputs';
          toggle.setAttribute('aria-expanded',String(selected));
          toggle.onclick=()=>{
            choose(selected?null:row,false);
            body.querySelector('[data-pos="'+pos+'"] .compare').focus({preventScroll:true});
          };
          line.cells[4].append(toggle);
        }
        line.dataset.pos=String(pos);
        if(selected){
          const detail=body.insertRow(),cell=detail.insertCell();
          cell.colSpan=5;
          cell.className='case-detail';
          const box=document.createElement('div');
          box.className='edits';
          cell.append(box);
          const nav=document.createElement('div');
          nav.className='case-nav';
          for(const [name,by] of [['Previous case',-1],['Next case',1]]){
            const btn=document.createElement('button');
            btn.type='button';btn.textContent=name;
            btn.disabled=!matches[matches.indexOf(row)+by];
            btn.onclick=()=>move(by);
            nav.append(btn);
          }
          box.append(nav);
          if(row[5]){
            const [before,after,edits]=row[5];
            for(const [name,a,b] of [['Side','Baseline','Candidate'],['Output',before,after],...edits]){
              for(const [tag,value] of [['strong',name],['span',a],['span',b]]){
                const node=document.createElement(tag);
                node.textContent=value;
                box.append(node);
              }
            }
            if(originals) renderAnswers(box,originals.map(m=>m.get(row[0])));
          }
        }
      }
      const message=matches.length ? (start+1)+'–'+Math.min(start+step,matches.length)+' of '+matches.length+(matches.length===1?' case':' cases') : 'No matching cases';
      if (count.textContent !== message) count.textContent = message;
      prev.disabled=!start;
      next.disabled=start+step>=matches.length;
      page.max=String(Math.max(1,Math.ceil(matches.length/step)));
      page.value=String(1+start/step);
      page.disabled=matches.length<=step;
      save.disabled=!matches.length;
    }
    function filter() {
      const q=input.value.toLowerCase().trim();
      const subset = group.value==='' ? rows : groups[Number(group.value)][1].map(i=>rows[i]);
      ref='';
      matches=subset.filter(row=>{
        if(outcome.value && row[1]!==outcome.value) return false;
        if(!q) return true;
        const i=index.get(row);
        return searchable[i].some((text,j)=>{
          const at=text.indexOf(q);
          if(at<0) return false;
          if(!ref) ref=[i,j,at,q.length].join('.');
          return true;
        });
      });
      if(sort.selectedIndex===1) matches.sort((a,b)=>a[0]<b[0]?-1:a[0]>b[0]?1:0);
      if(sort.selectedIndex===2) matches.sort((a,b)=>(b[6]==null?-1:Math.abs(b[6]))-(a[6]==null?-1:Math.abs(a[6])));
      current=null;start=0;
    }
    function update() {filter(); show(); remember();}
    function go(n) {
      start=step*Math.max(0,Math.min(Math.ceil(matches.length/step)-1,Math.floor(n)||0));
      choose(null,false);
    }
    function restore() {
      if(!location.hash.startsWith(path)) return;
      const params=new URLSearchParams(location.hash.slice(path.length));
      const positive=k=>Math.max(0,parseInt(params.get(k),10)||0);
      for(const [node,key] of [[group,'g'],[outcome,'o'],[sort,'s']]){
        const i=positive(key);
        node.selectedIndex=i<node.length?i:0;
      }
      const [i,j,x,n]=(params.get('q')||'').split('.').map(Number);
      input.value=searchable[i]?.[j]?.slice(x,x+n) || '';
      filter();
      const target=rows[positive('r')-1];
      panel.open=true;
      if(target && matches.includes(target)) choose(target,true);
      else {go(positive('p')); input.focus();}
      (current?body.querySelector('.current'):panel).scrollIntoView({block:'start'});
    }
    panel.querySelector('.reset').onclick=()=>{
      input.value='';
      group.selectedIndex=outcome.selectedIndex=sort.selectedIndex=0;
      update();input.focus();
    };
    save.onclick=()=>download('cases.json',{...info,indexed:rows.length,cases:matches.map(([id,outcome,baseline,candidate,detail,,delta])=>({id,outcome,baseline,candidate,detail,delta}))});
    input.addEventListener('input',update);
    for(const control of [group,outcome,sort]) control.addEventListener('change',update);
    prev.onclick=()=>go(start/step-1);
    next.onclick=()=>go(start/step+1);
    page.onchange=()=>go(page.valueAsNumber-1);
    const local = panel.querySelector('.originals');
    if (local && window.crypto?.subtle) {
      local.hidden = false;
      const picker = local.querySelector('input');
      const clear = local.querySelector('button');
      const note = local.querySelector('p');
      const hint = note.textContent;
      const expected = [local.dataset.baseline,local.dataset.candidate];
      function reset() {
        current=null;
        remember();
        originals = null;
        picker.value = '';
        clear.hidden = true;
        note.textContent = hint;
        show();
      }
      clear.addEventListener('click',reset);
      picker.addEventListener('change',async () => {
        const files = Array.from(picker.files);
        reset();
        picker.disabled = true;
        note.textContent = 'Checking the two files…';
        try {
          if (files.length !== 2) throw Error();
          const sides = new Map();
          for (const file of files) {
            if (file.size > Number(local.dataset.limit)) throw Error();
            const data = await file.arrayBuffer();
            const hash = await crypto.subtle.digest('SHA-256',data);
            const key = 'sha256:'+Array.from(new Uint8Array(hash), b=>b.toString(16).padStart(2,'0')).join('');
            if (!expected.includes(key)) throw Error();
            // A normal JS number can round two distinct identifiers to the same value.
            const text = new TextDecoder('utf-8',{fatal:true}).decode(data);
            const run = JSON.parse(text, (name, value, context) =>
              typeof value === 'number' && context?.source && JSON.rawJSON
                ? JSON.rawJSON(context.source) : value);
            const values = new Map();
            for (const record of run.records) {
              let exact = true;
              const value = JSON.stringify(record.output, (name, item) => {
                if (typeof item === 'number') exact = false;
                return item;
              }, 2);
              values.set(record.id, !exact ? 'This browser cannot preserve numbers. See the original record.'
                : value.length <= 4096 ? value : 'Long answer omitted. See the original record.');
            }
            if (!rows.every(r => values.has(r[0]))) throw Error();
            sides.set(key,values);
          }
          if (!expected.every(key => sides.has(key))) throw Error();
          originals = expected.map(key => sides.get(key));
          clear.hidden = false;
          note.textContent = 'Both files match this report. Compare outputs now includes original answers in this tab.';
        } catch {
          note.textContent = 'Could not match both files. Select the original baseline.json and subject.json together.';
        } finally {
          picker.disabled = false;
        }
      });
    }
    show();
    panel.querySelector('.case-index').hidden = false;
    panel.classList.add('ready');
    return restore;
  }
  // Large reports can have several complete populations. Parse each only on demand.
  for (const panel of document.querySelectorAll('.case-browser')) {
    let restore;
    function load() {
      if (!restore) restore = initialize(panel);
    }
    function visit() {
      if (location.hash.startsWith('#'+panel.id+'?')) {
        load();
        restore();
      }
    }
    // Keyboard activation dispatches click before the queued toggle event.
    // Have the first control ready even when Tab follows Enter immediately.
    panel.querySelector('summary').addEventListener('click', load, {once:true});
    panel.addEventListener('toggle', () => { if (panel.open) load(); });
    window.addEventListener('hashchange', visit);
    if (panel.open) load();
    visit();
  }
  document.documentElement.classList.add('case-links-ready');
  document.addEventListener('click', event => {
    const link=event.target.closest('a[href^="#"]');
    if (link && link.hash.startsWith('#metric-result-')) {
      const details = document.getElementById(link.hash.slice(1))?.querySelector('.result-details');
      if (details) details.open = true;
    }
    if(link?.classList.contains('case-link') && link.hash===location.hash) window.dispatchEvent(new Event('hashchange'));
  });
})();"""
