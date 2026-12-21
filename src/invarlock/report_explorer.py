"""Static report summaries with progressive, offline case navigation."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from functools import partial
from typing import TYPE_CHECKING

from invarlock import report_links as links
from invarlock._report.explorer_assets import SCRIPT as SCRIPT
from invarlock._report.explorer_assets import STYLE as STYLE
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
