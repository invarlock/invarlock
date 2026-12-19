"""Static report summaries with progressive, offline case navigation."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from invarlock.report_resources import missing_resources

if TYPE_CHECKING:
    from invarlock.report_insights import CaseReview
    from invarlock.report_presentation import MetricView, ReportView


def interactive(review: CaseReview) -> bool:
    # Unchanged output-only comparisons have no scores or outcomes to filter.
    return len(review.cases) > 50 or any(
        c.outcome != "Unchanged" or c.baseline != "—" for c in review.cases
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


_GROUP_SCOPE = "These groups have above-average regression rates and may overlap. Check them on independent cases."


def reading(metric: MetricView) -> tuple[str, ...]:
    cases = metric.cases
    if not cases:
        return metric.guidance
    return tuple(
        s
        for s in (
            _counts(metric),
            cases.highlight,
            *cases.notes,
            *cases.patterns,
            _GROUP_SCOPE if cases.patterns else "",
            *metric.guidance,
        )
        if s
    )


def headline(view: ReportView) -> tuple[str, str] | None:
    """Surface one diagnostic lead even when the overall requirement passed."""
    for metric in view.metrics:
        if metric.cases and metric.cases.highlight:
            return "Scoring sensitivity", metric.cases.highlight
    for metric in view.metrics:
        if metric.cases and metric.cases.patterns:
            return f"Check this group · {_label(metric)}", metric.cases.patterns[0]
    return None


def _quality(view: ReportView) -> list[MetricView]:
    measured = {r.key for r in view.resources if r.key and r.change != "Unavailable"}
    return [m for m in view.metrics if m.cases and m.measurement_key not in measured]


def summary_lines(view: ReportView) -> list[tuple[str, str]]:
    result = []
    for m in view.metrics:
        if lines := reading(m):
            result.append((_label(m), ". ".join(s.rstrip(".") for s in lines) + "."))
    if result or view.resources:
        if view.resources:
            for metric in _quality(view):
                result.append(
                    (
                        _label(metric),
                        f"{metric.baseline} → {metric.candidate} ({metric.change})",
                    )
                )
        for r in view.resources:
            result.append(
                (r.name, f"{r.baseline} → {r.candidate} · {r.change} · {r.source}")
            )
        missing = missing_resources(view.resources)
        if missing:
            result.append(("Coverage", missing))
    return result


def markdown(view: ReportView) -> list[str]:
    from invarlock.report_presentation import markdown_text as clean

    lines = summary_lines(view)
    if not lines:
        return []
    result = [
        "## What changed across cases",
        "",
        "Exploratory observations. These do not change the recorded decision.",
        "",
    ]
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
    return result + [""]


def _cases(cases: CaseReview) -> str:
    from invarlock.report_presentation import escape, visible_controls

    if not interactive(cases):
        # A short list of identical, unscored outputs has no outcomes to filter.
        preview = ", ".join(c.key for c in cases.cases[:5])
        return f'<p class="scope">First {min(5, len(cases.cases))} case IDs · {escape(preview)}</p>'
    rows = [(visible_controls(c.key), *c[1:]) for c in cases.cases]
    data = json.dumps([rows, cases.groups], ensure_ascii=False, separators=(",", ":"))
    preview = " · ".join(f"{c.key} ({c.outcome})" for c in cases.cases[:5])
    limit = (
        f"Showing the first {len(rows):,} of {cases.total:,} cases. "
        if len(rows) < cases.total
        else ""
    )
    return (
        '<details class="case-browser"><summary>Explore cases</summary>'
        f'<p class="scope">{limit}Losses and missing results first, then other outcomes. IDs are sorted within each outcome.</p>'
        f'<p class="case-preview">First {min(5, len(rows))} · {escape(preview)}</p>'
        f"<template>{escape(data, quote=False)}</template>"
        '<div class="case-index" hidden><div class="case-options">'
        '<label>Case ID or detail<input type="search" autocomplete="off" placeholder="Find a case"></label>'
        '<label>Outcome<select><option value="">All outcomes</option></select></label>'
        '<label>Group<select><option value="">All cases</option></select></label></div>'
        "<table><thead><tr><th>Case ID</th><th>Outcome</th><th>Baseline</th><th>Candidate</th><th>Detail</th></tr></thead><tbody></tbody></table>"
        '<div class="case-pages"><span role="status" aria-live="polite"></span>'
        '<button type="button">Previous</button><button type="button">Next</button></div></div></details>'
    )


def html(view: ReportView) -> str:
    from invarlock.report_presentation import escape as e

    if not view.resources and not any(m.cases or m.guidance for m in view.metrics):
        return ""
    parts = [
        '<section class="insights" id="case-review"><h2>What changed across cases</h2>',
        '<p class="scope">Exploratory observations. These do not change the recorded decision.</p>',
    ]
    for m in view.metrics:
        if not (m.cases or m.guidance):
            continue
        if len(view.metrics) > 1 or not m.cases or interactive(m.cases):
            parts.append(f"<h3>{e(_label(m))}</h3>")
        if m.cases:
            parts.append(f"<p><strong>{e(_counts(m))}</strong></p>")
            if (view.handoff_links or len(view.metrics) > 1) and m.cases.highlight:
                parts.append(f"<p>{e(m.cases.highlight)}</p>")
            parts.extend(f"<p>{e(s)}</p>" for s in m.cases.notes)
            if m.cases.patterns:
                parts.append(
                    "<p><strong>Concentrations of regressions</strong></p><ul>"
                )
                parts.extend(f"<li>{e(label)}</li>" for label in m.cases.patterns)
                parts.append(f'</ul><p class="scope">{_GROUP_SCOPE}</p>')
        if m.guidance:
            parts.append(
                f"<p><strong>Evidence needed</strong> {e(' '.join(m.guidance))}</p>"
            )
        if m.cases:
            parts.append(_cases(m.cases))
    if view.resources and not any(
        m.cases and interactive(m.cases) for m in view.metrics
    ):
        parts.extend(
            f"<p><strong>{e(r.name)}</strong> {e(r.baseline)} → {e(r.candidate)} · {e(r.change)} · {e(r.source)}</p>"
            for r in view.resources
        )
    elif view.resources:
        parts.append(
            '<h3>Quality and resource use</h3><table class="tradeoffs"><thead><tr><th>Measure</th><th>Baseline</th><th>Candidate</th><th>Change</th></tr></thead><tbody>'
        )
        for m in _quality(view):
            parts.append(
                f'<tr><th scope="row">{e(_label(m))}</th><td>{e(m.baseline)}</td><td>{e(m.candidate)}</td><td>{e(m.change)}</td></tr>'
            )
        for r in view.resources:
            parts.append(
                f'<tr><th scope="row">{e(r.name)}<small>{e(r.source)}</small></th><td>{e(r.baseline)}</td><td>{e(r.candidate)}</td><td>{e(r.change)}</td></tr>'
            )
        parts.append("</tbody></table>")
    if gap := missing_resources(view.resources):
        parts.append(f'<p class="scope">{gap}</p>')
    return "".join(parts) + "</section>"


STYLE = """
.hero .sensitivity{display:block;background:var(--mist);padding:12px 16px;border-left:3px solid var(--accent);margin:12px 0}
.sensitivity strong{display:block;font-size:14px}
.insights{margin-bottom:18px;padding:20px 0;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
.insights h3{margin:18px 0 6px}
.insights p{margin:6px 0}
.insights table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
.insights th,.insights td{text-align:left;padding:9px 8px;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
.insights small{display:block;font-weight:400;color:var(--muted)}
.insights thead th{background:var(--mist);font-size:13px}
.case-browser{margin:14px 0}
.case-browser[open]{padding:0 16px 8px}
.case-browser[open] summary{padding-inline:0}

.case-browser.no-detail tr>:nth-child(5){display:none}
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
.case-browser td:empty,.case-browser td:first-child:before,.case-browser td:nth-child(5):before{display:none}
.case-browser td:nth-child(2):before{content:"Outcome"}
.case-browser td:nth-child(3):before{content:"Baseline"}
.case-browser td:nth-child(4):before{content:"Candidate"}
}
@media print{.case-index{display:none}.insights tr{break-inside:avoid}}
"""

# No evidence strings are inserted into code or interpreted as markup.
SCRIPT = """(() => {
  for (const panel of document.querySelectorAll('.case-browser')) {
    const [rows, groups] = JSON.parse(panel.querySelector('template').content.textContent);
    if (!rows.some(r => r[4])) panel.classList.add('no-detail');
    const input = panel.querySelector('input');
    const [outcome, group] = panel.querySelectorAll('select');
    const [prev, next] = panel.querySelectorAll('button');
    const body = panel.querySelector('tbody');
    const count = panel.querySelector('[role=status]');
    const step = 10;
    let start = 0;
    let matches = rows;
    for (const name of new Set(rows.map(r => r[1]))) outcome.add(new Option(name, name));
    groups.forEach(([name], i) => group.add(new Option(name, String(i))));
    group.parentElement.hidden = !groups.length;
    function show() {
      body.replaceChildren();
      for (const row of matches.slice(start, start+step)) {
        const line = body.insertRow();
        row.forEach((value, i) => {
          const cell = line.insertCell();
          cell.textContent = value;
          if (i === 1) {
            if (['Lost','Regressed'].includes(value)) cell.className = 'loss';
            if (['Gained','Improved'].includes(value)) cell.className = 'gain';
          }
        });
      }
      count.textContent = matches.length ? (start+1)+'–'+Math.min(start+step,matches.length)+' of '+matches.length+(matches.length === 1 ? ' case' : ' cases') : 'No matching cases';
      prev.disabled = !start;
      next.disabled = start+step >= matches.length;
    }
    function filter() {
      const q = input.value.toLowerCase().trim();
      const subset = group.value === '' ? rows : groups[Number(group.value)][1].map(i => rows[i]);
      matches = subset.filter(row => (!outcome.value || row[1] === outcome.value) &&
        (row[0].toLowerCase().includes(q) || row[4].toLowerCase().includes(q)));
      start = 0;
      show();
    }
    input.addEventListener('input',filter);
    outcome.addEventListener('change',filter);
    group.addEventListener('change',filter);
    prev.addEventListener('click',() => { start -= step; show(); });
    next.addEventListener('click',() => { start += step; show(); });
    filter();
    panel.querySelector('.case-index').hidden = false;
    panel.classList.add('ready');
  }
})();"""
