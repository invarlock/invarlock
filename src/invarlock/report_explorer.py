"""Static report summaries with progressive, offline case navigation."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from invarlock.report_resources import missing_resources

if TYPE_CHECKING:
    from invarlock.report_distributions import Distribution
    from invarlock.report_insights import Case, CaseReview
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
_ALIAS_NOTE = "Answer and field numbers are local labels. Text spans skip the common prefix and suffix. Original values stay in the evidence."
_OUTLIERS = "Outliers lie more than 1.5 times the interquartile range beyond either quartile. Check the original measurements before excluding any case."
_SHORTLIST = "Regression test shortlist"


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


def headline(view: ReportView) -> tuple[str, str] | None:
    """Surface one diagnostic lead even when the overall requirement passed."""
    for metric in view.metrics:
        if metric.cases and metric.cases.highlight:
            return "Scoring sensitivity", metric.cases.highlight
    for metric in view.metrics:
        if metric.cases and metric.cases.transitions:
            return f"Repeated change · {_label(metric)}", metric.cases.transitions[0]
    for metric in view.metrics:
        if metric.cases and metric.cases.patterns:
            return f"Check this group · {_label(metric)}", metric.cases.findings[0]
    return None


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


def _quality(view: ReportView) -> list[MetricView]:
    measured = {r.key for r in view.resources if r.key and r.change != "Unavailable"}
    return [m for m in view.metrics if m.cases and m.measurement_key not in measured]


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


def summary_lines(
    view: ReportView,
    *,
    show_examples: bool = True,
    shown: tuple[str, ...] = (),
    repeat_scores: bool = True,
) -> list[tuple[str, str]]:
    result = []
    has_examples = False
    for m in view.metrics:
        if lines := [line for line in reading(m) if line not in shown]:
            result.append((_label(m), ". ".join(s.rstrip(".") for s in lines) + "."))
        if cases := m.cases:
            if cases.scores:
                result.append(("Paired changes", cases.scores.summary))
            if cases.concentrations:
                result.extend(
                    ("Affected group", label)
                    for label in cases.findings
                    if label not in shown
                )
                result.append(("Group limits", _GROUP_SCOPE))
            if cases.action and cases.action not in shown:
                result.append(("Investigate", cases.action))
            if cases.shortlist:
                result.append(
                    (
                        _SHORTLIST,
                        " · ".join(
                            f"{c.key} ({reason})" for c, reason in cases.shortlist
                        ),
                    )
                )
            if show_examples and (examples := _examples(cases)):
                has_examples = True
                for c in examples[:2]:
                    result.append(
                        (
                            f"Compare {c.key}",
                            " · ".join(
                                f"{label} {a} → {b}" for label, a, b in _differences(c)
                            ),
                        )
                    )
    if has_examples:
        result.append(("Reading differences", _ALIAS_NOTE))
    if result or view.resources:
        if view.resources and repeat_scores:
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
            if r.paired:
                result.append(
                    (
                        r.name + " by case",
                        r.paired.directions + " · " + r.paired.summary,
                    )
                )
        if timing := _timing(view):
            result.append(("Timing check", timing))
        if _outliers(view):
            result.append(("Outlier rule", _OUTLIERS))
        missing = missing_resources(view.resources)
        if missing:
            result.append(("Coverage", missing))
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


def _cases(cases: CaseReview, runs: tuple[str, str] | None) -> str:
    from invarlock.report_presentation import escape, visible_controls

    if not interactive(cases):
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
        )
        for c in cases.cases
    ]
    groups = list(cases.groups)
    picks = {r.key for r, _ in cases.shortlist}
    indices = tuple(i for i, r in enumerate(cases.cases) if r.key in picks)
    if indices:
        groups.append((_SHORTLIST, indices))
    data = json.dumps([rows, groups], ensure_ascii=False, separators=(",", ":"))
    originals = ""
    if (
        runs
        and any(c.output for c in cases.cases)
        and all(visible_controls(c.key) == c.key for c in cases.cases)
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
        f"Showing the first {len(rows):,} of {cases.total:,} cases. "
        if len(rows) < cases.total
        else ""
    )
    return (
        '<details class="case-browser"><summary>Inspect cases in this report</summary>'
        f'<p class="scope">{limit}Losses and missing results first, then other outcomes. IDs are sorted within each outcome.</p>'
        f'<p class="case-preview">First {min(5, len(rows))} · {escape(preview)}</p>'
        f"<template>{escape(data, quote=False)}</template>"
        '<div class="case-index" hidden><div class="case-options">'
        '<label>Case ID or detail<input type="search" autocomplete="off" placeholder="Find a case"></label>'
        '<label>Outcome<select><option value="">All outcomes</option></select></label>'
        '<label>Group<select><option value="">All cases</option></select></label></div>'
        f"{originals}"
        "<table><thead><tr><th>Case ID</th><th>Outcome</th><th>Baseline</th><th>Candidate</th><th>Detail</th></tr></thead><tbody></tbody></table>"
        '<div class="case-pages"><span role="status" aria-live="polite"></span>'
        '<button type="button">Previous</button><button type="button">Next</button></div></div></details>'
    )


def _plot(name: str, data: Distribution) -> str:
    from invarlock.report_presentation import escape as e

    n = sum(v for _, v in data.counts)
    segments = "".join(
        f'<span style="width:{v / n * 100:.6f}%"></span>' for _, v in data.counts
    )
    labels = "".join(
        f"<span>{v:,} {label} ({v / n:.1%})</span>" for label, v in data.counts
    )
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
    for c, reason in rows:
        parts.append(
            f'<tbody><tr><th scope="row"><bdi class="case-key">{e(c.key)}</bdi><small>{e(reason)}</small></th><td>{e(c.baseline)}</td><td>{e(c.candidate)}</td></tr>'
        )
        if c.output:
            parts.extend(
                f'<tr><th scope="row">{e(label)}</th><td>{e(a)}</td><td>{e(b)}</td></tr>'
                for label, a, b in _differences(c)
            )
        parts.append("</tbody>")
    return "".join(parts) + "</table></details>"


def html(view: ReportView) -> str:
    from invarlock.report_presentation import escape as e

    if not view.resources and not any(m.cases or m.guidance for m in view.metrics):
        return ""
    parts = [
        '<section class="insights" id="case-review"><h2>What changed across cases</h2>',
        '<p class="scope">Exploratory observations. These do not change the recorded decision.</p>',
    ]
    for index, m in enumerate(view.metrics, 1):
        if not (m.cases or m.guidance):
            continue
        if len(view.metrics) > 1 or not m.cases or interactive(m.cases):
            parts.append(f"<h3>{e(_label(m))}</h3>")
        if m.cases:
            parts.append(f"<p><strong>{e(_counts(m))}</strong></p>")
            if (view.handoff_links or len(view.metrics) > 1) and m.cases.highlight:
                parts.append(f"<p>{e(m.cases.highlight)}</p>")
            parts.extend(f"<p>{e(s)}</p>" for s in m.cases.transitions)
            parts.extend(f"<p>{e(s)}</p>" for s in m.cases.notes)
            if m.cases.scores:
                parts.append(_plot("Score", m.cases.scores))
            if m.cases.patterns:
                parts.append(
                    "<p><strong>Concentrations of regressions</strong></p><ul>"
                )
                parts.extend(f"<li>{e(label)}</li>" for label in m.cases.findings)
                parts.append(f'</ul><p class="scope">{_GROUP_SCOPE}</p>')
        if m.guidance:
            parts.append(
                f"<p><strong>Evidence needed</strong> {e(' '.join(m.guidance))}</p>"
            )
        if m.cases:
            if m.cases.action:
                parts.append(
                    f'<p class="inspect"><strong>Investigate</strong> {e(m.cases.action)}</p>'
                )
            parts.append(_picks(m.cases, index))
            parts.append(_cases(m.cases, view.captured_runs))
    has_index = any(m.cases and interactive(m.cases) for m in view.metrics)
    if view.resources and not has_index:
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
    if timing := _timing(view):
        parts.append(f'<p class="inspect"><strong>Timing check</strong> {timing}</p>')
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
@media print{.case-index,.insights .copy-key{display:none}.insights tr{break-inside:avoid}}
"""

# No evidence strings are inserted into code or interpreted as markup.
SCRIPT = """(() => {
  function reveal() {
    const target = document.getElementById(location.hash.slice(1));
    if (target && target.matches('details.case-picks, details.overview-disclosure')) {
      target.open = true;
      target.querySelector('summary').focus({preventScroll:true});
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
  for (const panel of document.querySelectorAll('.case-browser')) {
    const [rows, groups] = JSON.parse(panel.querySelector('template').content.textContent);
    if (!rows.some(r => r[4] || r[5])) panel.classList.add('no-detail');
    const input = panel.querySelector('input');
    const [outcome, group] = panel.querySelectorAll('select');
    const [prev, next] = panel.querySelectorAll('.case-pages button');
    let originals = null;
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
        row.slice(0,5).forEach((value, i) => {
          const cell = line.insertCell();
          if (i === 0) {
            const key = document.createElement('bdi');
            key.textContent = value;
            key.className = 'case-key';
            cell.append(key);
            copyControl(key);
          } else {
            cell.textContent = value;
          }
          if (i === 1) {
            if (['Lost','Regressed'].includes(value)) cell.className = 'loss';
            if (['Gained','Improved'].includes(value)) cell.className = 'gain';
          }
        });
        if (row[5]) {
          const [before,after,edits] = row[5];
          const toggle = document.createElement('button');
          toggle.className = 'compare';
          toggle.type = 'button';
          toggle.textContent = 'Compare outputs';
          toggle.setAttribute('aria-expanded','false');
          let detail;
          toggle.addEventListener('click', () => {
            if (detail) {
              detail.remove();
              detail = null;
              toggle.setAttribute('aria-expanded','false');
              return;
            }
            const box = document.createElement('div');
            box.className = 'edits';
            const rows = [['Side','Baseline','Candidate'],['Output',before,after],...edits];
            if (originals) rows.push(['Original answers',...originals.map(m => m.get(row[0]))]);
            for (const [name,a,b] of rows) {
              for (const [tag,value] of [['strong',name],['span',a],['span',b]]) {
                const node = document.createElement(tag);
                node.textContent = value;
                box.append(node);
              }
            }
            detail = document.createElement('tr');
            const cell = detail.insertCell();
            cell.colSpan = 5;
            cell.append(box);
            line.after(detail);
            toggle.setAttribute('aria-expanded','true');
          });
          line.cells[4].append(toggle);
        }
      }
      count.textContent = matches.length ? (start+1)+'–'+Math.min(start+step,matches.length)+' of '+matches.length+(matches.length === 1 ? ' case' : ' cases') : 'No matching cases';
      prev.disabled = !start;
      next.disabled = start+step >= matches.length;
    }
    function filter() {
      const q = input.value.toLowerCase().trim();
      const subset = group.value === '' ? rows : groups[Number(group.value)][1].map(i => rows[i]);
      matches = subset.filter(row => (!outcome.value || row[1] === outcome.value) &&
        (row[0].toLowerCase().includes(q) || row[4].toLowerCase().includes(q) ||
          (row[5] && row[5].flat(2).some(value => value.toLowerCase().includes(q)))));
      start = 0;
      show();
    }
    input.addEventListener('input',filter);
    outcome.addEventListener('change',filter);
    group.addEventListener('change',filter);
    prev.addEventListener('click',() => { start -= step; show(); });
    next.addEventListener('click',() => { start += step; show(); });
    const local = panel.querySelector('.originals');
    if (local && window.crypto?.subtle) {
      local.hidden = false;
      const picker = local.querySelector('input');
      const clear = local.querySelector('button');
      const note = local.querySelector('p');
      const hint = note.textContent;
      const expected = [local.dataset.baseline,local.dataset.candidate];
      function reset() {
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
    filter();
    panel.querySelector('.case-index').hidden = false;
    panel.classList.add('ready');
  }
})();"""
