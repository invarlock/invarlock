"""Offline drill-down for literal match changes in retained captured evidence."""

from __future__ import annotations

from os.path import commonprefix

from invarlock.report_presentation import AnswerGroup, MatchChanges, escape

ANSWER_STYLE = """
.answers{display:grid;grid-template-columns:minmax(0,4fr) minmax(0,5fr);gap:5%;border-top:1px solid var(--line);margin-top:24px;padding-top:24px}
.answers h2,.answers caption{font-size:19px;letter-spacing:-.025em;font-weight:650;margin:0 0 7px;text-align:left}
.answers table{width:100%;border-collapse:collapse;font-size:15px;font-variant-numeric:tabular-nums;text-align:left}
.answers th,.answers td{padding:5px;border-bottom:1px solid var(--line)}
.answers th:first-child{padding-left:0}
.answers thead th{color:var(--muted);font-size:14px}
.answers .matrix{table-layout:fixed;border-collapse:separate;border-spacing:6px;margin:10px 0 0 -6px;width:calc(100% + 12px)}
.matrix th:first-child{width:43%}.answers .matrix td,.answers .matrix th{border:0}
.matrix td,.matrix th:not(:first-child){text-align:center}
.answers .matrix td{position:relative;padding:0}
.matrix input{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
.matrix label{display:flex;align-items:center;justify-content:center;border:1px solid transparent;border-radius:4px;cursor:pointer;height:68px;font:normal 34px var(--serif);color:#065846;background:#daf0e7}
.matrix td:last-child label{color:#862d24;background:#f7e2d7}
.matrix label:hover{border-color:currentColor}
.matrix td input:checked+label{background:var(--graph);color:white}
.matrix input:checked+label:after{content:"✓";position:absolute;top:5px;right:7px;font:600 12px system-ui,sans-serif}
.matrix input:focus-visible+label{outline:3px solid var(--link);outline-offset:2px}
.matrix tfoot{font-weight:650}
.answers .scope{margin:14px 0}
.answers .examples{table-layout:fixed}
.answers thead{background:none}
.answers .examples td{font-weight:400}
.answers .examples td:nth-child(2){font-weight:600}
.examples.short th:first-child{width:14%}
.examples tr{break-inside:avoid}
.examples .case-id{font:12px/1.4 var(--mono);color:var(--muted)}
.examples td{white-space:pre-wrap}
.examples mark{background:#f4d9bf;color:#622512;font-weight:650;outline:1px solid #f4d9bf}
.examples bdi:empty:after{content:"(empty)";font-style:italic}
@media screen{
  .answers:has(input:checked) .answer-group{display:none}
  .answers:has(#pg:checked) #rows-pg,.answers:has(#pl:checked) #rows-pl,
  .answers:has(#wg:checked) #rows-wg,.answers:has(#wl:checked) #rows-wl{display:block}
}
@media(max-width:860px){
  .answers{grid-template-columns:minmax(0,1fr);gap:10px}
  .matrix label{height:54px;font-size:29px}
}
@media(max-width:500px){
  .answers th,.answers td{padding:5px 2px}
  .answers table,.answers thead th{font-size:13px}
  .examples .case-id{font-size:11px}
}
@media(forced-colors:active){
  .matrix label{border:1px solid ButtonText}
  .matrix input:checked+label{border:3px solid Highlight}
  .examples mark{text-decoration:underline}
}
@media print{.answers{display:block}.answers .matrix{max-width:340px}.matrix label{height:32px;font-size:18px}.answer-group{break-inside:avoid;margin-top:12px}}
"""


def _answer(text: str, expected: str) -> str:
    if text == expected:
        return f"<bdi>{escape(text)}</bdi>"
    # Highlight just the suffix when the literal reference is a prefix.
    start = len(expected) if text.startswith(expected) else 0
    return (
        f"<bdi>{escape(text[:start])}<mark>{escape(text[start:])}</mark></bdi>"
        if text
        else "<bdi></bdi>"
    )


def _examples(group: AnswerGroup, label: str, *, show_text: bool, prefix: str) -> str:
    headers = ("Case", "Expected", "Baseline", "Candidate") if show_text else ("Case",)
    rows = []
    for key, values in group.examples:
        cells = ""
        if values:
            cells = "".join(f"<td>{_answer(t, values[0])}</td>" for t in values)
        elif show_text:
            cells = '<td colspan="3">Scored text omitted for length.</td>'
        rows.append(
            f'<tr><th scope="row" class="case-id" title="{escape(key)}"><bdi>{escape(key.removeprefix(prefix))}</bdi></th>{cells}</tr>'
        )
    note = (
        f'<p class="scope">First {len(rows)} of {group.count:,} cases in sorted ID order.</p>'
        if len(rows) < group.count
        else ""
    )
    return (
        f'<table class="examples{" short" if prefix and show_text else ""}"><caption>{label}</caption><thead><tr>'
        + "".join(f'<th scope="col">{h}</th>' for h in headers)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
        + note
    )


def _finding(changes: MatchChanges, focus: AnswerGroup) -> str:
    if not focus.gained and changes.lost == 1:
        return (
            "Only punctuation changed in the one lost match."
            if focus.punctuation
            else "The candidate lost one match."
        )
    if focus.punctuation:
        n = changes.gained if focus.gained else changes.lost
        name = ("gain" if n == 1 else "gains") if focus.gained else "losses"
        return f"In <em>{focus.count:,} of {n:,} {name}</em>, only punctuation changed."
    if not focus.gained:
        return f"Other changes accounted for <em>{focus.count:,} of {changes.lost:,} losses</em>."
    return "Which answers changed match status?"


def answer_matrix(changes: MatchChanges, *, regression: bool = False) -> str:
    """All literal metrics use the same records. Render the partition only once."""
    kept, missed = changes.both_matched, changes.both_missed
    assert kept is not None and missed is not None
    total = kept + missed + changes.gained + changes.lost
    show_text = any(
        v is not None for group in changes.groups for _, v in group.examples
    )
    keys = [key for group in changes.groups for key, _ in group.examples]
    prefix = commonprefix(keys).rpartition("-")[0] + "-"
    if len(prefix) < 6 or not all(key.removeprefix(prefix).isdecimal() for key in keys):
        prefix = ""
    groups = {(g.punctuation, g.gained): g for g in changes.groups}
    # A policy can reject a result even when the candidate gained matches.
    if changes.lost and (regression or changes.lost > changes.gained):
        focus = max((groups[True, False], groups[False, False]), key=lambda g: g.count)
    else:
        focus = next(group for group in changes.groups if group.count)
    body: list[str] = []
    panels: list[str] = []
    for punct, kind in ((True, "Punctuation only"), (False, "Other changes")):
        body.append(f'<tr><th scope="row">{kind}</th>')
        for gain, outcome in ((True, "gained"), (False, "lost")):
            group = groups[punct, gain]
            if not group.count:
                body.append("<td>0</td>")
                continue
            key = ("p" if punct else "w") + outcome[0]
            label = f"{kind} · {group.count:,} {outcome}"
            checked = " checked" if group is focus else ""
            body.append(
                f'<td><input type="radio" name="group" id="{key}" aria-label="{label}" '
                f'aria-controls="rows-{key}"{checked}><label for="{key}">{group.count:,}</label></td>'
            )
            panels.append(
                f'<div class="answer-group" id="rows-{key}">{_examples(group, label, show_text=show_text, prefix=prefix)}</div>'
            )
        body.append("</tr>")
    note = (
        "Highlighting marks differences from the expected answer. Fields over 160 characters are omitted."
        if show_text
        else "Scored text omitted. Use the case IDs to inspect the retained records."
    )
    if prefix:
        note += f" Case IDs share the prefix <code>{escape(prefix)}</code>."
    return (
        f'<h1>{_finding(changes, focus)}</h1><p class="lead">Exact matches went from {kept + changes.lost:,} to {kept + changes.gained:,} out of {total:,}.</p>'
        '<div class="answers"><section><h2>Changes in exact matches</h2>'
        '<p class="screen-only">Choose a count to inspect the cases.</p>'
        '<table class="matrix" aria-label="Changed matches"><thead><tr><th scope="col">Difference</th>'
        '<th scope="col">Gained</th><th scope="col">Lost</th></tr></thead><tbody>'
        + "".join(body)
        + f'</tbody><tfoot><tr><th scope="row">Total</th><td>{changes.gained:,}</td><td>{changes.lost:,}</td></tr></tfoot></table>'
        f'<p class="scope">Both models matched {kept:,} references and missed {missed:,}.</p></section>'
        '<section aria-label="Changed cases" aria-live="polite">'
        + "".join(panels)
        + f'<p class="scope">{note}</p></section></div>'
        '<details class="support print-open"><summary>How cases were grouped</summary><div>'
        "<p>A gain means only the candidate matched the reference. A loss means only the baseline did. "
        "The punctuation group has identical nonempty text after removing trailing Unicode punctuation from both scored answers. "
        "This grouping leaves the literal scores and the recorded policy result unchanged.</p></div></details>"
    )
