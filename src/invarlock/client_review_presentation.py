"""Decision briefs and recipient instructions kept outside signed evidence."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from invarlock.report_explorer import headline, summary_lines
from invarlock.report_facts import is_owner_exception
from invarlock.report_presentation import (
    _BRAND_MARK,
    _REVIEW_NAV_STYLE,
    _REVIEW_STYLE,
    UNSIGNED_ACTION,
    MatchChanges,
    MetricView,
    ReportView,
    _boundary_html,
    _check_groups,
    _handoff_footer,
    _handoff_links,
    _interval_summary,
    _record_link,
    _review_navigation,
    _score_parts,
    _status,
    _tone,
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
    score_scale,
    suggested_action,
)

_STYLE = (
    _REVIEW_STYLE
    + _REVIEW_NAV_STYLE
    + """
:root{--teal:var(--accent)}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--paper);font:16px/1.5 system-ui,sans-serif}
main{max-width:1080px;margin:auto;padding:32px 44px;overflow-wrap:anywhere}
header.masthead{margin-bottom:22px;font-size:20px}
.mark{color:var(--accent)}
h1,h2,p,dl,dd,figure{margin:0}
h1{font:normal clamp(32px,5vw,56px)/1.08 var(--serif);letter-spacing:-.045em;text-wrap:balance}
@media screen{
  main h1+nav{margin:16px 0 26px}
  main h1~section:not([aria-label]){border-top:1px solid var(--line);margin:22px 0;padding-top:4px}
  main h1~section:not([aria-label]) p{max-width:72ch}
  main h1~section:not([aria-label]) pre{color:white;background:var(--graph);line-height:1.65}
  main .single .scores dd{font-family:var(--serif);font-weight:400;letter-spacing:-.045em}
  main .single .scores small{font:13px/1.5 system-ui,sans-serif;letter-spacing:0}
  main>header.masthead{margin-bottom:12px}
  main>nav{font-size:13px;margin:0 0 18px;gap:4px 18px}
  .decision{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(0,1fr);gap:5%;align-items:center;margin:28px 0 22px}
  .decision h1{font-size:clamp(32px,4.15vw,54px)}
  .decision .subhead{display:block;margin:10px 0 0}
  .decision .subhead span{display:block}
  .decision .action{border-left-width:2px;padding:4px 0 4px 20px;margin:0;font-size:16px}
  main>.action{padding:14px 0 0;border:0;border-top:1px solid var(--ink)}
  main .action strong{margin-bottom:4px;font:600 12px/1.4 var(--mono);letter-spacing:.04em;text-transform:uppercase}
  main .pairs summary{padding:4px 0;text-underline-offset:4px;text-decoration:underline}
  main .pairs details:first-child summary{color:var(--fail)}
  .pairs .balance{display:block;align-self:center;position:relative;height:9px;width:164px}
  .balance:before{content:"";position:absolute;left:50%;top:-3px;height:15px;border-left:1px solid var(--ink);z-index:1}
  .balance i{position:absolute;right:50%;height:100%;background:var(--fail)}
  .balance i+i{left:50%;right:auto;background:var(--link)}
  .pairs:has(details[open]) .balance{display:none}
  @media(max-width:600px){
    .pairs{justify-content:space-between}
    .pairs .balance{width:100%;order:-1;margin-top:8px}
  }
  .case-map{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.25fr);gap:24px;align-items:center;margin:14px 0}
  .case-map .pairs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:5px 10px;align-items:baseline}
  .case-map .pairs details[open]{grid-column:1/-1}
  .case-map .pairs ol{columns:1}
  @media(max-width:360px){.case-map .pairs summary{font-size:13px}.case-map .pairs{gap:4px 6px}}
  .case-map .pairs>span:before,.case-map .pairs summary:before{content:"";display:inline-block;width:10px;height:10px;margin-right:6px;background:var(--tile);border-radius:1px}
  .case-map .pairs>:first-child{--tile:var(--fail)}
  .case-map .pairs>:nth-child(2),.case-map .pairs>:nth-child(2) summary{--tile:var(--pass);color:var(--pass)}
  .case-map .pairs>:nth-child(3){--tile:#6b6faa}
  .case-map .pairs>:nth-child(4){--tile:#536572}
  .case-grid{padding:14px 18px 10px;background:var(--graph);color:white;border-radius:2px}
  .case-grid figcaption{font-size:12px;color:#cedae2;margin-top:6px}
  .tiles{display:grid;grid-template-rows:repeat(var(--rows),auto);grid-auto-flow:column;grid-auto-columns:minmax(0,1fr);gap:2px;max-width:var(--size)}
  .tiles span{display:contents}
  .tiles i{aspect-ratio:1;background:var(--tile);border-radius:1.5px}
  .tiles .lost{--tile:#ff9768}.tiles .gained{--tile:#65ecc1}
  .tiles .shared{--tile:#a8baff}.tiles .missed{--tile:#617684}
  .case-map:has(.pairs>:is(:hover,:focus-within)) .tiles i{opacity:.2}
  .case-map:not(:has(.pairs>:hover)):has(.pairs>:first-child:focus-within) .lost i,
  .case-map:not(:has(.pairs>:hover)):has(.pairs>:nth-child(2):focus-within) .gained i,
  .case-map:has(.pairs>:first-child:hover) .lost i,
  .case-map:has(.pairs>:nth-child(2):hover) .gained i,
  .case-map:has(.pairs>:nth-child(3):hover) .shared i,
  .case-map:has(.pairs>:nth-child(4):hover) .missed i{opacity:1}
  .policy-detail{margin:8px 0}
  .policy-detail summary{padding:4px 0}
  @media(max-width:820px){.case-map{grid-template-columns:minmax(0,1fr);gap:10px;margin:8px 0 12px}}
  @media(forced-colors:active){.case-grid{display:none}.case-map{display:block}}
  .recipient+section{padding-top:16px}
}
h2{font-size:19px;letter-spacing:-.02em;margin:18px 0 6px}
p+p{margin-top:6px}
a,summary{color:var(--accent);text-underline-offset:4px}
a:hover,summary:hover{color:var(--ink);text-decoration:underline}
a:focus-visible,summary:focus-visible{outline:3px solid var(--accent);outline-offset:4px}
summary{cursor:pointer;font-weight:560}
nav,.line,.pairs,.tools,.subhead{display:flex;align-items:baseline;flex-wrap:wrap;gap:8px 24px}
.line,.subhead{justify-content:space-between}
.subhead{color:var(--muted);margin:10px 0 24px;font-size:14px}
@media screen{
  .subhead{margin-bottom:14px}
  .single .test{background:transparent;padding:0;border-radius:0}
  .single .test .line strong{font-size:19px}
  .single article{margin:6px 0 14px}
  .single .line{border-bottom:1px solid var(--ink);padding-bottom:10px;margin-bottom:14px}
  .single .scores{padding:0 12px;border-left:1px solid var(--line)}
  .single .scores div+div{padding-left:18px;border-left:1px solid var(--line)}
  .single .scores dd{font-size:clamp(31px,3.8vw,42px)}
  .single .plot{--signal:#8af2d0;background:var(--graph);color:white;padding:18px 22px;border-radius:2px}
  .single .plot.outside{--signal:#ffb694}
  .single .axis{background:#41525f}
  .single .axis .excluded{background:repeating-linear-gradient(120deg,#674336 0 3px,#93644c 3px 5px)}
  .single .axis .threshold{border-color:#fff}
  .single .axis .origin{border-color:#d2ddeb}
  .single .axis .point{border-color:var(--graph)}
  .single .readout{font-size:14px;line-height:1.4}
  .single .pairs{margin-top:6px}
  main>.entry{padding:8px 0;border-top:1px solid var(--line)}
  .tools nav{border-top:1px solid var(--line);width:100%;margin-top:6px;padding-top:14px}
  .support{border-top:1px solid var(--line);padding:14px 0}
  .support>summary{font-size:16px}
  .support .record,.support .basis{margin:8px 0}
  .support .record h2,.support .basis h2{display:none}
  @media(max-width:820px){
    .decision{display:block;margin:14px 0}
    .decision h1{font-size:clamp(29px,7vw,42px)}
    .decision .action{margin-top:14px;font-size:15px;padding:0 0 0 12px}
    .decision .subhead{font-size:13px;margin:6px 0}
    main .recipient{padding:9px 10px;font-size:13px}
    .recipient+section{padding-top:8px}
    .single .comparison{display:grid;grid-template-columns:minmax(0,1fr);gap:12px;margin:9px 0}
    .single .plot{padding:12px 18px;gap:11px;margin:0}
    .single .line{margin-bottom:8px;padding-bottom:6px}
    .single .test .line small{display:inline;margin-left:8px}
    .single .test .line{font-size:14px}
    .single .test .line strong{font-size:16px}
    main>.entry{margin:0}
  }
  .recipient{display:flex;align-items:baseline;justify-content:space-between;gap:4px 20px;flex-wrap:wrap;padding:10px 14px;background:var(--mist);font-size:14px}
  .recipient strong{display:inline-block;margin-right:6px}
  .recipient a{font-weight:560}
  .outcomes{margin:12px 0 18px}
  .outcomes div{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,3fr);gap:10px;padding:12px 0;border-top:1px solid var(--line)}
  .outcomes dt{font-weight:620}
  .outcomes dd{font-size:15px}
  @media(max-width:600px){.outcomes div{grid-template-columns:1fr;gap:4px}.recipient strong{display:block}}
}
@media print{.case-grid,.policy-detail>summary,.support>summary{display:none}.recipient{font-size:9pt}.outcomes dt{font-weight:bold}.outcomes div{break-inside:avoid;margin:8px 0}}
.scope,.minor,footer{color:var(--muted);font-size:13px}
nav{font-size:14px}
.pass{color:var(--pass)}.fail{color:var(--fail)}.unavailable,.insufficient{color:#834e05}
article{margin:16px 0 20px;font-variant-numeric:tabular-nums}
.test{background:var(--mist);border-radius:14px;padding:17px 24px 16px}
.test .line{gap:4px 14px;font-size:15px}
.test .line strong{font-size:17px;letter-spacing:-.015em}
.test .line small{margin-left:12px;color:var(--muted);font-size:13px}
.comparison{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.25fr);align-items:center;gap:24px;margin:14px 0}
.scores{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.scores dt,.scores small{display:block;font-size:13px;color:var(--muted);font-weight:450;letter-spacing:0}
.scores dd{font-size:clamp(21px,3vw,31px);font-weight:620;line-height:1.35;letter-spacing:-.03em}
.scores small{margin-top:2px}
.plot{display:grid;gap:12px;min-width:0;--signal:var(--accent);font-size:13px}
.plot.outside{--signal:var(--fail)}
.axis{position:relative;height:10px;background:#dde1ea}
.axis .excluded{height:100%;background:repeating-linear-gradient(120deg,#ebc6b7 0 3px,#bf9482 3px 5px)}
.axis i{display:block;position:absolute;top:50%;transform:translateY(-50%)}
.axis .threshold{height:22px;z-index:1;border-left:2px solid var(--ink)}
.axis .origin{height:16px;border-left:1px dashed var(--muted)}
.axis .interval{background:var(--signal);height:100%}
.axis .point{width:16px;height:16px;transform:translate(-50%,-50%);border:2px solid white;border-radius:50%;background:var(--signal)}
.plot .labels{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:3px 10px;line-height:1.3}
.plot .labels:last-child strong{color:var(--signal)}
.balance{display:none}
.plot b{color:var(--signal);font-size:16px}
.text-change{font-size:19px;color:var(--accent);font-weight:620}
.readout{text-wrap:pretty;font-size:13px;color:#344464}
.readout strong{color:var(--ink)}
.exception{text-wrap:pretty;margin-top:8px;color:var(--fail);font-size:14px}
.pairs{font-size:14px;margin:9px 0 0;gap:6px 18px}
.pairs ol{columns:2;padding-left:24px}
.pairs li{break-inside:avoid;padding:3px}
.pairs bdi,.case-id bdi,pre code{user-select:all;-webkit-user-select:all;overflow-wrap:anywhere}
pre code{display:block;white-space:pre-wrap;cursor:text}
pre code:focus-visible{outline:2px solid var(--link);outline-offset:3px}
details{min-width:0;max-width:100%;font-size:14px}
details[open]>summary{margin-bottom:10px}
.pairs details[open],.tools details[open]{flex-basis:100%}
.fact-row,.entry{display:grid;grid-template-columns:158px minmax(0,1fr);gap:16px;padding:4px 0;font-size:15px}
.fact-row dt,.entry dt{font-size:14px;font-weight:560;color:var(--muted)}
.fact-row{border-bottom:1px solid var(--line);padding:8px 0;font-size:14px}
.action{text-wrap:pretty;margin:14px 0 18px;padding-left:16px;border-left:4px solid var(--accent);font-size:17px}
.action strong{display:block;color:var(--accent);font-size:14px}
.tools{margin:14px 0 0;padding-top:14px;border-top:1px solid var(--line)}
.tools nav{margin-left:auto}
.tools .detail{padding-bottom:12px}
.multi .test{background:white;border-top:1px solid var(--line);padding:12px 0}
.multi .scores dd{font-size:22px}.multi .comparison{margin:6px 0}
.score-row{display:grid;grid-template-columns:75px minmax(0,1fr) minmax(90px,32%);gap:10px;align-items:center;font-size:14px;margin:7px 0}
.score-row strong{text-align:right}.track{height:9px;background:var(--mist)}.bar{display:block;height:100%;background:#76819b}.bar.candidate{background:var(--accent)}
.score-detail{font-size:12px;font-weight:400;color:var(--muted)}
pre{padding:14px;background:var(--mist);white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}
.identity{font:12px/1.45 ui-monospace,monospace;overflow-wrap:anywhere}
.identity-block strong{display:block;margin-top:6px}
.paper{display:none}
h3{font-size:16px;margin:22px 0 8px}
.record,.basis{margin-top:28px}.record,li{font-size:14px}
.record table{width:100%;table-layout:fixed;border-collapse:collapse;margin:12px 0;text-align:left}
.record th,.record td{padding:8px 5px;vertical-align:top;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
.record thead{background:var(--mist)}
.record th:first-child{width:30%}.record th:last-child{width:17%}
@media screen and (max-width:520px){.record table{font-size:12px}.record th,.record td{padding:6px 2px}}

@media screen and (max-width:760px){
main{padding:20px}.test{padding:16px}
.comparison{display:block}.plot{margin:18px 0}.scores dd{font-size:25px}
.tools nav{margin-left:0}
}
@media screen and (max-width:520px){
main{padding:18px 16px}header.masthead{font-size:17px;margin-bottom:20px}
.masthead .family{font-size:12px}
.test .line small{display:block;margin:0}
.fact-row,.entry{display:block;margin:4px 0}
.pairs ol{columns:1}.action{font-size:16px}
.score-row{grid-template-columns:60px minmax(16px,1fr) 90px;font-size:12px;gap:6px}
}
@page{margin:16mm;@bottom-right{content:"Page " counter(page) " of " counter(pages);font:8pt sans-serif;color:#526079}}
@media print{
body{font-size:10.5pt;line-height:1.4;print-color-adjust:exact;-webkit-print-color-adjust:exact}
main{padding:0}header.masthead{margin-bottom:24px;font-size:14pt}
h1{font-size:24pt}h2{font-size:12pt;margin:14px 0 5px}
.subhead{font-size:9pt;margin:9px 0 18px}
nav,.tools,.pairs ol,.pairs .scope,.screen-only{display:none!important}
.paper{display:block}.policy-label{font-size:8pt;font-weight:450;color:var(--muted)}.test b{text-align:right}.test{padding:15px 18px;break-inside:avoid}
.test .line,.entry,.fact-row{font-size:10pt}.test .line strong{font-size:11pt}
.entry dt,.fact-row dt,.action strong,.pairs,.readout,.test .line small,.scores dt,.scores small{font-size:9pt}
.scores dd{font-size:19pt}
.entry,.fact-row{grid-template-columns:130px minmax(0,1fr);gap:10px;padding:4px 0;break-inside:avoid}
.action{font-size:11pt;break-inside:avoid;margin:18px 0}
.identity-block{margin-top:18px;border-top:1px solid var(--line);padding-top:9px;break-inside:avoid}
.identity{font-size:8.5pt}.scope,footer{font-size:9pt}
.identity-block strong{break-after:avoid}
.test,.record table{border:1px solid var(--line)}
.record thead{display:table-header-group}
.record tr,.record caption{break-inside:avoid}
p,li{widows:2;orphans:2}
h1,h2,h3,summary{break-after:avoid}
h3{font-size:11pt;margin:14px 0 5px}
.record,.basis{break-before:page;margin-top:0}
.record,.record .fact-row,.record dt,li{font-size:9pt}
.record th,.record td{padding:5px}tr{break-inside:avoid}
.record .fact-row{padding:3px 0}
.record table{break-inside:avoid}

.print-open::details-content{display:block!important;content-visibility:visible!important;height:auto!important}
.print-open>div{display:block!important}
summary::marker{content:""}a{color:inherit}
}
h1 em{font-style:normal;color:var(--accent)}
main>p.scope+h1{margin-top:10px}
.lead{font-size:18px;line-height:1.45;margin:14px 0 24px;color:var(--muted)}
@media screen{
  main .owner-scores .scores,.verify-state>section{color:white;background:var(--graph);padding:20px 24px;border:0;border-radius:4px}
  main .owner-scores .scores dt,main .owner-scores .scores small{color:#dbe4e7}
  .owner-scores .scores div+div{border-color:#58707b}
  .owner-scores .scores dd{font-size:clamp(34px,4vw,48px)}
  .owner-scores .pairs{margin:12px 0 0}
  .owner-scores .pairs>span{font-size:13px}
  .misses{font:normal clamp(25px,2.5vw,34px)/1.15 var(--serif);letter-spacing:-.035em;text-wrap:balance}
  .misses+p{font-size:16px;color:var(--muted);margin:10px 0}
  main .verify-state{display:grid;grid-template-columns:minmax(0,4fr) minmax(0,6fr);gap:5%;align-items:start;margin:22px 0}
  .verify-state h2{margin-top:0}
  .verify-state a[href="#inputs"]{color:var(--signal)}
  .verify-state .fact-row{grid-template-columns:minmax(100px,1fr) minmax(0,3fr)}
  .verify-state .fact-row:first-child{padding-top:0}
  .policy-results .test .plot{gap:14px}
  .policy-results .axis{margin:21px 0 26px;height:5px}
  .policy-results .axis .threshold{height:36px;border-color:#ffc094}
  .policy-results .axis .origin{height:36px;z-index:1}
  .policy-results .axis .interval:before,.policy-results .axis .interval:after{content:"";position:absolute;height:15px;top:-5px;border-left:2px solid var(--signal)}
  .policy-results .axis .interval:before{left:0}.policy-results .axis .interval:after{right:0}
  .policy-results .axis .point{z-index:2}
  .axis .key{position:absolute;transform:translateX(-50%);white-space:nowrap;font-weight:550;font-size:12px}
  .axis .key.cut{bottom:calc(100% + 19px);color:#ffc094}
  .axis .key.zero{top:calc(100% + 19px)}
  .policy-results .test{border-top:1px solid var(--line);margin-top:20px;padding-top:16px}
  .policy-results .test .line{border:0;margin-bottom:0}
  .policy-results .test .readout{font-size:16px}
  .policy-results .scope{margin-bottom:12px}
  @media(forced-colors:active){.policy-results .axis .point,.policy-results .axis .interval{background:CanvasText}}
  @media(max-width:820px){
    main .verify-state{grid-template-columns:minmax(0,1fr);gap:14px}
    .lead{font-size:16px}
    main .owner-scores .scores{padding:14px 18px}
  }
  @media(max-width:610px){
    .verify-state .fact-row{grid-template-columns:minmax(0,1fr);gap:3px}
    .misses+p{font-size:15px}
  }
}
@media print{.axis .key{display:none}.verify-state,.misses{font-size:9pt}.verify-state a[href="#inputs"]{display:none}}
"""
)


def _document(title: str, body: str, *, style: str = "") -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'\">"
        f'<title>{escape(title)}</title><style>{_STYLE}{style}</style></head><body><main id="top">{body}</main></body></html>\n'
    )


def _score_chart(metric: MetricView) -> str:
    scale = score_scale(metric)
    if scale is None:
        return ""
    scores = metric.scores
    assert scores is not None
    rows = []
    for label, raw, displayed, detail in (
        ("Baseline", scores.baseline, metric.baseline, metric.baseline_detail),
        ("Candidate", scores.candidate, metric.candidate, metric.candidate_detail),
    ):
        assert raw is not None
        rows.append(
            f'<div class="score-row"><span>{label}</span><span class="track" aria-hidden="true"><span class="bar {label.lower()}" style="width:{raw / scale * 100:.6f}%"></span></span>'
            f"<strong>{escape(displayed)}"
            + (
                f' <span class="score-detail">· {escape(detail)}</span>'
                if detail
                else ""
            )
            + "</strong></div>"
        )
    axis = (
        "0–100%"
        if scores.kind == "accuracy"
        else "0–1"
        if scores.kind == "rubric"
        else f"0–{scale:.4g} nats / byte"
    )
    return (
        '<div class="score-chart">'
        + "".join(rows)
        + f'<p class="scope">Observed scores · shared bar scale: {axis}.</p></div>'
    )


def _rows(values: tuple[tuple[str, str], ...]) -> str:
    return "".join(
        f'<dl class="fact-row"><dt>{escape(k)}</dt><dd>{escape(v)}</dd></dl>'
        for k, v in values
    )


def _case_links(metric: MetricView) -> str:
    changes = metric.match_changes
    if changes is None:
        return ""
    links = []
    for label, n, ids in (
        ("lost", changes.lost, changes.lost_ids),
        ("gained", changes.gained, changes.gained_ids),
    ):
        title = f"{n:,} {'match' if n == 1 else 'matches'} {label}"
        if not ids:
            links.append(f"<span>{title}</span>")
            continue
        note = (
            f"First {len(ids)} of {n:,} IDs in sorted order."
            if n > len(ids)
            else "All case IDs."
        )
        links.append(
            f"<details><summary>{title}</summary>"
            f'<p class="scope">{note} Based on literal matches to retained references.</p><ol>'
            + "".join(f"<li><bdi>{escape(key)}</bdi></li>" for key in ids)
            + "</ol></details>"
        )
    if changes.both_matched is not None and changes.both_missed is not None:
        links += [
            f"<span>Both matched <strong>{changes.both_matched:,}</strong></span>",
            f"<span>Both missed <strong>{changes.both_missed:,}</strong></span>",
        ]
        return '<div class="pairs">' + "".join(links) + "</div>"
    # Give the two counts the same scale, with zero at the midpoint.
    largest = max(changes.lost, changes.gained)
    if largest:
        links.insert(
            1,
            '<span class="balance" aria-hidden="true">'
            f'<i style="width:{changes.lost / largest * 50:.4f}%"></i>'
            f'<i style="width:{changes.gained / largest * 50:.4f}%"></i></span>',
        )
    return '<div class="pairs">' + "".join(links) + "</div>"


def _case_grid(metric: MetricView) -> str:
    """Show one square per paired case, never a sample or a rounded percentage."""
    changes = metric.match_changes
    if (
        not changes
        or changes.both_matched is None
        or changes.both_missed is None
        or not (changes.lost or changes.gained)
    ):
        return ""
    groups = (
        ("lost", changes.lost),
        ("gained", changes.gained),
        ("shared", changes.both_matched),
        ("missed", changes.both_missed),
    )
    total = sum(count for _, count in groups)
    # At most 40 columns by 10 rows so the marks remain distinct on a phone.
    if not 0 < total <= 400:
        return ""
    rows = math.ceil(total / 40)
    tiles = "".join(
        f'<span class="{category}">' + "<i></i>" * count + "</span>"
        for category, count in groups
    )
    return (
        '<figure class="case-grid"><div class="tiles" aria-hidden="true" '
        f'style="--rows:{rows};--size:{math.ceil(total / rows) * 13}px">{tiles}</div>'
        "<figcaption>One square per case, grouped by outcome.</figcaption></figure>"
    )


def _change_plot(
    metric: MetricView, boundary: tuple[tuple[str, str], ...], *, annotate: bool = False
) -> tuple[str, bool]:
    """Label the observation and policy limit on the same linear scale."""
    interval = metric.interval
    change = (
        metric.change if interval and interval.unit == "pp" else observed_change(metric)
    )
    observation = "Change " + change
    if metric.scores and metric.scores.kind == "loss" and change.endswith("% loss"):
        observation = "Loss " + change.removesuffix(" loss")
    fallback = f'<p class="text-change">{escape(observation)}</p>'
    if not boundary or not interval or interval.threshold is None:
        return fallback, False
    points = [interval.lower, interval.upper, interval.estimate, interval.threshold]
    if interval.neutral is not None:
        points.append(interval.neutral)
    start = min(points)
    span = max(points) - start
    if not all(map(math.isfinite, [*points, span])) or not span:
        return fallback, False

    def pct(value: float) -> float:
        return 6 + 88 * ((value - start) / span)

    minimum = interval.threshold_direction == "minimum"
    cut = pct(interval.threshold)
    excluded = (
        f"left:0;right:{100 - cut:.4f}%" if minimum else f"left:{cut:.4f}%;right:0"
    )
    origin = (
        f'<i class="origin" style="left:{pct(interval.neutral):.4f}%"></i>'
        if interval.neutral is not None and interval.threshold != interval.neutral
        else ""
    )
    failed = next(
        (c for c in metric.checks if c.reason_id == "change" and c.passed is False),
        None,
    )
    labels = ""
    if annotate:
        labels = f'<span class="key cut" style="left:clamp(2em,{cut:.4f}%,100% - 2em)">Limit</span>'
        if origin and interval.neutral is not None:
            labels += f'<span class="key zero" style="left:clamp(3em,{pct(interval.neutral):.4f}%,100% - 3em)">No change</span>'
    tone = "outside" if failed else "inside"
    limit_name = "Minimum" if minimum else "Maximum"
    reference = " ".join(boundary[0])
    check = f' role="group" aria-label="{escape(failed.name)}"' if failed else ""
    return (
        f'<div class="plot {tone}"{check}><div class="labels"><b>{escape(observation)}</b>'
        f"<span>{limit_name} {escape(boundary[1][1])}</span></div>"
        f'<div class="axis" aria-hidden="true"><i class="excluded" style="{excluded}"></i>{origin}{labels}'
        f'<i class="threshold" style="left:{cut:.4f}%"></i>'
        f'<i class="interval" style="left:{pct(interval.lower):.4f}%;width:{pct(interval.upper) - pct(interval.lower):.4f}%"></i>'
        f'<i class="point" style="left:{pct(interval.estimate):.4f}%"></i></div>'
        f'<div class="labels"><span>{escape(reference)}</span>'
        f"<strong>{escape(' '.join(boundary[-1]))}</strong></div></div>"
    ), True


def _quick_result(
    metric: MetricView,
    *,
    multiple: bool,
    mode: Literal["owner", "review", "policy"] = "review",
) -> str:
    e = escape
    role = "Required" if metric.required else "Advisory"
    tone = _tone(metric.decision)
    scores = metric.scores
    label = metric.display_name
    if metric.scope != "overall":
        label += f" / {metric.display_scope}"
    heading = decision_label(metric.decision)
    if multiple or not metric.required:
        heading = f"{role} · {heading}"

    def score(label: str, value: str, detail: str) -> str:
        if scores and scores.kind == "loss":
            value, detail = _score_parts(value, detail)
        return (
            f"<div><dt>{label}</dt><dd>{e(value)}<small>{e(detail)}</small></dd></div>"
        )

    headline = observation(metric) if not multiple else ""
    lead = f"<strong>{e(headline)}</strong> " if headline else ""
    boundary = change_boundary(metric)
    plot, labelled = _change_plot(metric, boundary, annotate=mode == "policy")
    reading = range_reading(metric, concise=True, include_requirement=not labelled)
    direction = (
        {"lower": "Lower is better.", "higher": "Higher is better."}.get(
            scores.direction, ""
        )
        if scores
        else ""
    )
    if scores and scores.kind == "rubric":
        direction = score_caption(metric)
    elif scores and scores.kind == "accuracy" and scores.direction == "higher":
        direction = ""
    if metric.quality_floor == "absent":
        floor = (
            "No minimum accuracy required."
            if scores and scores.kind == "accuracy"
            else ""
        )
    elif metric.quality_floor == "configured":
        floor = "An absolute score requirement also applies."
    else:
        floor = "Absolute score requirement unknown."
    margin = " ".join(boundary[-1]) if boundary and not labelled else ""
    checks = []
    change_failure = False
    for c in metric.checks:
        if c.passed is True:
            continue
        if c.reason_id == "change" and boundary and c.passed is False:
            change_failure = True
            # A labelled plot already names the failed check and its margin.
            if not labelled:
                checks.append(f"<strong>{e(c.display_name)}</strong> · {e(margin)}")
        else:
            checks.append(
                f"<strong>{e(c.display_name)}</strong> · {'Unavailable' if c.passed is None else 'Not met'} · {e(c.observed)} · Required {e(c.required)}"
            )
    if needs_review(metric) and not checks and not change_failure:
        checks.append(e(metric.display_explanation))
    score_pair = (
        '<dl class="scores">'
        + score("Baseline", metric.baseline, metric.baseline_detail)
        + score("Candidate", metric.candidate, metric.candidate_detail)
        + "</dl>"
    )
    links = "" if mode == "policy" else _case_links(metric)
    grid = _case_grid(metric) if mode == "review" else ""
    changes = metric.match_changes
    policy_detail = ""
    owner_summary = (
        mode == "owner"
        and not multiple
        and changes is not None
        and bool(changes.groups)
    )
    if owner_summary and changes:
        assert changes.both_missed is not None and changes.both_matched is not None
        missed = changes.both_missed + changes.lost
        total = missed + changes.both_matched + changes.gained
        explanation = ""
        if metric.quality_floor == "absent" and floor:
            rule = ""
            if (
                boundary
                and metric.interval
                and metric.interval.threshold_direction == "minimum"
                and metric.interval.unit == "pp"
                and metric.interval.threshold is not None
                and metric.interval.threshold < 0
            ):
                points = abs(metric.interval.threshold)
                unit = "point" if points == 1 else "points"
                rule = f"The policy allows a decline of up to {points:.4g} percentage {unit}. "
            explanation = f"<p>{rule}{floor}</p>"
            floor = ""
        comparison = (
            f'<div class="comparison owner-scores">{score_pair}<div>'
            f'<p class="misses">The candidate missed {missed:,} of {total:,}.</p>'
            f'{explanation}<a class="screen-only" href="changes.html">Inspect changed answers</a></div></div>'
        )
    elif grid:
        comparison = f'<div class="case-map"><div>{score_pair}{links}</div>{grid}</div>'
        links = ""
    else:
        comparison = f'<div class="comparison">{score_pair}{plot}</div>'
    if grid or owner_summary:
        interval = metric.interval
        if labelled and interval and not needs_review(metric):
            policy_detail = (
                '<details class="policy-detail print-open">'
                "<summary>See the interval and policy limit</summary>"
                f'<div>{plot}<p class="readout">{e(_interval_summary(interval))}</p></div></details>'
            )
            reading = (
                "An improvement remains uncertain." if _includes_neutral(metric) else ""
            )
        else:
            comparison += plot
    return (
        f'<article><div class="test"><div class="line"><div><strong>{e(label)}</strong>'
        f"<small>{e(metric.count_label)} {e(metric.count)}</small></div>"
        f'<b class="{tone}"><span class="paper policy-label">Recorded policy result</span>{heading}</b></div>'
        + comparison
        + f'<p class="readout">{lead}{e(reading)} {e(direction)} {floor}</p>'
        + policy_detail
        + (
            f'<p class="readout">{e(margin)}</p>'
            if margin and not change_failure
            else ""
        )
        + "".join(f'<p class="exception">{check}</p>' for check in checks)
        + links
        + "</div></article>"
    )


def _metric_detail(metric: MetricView) -> str:
    values = (
        ("Result", f"{metric.display_name} · {metric.display_scope}"),
        (metric.count_label, f"{metric.count} · {metric.count_detail}"),
    )
    return (
        _rows(values)
        + f"<p>{escape(score_caption(metric))}</p>"
        + _score_chart(metric)
        + _boundary_html(metric)
        + (
            f"<p><strong>Suggested follow-up.</strong> {escape(suggested_action(metric))}</p>"
            if needs_review(metric)
            else ""
        )
    )


def _supporting_record(view: ReportView, metrics: list[tuple[int, MetricView]]) -> str:
    """Keep exact checks with their evidence pointers, even in detached print."""
    expanded = any(needs_review(metric) for _, metric in metrics)
    parts = [
        '<details class="support print-open"'
        + (" open" if expanded else "")
        + "><summary>Test record and decision checks</summary><div>"
        '<section class="record"><h2>Test record</h2>',
        _rows(view.subjects),
    ]
    for index, metric in metrics:
        parts.append(
            f"<h3>Result {index} / {escape(metric.display_name)} / {escape(metric.display_scope)}</h3>"
        )
        parts.append(f"<p>{escape(metric.count_detail)}</p>")
        if metric.interval:
            parts.append(f"<p>{escape(_interval_summary(metric.interval))}</p>")
        margin = change_boundary(metric)
        if margin:
            parts.append(f"<p>{escape(' '.join(margin[-1]))}</p>")
        for label, checks in _check_groups(metric.checks):
            if label and expanded:
                parts.append(
                    f'<details class="print-open"><summary>{label}</summary><div>'
                )
            parts.append(
                '<table><thead><tr><th scope="col">Check</th><th scope="col">Observed</th><th scope="col">Required</th><th scope="col">Result</th></tr></thead><tbody>'
            )
            for check in checks:
                parts.append(
                    f'<tr><th scope="row">{escape(check.display_name)}</th><td>{escape(check.observed)}</td>'
                    f"<td>{escape(check.required)}</td><td>{_status(check)}</td></tr>"
                )
            parts.append("</tbody></table>")
            if label and expanded:
                parts.append("</div></details>")
        if not metric.checks:
            parts.append("<p>No individual checks supplied.</p>")
        parts.append(f'<p class="scope">{_record_link(metric.evidence_source)}</p>')
        parts.append(
            f'<p class="screen-only"><a href="technical-report.html#metric-result-{index}">Inspect result {index} in the technical appendix</a></p>'
        )
    parts.append(
        "<h3>What was checked</h3>"
        + _rows(view.assurance)
        + "</section></div></details>"
    )
    return "".join(parts)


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
    structured: bool
    state: str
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

    fact_map = dict(essentials + view.owner_facts)
    scoped = tuple(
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
    # Legacy prose may contain the only restrictions. Preserve it in the open.
    conditions = scoped or review.context
    extras = review.context if scoped else ()
    state = fact_map.get("Owner decision state", "No structured decision supplied.")
    owner_detail = (
        ("Owner decision state", state),
        ("Recommendation", review.recommendation),
    ) + extras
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
        structured=bool(scoped),
        state=state,
        owner_detail=owner_detail,
        facts=fact_map,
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
        content.structured
        and len(review.decision) <= 160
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


def _client_html(
    view: ReportView, content: _ClientContent, *, digest: str, full: bool
) -> str:
    review = view.review
    assert review is not None
    conditions = content.conditions
    e = escape
    is_exception = is_owner_exception(review.decision_state, view.decision)
    use_headline = len(review.decision) <= 160 and not is_exception
    title = review.decision if use_headline else view.title
    subtitle = (
        view.title
        if use_headline
        else "Owner exception"
        if is_exception
        else "Decision brief"
    )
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

    def entries(rows: tuple[tuple[str, str], ...]) -> str:
        return "".join(
            f'<dl class="entry"><dt>{e(k)}</dt><dd>{e(v)}</dd></dl>' for k, v in rows
        )

    if not use_headline:
        conditions = (("Owner decision", review.decision),) + conditions
    if is_exception or not content.structured:
        conditions = (("Decision status", content.state),) + conditions
    elif review.decision_state:
        conditions = tuple(
            ("Owner scope", f"{review.decision_state.capitalize()} · {v}")
            if k == "Intended use"
            else (k, v)
            for k, v in conditions
        )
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
    verification = f'<div class="recipient"><p><strong>Recipient verification</strong> {e(trust)}</p>{guide}</div>'
    snapshot = content.facts.get("Report snapshot identity")
    identities = (
        f'<strong>Evidence statement</strong><div class="identity">{e(digest)}</div>'
        + (
            f'<strong>Report snapshot</strong><div class="identity">{e(snapshot)}</div>'
            if snapshot
            else ""
        )
    )
    rationale = (
        entries(review.summary)
        if review.summary
        else f'<p class="scope">{e(_MISSING_INTERPRETATION)}</p>'
    )
    navigation = _handoff_links(
        view,
        omit=("review.html" if full else "brief.html", "verification.receipt.json"),
    )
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
    fact_details = (
        '<details><summary>Generated facts</summary><div class="detail">'
        + attachments
        + f"<p>{e(content.receipt_note)}</p>"
        + _rows(
            tuple((k, v) for k, v in content.essentials if k.startswith("Result "))
            + content.deferred
        )
        + identities
        + "</div></details>"
    )
    nav = f'<nav aria-label="Review package">{navigation}</nav>'
    limit_list = "<ul>" + "".join(f"<li>{e(v)}</li>" for v in content.limits) + "</ul>"
    if full:
        supporting = (
            "<h2>Decision rationale</h2>"
            + rationale
            + _rows(content.owner_detail)
            + (
                '<details class="support print-open"><summary>Review basis</summary>'
                '<div><section class="basis"><h2>Review basis</h2>'
                + _rows(review.basis)
                + "</section></div></details>"
                if review.basis
                else ""
            )
            + _supporting_record(view, content.metrics)
            + "<h2>Scope and limitations</h2>"
            + limit_list
            + '<div class="tools">'
            + fact_details
            + nav
            + "</div>"
        )
    else:
        supporting = (
            '<div class="tools"><details><summary>Results at a glance</summary><div class="detail">'
            + f"<p>{e(view.summary)}</p>"
            + _rows(view.subjects)
            + "".join(
                _metric_detail(m)
                + f'<a href="technical-report.html#metric-result-{i}">See result {i}: evidence and checks</a>'
                for i, m in content.metrics
            )
            + limit_list
            + "</div></details>"
            + '<details><summary>Decision rationale</summary><div class="detail">'
            + rationale
            + _rows(content.owner_detail)
            + "</div></details>"
            + fact_details
            + nav
            + "</div>"
            + '<section class="paper"><h2>Decision rationale</h2>'
            + rationale
            + "</section>"
        )
    action = (
        f'<div class="action"><strong>Next action</strong>{e(review.next_action)}</div>'
    )
    # A long decision, an exception or unstructured conditions may be the
    # only place that describes what the owner actually authorized.
    heading = (
        f'<h1>{e(title)}</h1><div class="subhead"><span>{e(subtitle)}</span>'
        f"<span>{e(review.byline)}</span></div>"
    )
    follow_up = entries(conditions)
    if use_headline and content.structured:
        heading = f'<div class="decision"><div>{heading}</div>{action}</div>'
    else:
        follow_up += action
    insights = ""
    lead = headline(view)
    finding = (
        f'<p class="readout"><strong>{e(lead[0])} · exploratory</strong> {e(lead[1])}</p>'
        if lead
        else ""
    )
    if findings := summary_lines(view, shown=(lead[1],) if lead else ()):
        insights = (
            '<details class="support"><summary>Case changes and resource use</summary><div>'
            + "<p>The recorded policy result is unchanged.</p>"
            + _rows(tuple(findings))
            + '<a href="technical-report.html#case-review">Inspect cases in this report</a></div></details>'
        )
    body = (
        f'<header class="masthead">{_BRAND_MARK}InvarLock<span class="family">{e(review.label)}</span></header>'
        + _review_navigation(view, "review.html" if full else "brief.html")
        + heading
        + verification
        + f'<section aria-label="Recorded policy result" class="{"single" if single else "multi"}">'
        + policy
        + finding
        + results
        + (f'<p class="scope">{content.more}</p>' if content.more else "")
        + "</section>"
        + follow_up
        + insights
        + supporting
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


def _includes_neutral(metric: MetricView) -> bool:
    i = metric.interval
    return i is not None and i.neutral is not None and i.lower <= i.neutral <= i.upper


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
