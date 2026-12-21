"""Styles shared by the client review pages and their print versions."""

from .html_assets import _REVIEW_NAV_STYLE, _REVIEW_STYLE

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
nav,.tools,.pairs ol,.pairs .scope,.screen-only,section>.readout a{display:none!important}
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
