"""Fixed offline report styles, brand mark and trusted navigation script."""

from __future__ import annotations

import base64
import hashlib

# Paper rendition of docs/assets/invarlock-mark.svg. The bracket/signal geometry
# stays recognizable without an app tile, translucent overprint or tiny dot.
# One ink and a live-text wordmark also survive background-free printing.
_BRAND_MARK = """<svg class="mark" xmlns="http://www.w3.org/2000/svg" width="34" height="34" viewBox="0 0 512 512" aria-hidden="true" focusable="false">
<g transform="translate(256 256) scale(1.55) translate(-256 -256)" fill="none" stroke="currentColor" stroke-width="22" stroke-linecap="round" stroke-linejoin="round">
<path d="M174 150 H126 V362 H174"/>
<path d="M338 150 H386 V362 H338"/>
<path d="M156 292 C 198 212, 230 212, 256 252 S 314 332, 356 242"/>
</g></svg>"""


# Fixed trusted code only; report labels and evidence are never interpolated here.
_METRIC_TABS_SCRIPT = """(() => {
  const main = document.querySelector('main');
  const nav = main && main.querySelector('.metric-navigation');
  const toggle = main && main.querySelector('.metric-display-toggle');
  if (!nav || !toggle) return;
  const links = Array.from(nav.querySelectorAll('a[href^="#metric-group-"]'));
  const headings = links.map(link => document.getElementById(link.hash.slice(1)));
  const panels = headings.map(heading => heading && heading.closest('.metric-group'));
  if (links.length < 2 || panels.some(panel => !panel || !main.contains(panel))) return;
  let active = 0;
  let showingAll = false;
  const indexFor = target => panels.findIndex(panel => panel.contains(target));
  const hashTarget = () => {
    const id = window.location.hash.slice(1);
    return /^metric-(group|result)-[0-9]+$/.test(id) ? document.getElementById(id) : null;
  };
  const update = () => {
    if (showingAll) nav.removeAttribute('role');
    else nav.setAttribute('role', 'tablist');
    links.forEach((link, index) => {
      const panel = panels[index];
      panel.hidden = !showingAll && index !== active;
      if (showingAll) {
        ['role', 'aria-selected', 'aria-controls', 'tabindex'].forEach(attr => link.removeAttribute(attr));
        panel.removeAttribute('role');
        panel.setAttribute('aria-labelledby', headings[index].id);
      } else {
        link.id = 'metric-tab-' + (index + 1);
        link.setAttribute('role', 'tab');
        link.setAttribute('aria-selected', String(index === active));
        link.setAttribute('aria-controls', panel.id);
        link.tabIndex = index === active ? 0 : -1;
        panel.setAttribute('role', 'tabpanel');
        panel.setAttribute('aria-labelledby', link.id);
      }
    });
    toggle.textContent = showingAll ? 'Use metric tabs' : 'Show all metrics';
  };
  const select = (index, focusTab) => {
    active = index;
    update();
    if (focusTab) links[index].focus();
  };
  const remember = index => {
    // Fragment replacement remains local, including file:// reports.
    try { window.history.replaceState(null, '', links[index].hash); } catch (_) {}
  };
  links.forEach((link, index) => {
    link.addEventListener('click', event => {
      if (showingAll || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      select(index, true);
      remember(index);
    });
    link.addEventListener('keydown', event => {
      if (showingAll || event.ctrlKey || event.metaKey || event.altKey) return;
      let next;
      if (event.key === 'ArrowRight') next = (index + 1) % links.length;
      else if (event.key === 'ArrowLeft') next = (index + links.length - 1) % links.length;
      else if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = links.length - 1;
      else return;
      event.preventDefault();
      select(next, true);
      remember(next);
    });
  });
  const followHash = () => {
    const target = hashTarget();
    const index = target ? indexFor(target) : -1;
    if (index < 0) return;
    select(index, false);
    // A queued hashchange can arrive after the reader has tabbed onward.
    const activeElement = document.activeElement;
    if (activeElement === document.body || activeElement === target || activeElement?.hash === location.hash) {
      target.focus();
      target.scrollIntoView({block: 'start'});
    }
  };
  main.querySelectorAll('.results-overview a[href^="#metric-result-"], .findings a[href^="#metric-result-"]').forEach(link => {
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      const target = document.getElementById(link.hash.slice(1));
      const index = target ? indexFor(target) : -1;
      if (index >= 0) {
        select(index, false);
        target.focus();
      }
    });
  });
  toggle.addEventListener('click', () => {
    showingAll = !showingAll;
    update();
  });
  window.addEventListener('hashchange', followHash);
  const initial = hashTarget();
  const initialIndex = initial ? indexFor(initial) : -1;
  const adverse = panels.findIndex(panel => panel.querySelector('.metric.fail, .metric.insufficient'));
  active = initialIndex >= 0 ? initialIndex : Math.max(0, adverse);
  update();
  toggle.hidden = false;
  if (initialIndex >= 0) followHash();
})();"""


_REVIEW_NAV_STYLE = """
@media screen{
  main>nav.views{display:flex;flex-wrap:wrap;align-items:stretch;gap:0 24px;border-bottom:1px solid var(--line);margin:0 0 21px;font-size:14px}
  nav.views a{padding:7px 0 10px;border-bottom:3px solid transparent;color:var(--muted);text-decoration:none}
  nav.views a:hover{color:var(--ink);text-decoration:underline}
  nav.views a[aria-current]{color:var(--ink);font-weight:650;border-color:var(--accent)}
  @media(max-width:850px){
    main>nav.views{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:2px 4px;padding-bottom:6px;margin-bottom:14px}
    nav.views a{text-align:center;padding:7px 2px;border:0;font-size:13px}
    nav.views a[aria-current]{background:var(--graph);color:white;border-radius:3px}
  }
  @media(max-width:610px){main>nav.views{grid-template-columns:repeat(2,minmax(0,1fr))}}
  @media(forced-colors:active){nav.views a[aria-current]{border:2px solid Highlight}}
}
nav.review-footer{display:flex;gap:10px 22px;flex-wrap:wrap;border-top:1px solid var(--line);margin-top:25px;padding:18px 0;font-size:14px}
.review-footer a:first-child{margin-right:auto}
@media print{nav.review-footer,nav.views{display:none}}
"""


_REVIEW_STYLE = """
:root{color-scheme:light;--ink:#231f25;--muted:#62585a;--line:#d9cfc6;--paper:#fcf9f3;--canvas:var(--paper);
  --accent:#942640;--mist:#f3eee7;--pass:#00634c;--fail:#a22d1b;--graph:#10212c;
  --signal:#8af2d0;--limit:#ffbc83;--faint:#c0d3dd;--link:#204e94;
  --serif:Georgia,"Times New Roman",serif;--mono:ui-monospace,monospace
}
@media screen{
  .masthead .mark{color:var(--accent)}
  main .masthead .family{font:12px/1.45 var(--mono);letter-spacing:.045em;text-transform:uppercase}
  main .masthead{padding-bottom:16px;border-bottom:1px solid var(--ink)}
  main a,main summary{color:var(--link);text-underline-offset:.22em}
  main thead{background:#eaf0f9;color:#182f52}
  table{font-variant-numeric:tabular-nums}
  main td:last-child{font-weight:650}
  main .checks-table tr:has(.check-fail){background:#fff0e5}
  main .checks-table tr:has(.check-unknown){background:#fff5cc}
  .opening-comparison{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.1fr);gap:4%;align-items:center;margin:14px 0}
  .opening-comparison>div:only-child{grid-column:1/-1}
  .observation{font:normal clamp(2rem,3.75vw,3.7rem)/1.05 var(--serif);letter-spacing:-.045em;text-wrap:balance;margin:0 0 20px}
  .turnover{font-weight:600;color:var(--accent)}
}
@media screen and (max-width:850px){
  .opening-comparison{grid-template-columns:minmax(0,1fr);gap:4px}
  .observation{font-size:clamp(2rem,8vw,2.85rem);margin-bottom:12px}
  main .masthead .family{font-size:11px}
}
@media print{
  .observation{font:18pt/1.1 var(--serif);margin:6pt 0}
  .turnover{font-size:10pt}
}
@media screen{
  main :is(a,button,summary,[tabindex]):focus-visible{outline:3px solid currentColor;outline-offset:4px}
  main :is(summary,button,nav a){min-height:24px;scroll-margin-block:1.5rem}
  main :is(summary,button,nav a):focus-visible{text-decoration:underline;text-underline-offset:.22em}
  main :is(h2,h3,[id]):target{scroll-margin-top:1.5rem}
}
@media screen and (forced-colors:active){
  main :is(a,button,summary,[tabindex]):focus-visible{outline-color:Highlight}
  main :is(.axis,.boundary-track){border-bottom:1px solid CanvasText}
  main :is(.axis,.boundary-track) i{outline:1px solid CanvasText}
}
.masthead{display:flex;align-items:center;white-space:nowrap;gap:9px;font-weight:700;font-size:17px;letter-spacing:-.03em}
.masthead .mark{flex:none;width:30px;height:30px}
.masthead .family{min-width:0;white-space:normal;margin-left:auto;text-align:right;color:var(--muted);font-size:13px;font-weight:500;letter-spacing:0;overflow-wrap:anywhere}
.boundary.outside{--signal:var(--limit)}
.boundary{background:var(--graph);color:white;padding:20px 24px;border-radius:2px;margin:18px 0;break-inside:avoid;font-variant-numeric:tabular-nums;line-height:1.35}
.boundary figcaption{display:flex;flex-wrap:wrap;gap:4px 12px;justify-content:space-between;font-size:13px;overflow-wrap:anywhere}
.boundary figcaption span{color:var(--faint)}
.boundary-track{position:relative;height:36px;margin:16px 0;background:linear-gradient(#ffffff38,#ffffff38) center/100% 1px no-repeat}
.boundary-track i{position:absolute;top:0;height:100%}
.boundary-track .zero{border-left:1px dashed var(--faint)}
.boundary-track .cut{border-left:2px solid var(--limit)}
.boundary-track .band{height:6px;top:15px;background:var(--signal);border-radius:3px}
.boundary-track .point{width:12px;height:12px;top:12px;margin-left:-6px;background:white;border:2px solid var(--graph);border-radius:50%}
.boundary-key{display:flex;gap:6px 16px;flex-wrap:wrap;font-size:12px;color:var(--faint)}
.boundary-key span{display:flex;align-items:center;gap:6px}
.boundary-key span:before{content:"";height:12px}
.boundary-key .point:before{height:8px;width:8px;border-radius:50%;background:white}
.boundary-key .band:before{height:4px;width:16px;background:var(--signal)}
.boundary-key .cut:before{border-left:2px solid var(--limit)}
.boundary-key .zero:before{border-left:1px dashed var(--faint)}
dl.change-boundary{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;border-top:1px solid #ffffff45;margin:16px 0 0;padding-top:14px}
.change-boundary div{display:flex;flex-direction:column;justify-content:space-between;gap:5px;overflow-wrap:anywhere}
.change-boundary dt{font-size:12px;color:var(--faint)}
.change-boundary dd{margin:0;font-size:20px;font-weight:600;letter-spacing:-.02em}
.change-boundary div:last-child dd{color:var(--signal)}
.outside .change-boundary div:last-child dd{color:var(--limit)}
@media screen and (max-width:760px){
.boundary{padding:16px}
dl.change-boundary{display:block}
.change-boundary div{flex-direction:row;align-items:baseline;padding:3px 0}
.change-boundary dd{font-size:16px;text-align:right}
}
@media print{
.masthead{font-size:11pt}.masthead .mark{width:22px;height:22px}
.boundary{padding:8px 12px;margin:8px 0;print-color-adjust:exact;-webkit-print-color-adjust:exact}
.boundary-track{margin:2px 0;transform:scaleY(.8)}
.boundary figcaption,.boundary-key,.change-boundary dt{font-size:8pt}
dl.change-boundary{margin-top:6px;padding-top:6px}.change-boundary dd{font-size:11pt}
}
"""


_CSS = (
    _REVIEW_STYLE
    + """
.allowed-key{width:16px;height:10px;background:var(--allowed);border:1px solid var(--neutral)}
:root{--teal:var(--pass);--red:var(--fail);--amber:#826219;--range:#315b91;--allowed:#edf4ed;--neutral:#7b8779}
*{box-sizing:border-box}
body{margin:0;background:var(--canvas);color:var(--ink);font:15px/1.55 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
a{color:#145d7b}main{max-width:1120px;margin:0 auto;background:var(--paper);padding:32px 48px 48px}
h1,h2,h3,h4,h5,p{margin-top:0}h1,h2,h3,h4,h5,p,li,dd{overflow-wrap:anywhere}h1{font-size:36px;line-height:1.15;letter-spacing:-.03em;margin-bottom:14px}h2{font-size:18px;line-height:1.3;letter-spacing:-.02em;margin-bottom:0}h3,h4{font-size:20px;line-height:1.3;margin-bottom:10px}
.hero{margin:18px 0 26px;border-top:1px solid var(--line);padding-top:22px}
.hero .verdict h2{color:var(--teal)}.hero.fail .verdict h2{color:var(--red)}.hero.insufficient .verdict h2{color:var(--amber)}.hero.unavailable .verdict h2{color:var(--muted)}
.verdict{min-width:0}.decision-summary{max-width:65ch;margin-bottom:0;overflow-wrap:anywhere;font-size:16px;color:var(--muted)}.decision-summary strong{color:var(--ink);font-weight:650}
.assurance{min-width:0}.assurance h2{font-size:13px;margin:0 0 10px;color:var(--muted)}.assurance dl{margin:0}.assurance dl>div{padding:8px 0;border-bottom:1px solid var(--line);font-size:12px}.assurance dl>div:last-child{border:0}.assurance dt{color:var(--muted)}.assurance dd{margin:0;overflow-wrap:anywhere}.next-steps{margin-top:22px}
.eyebrow{margin-bottom:10px}
.eyebrow{font-size:13px;font-weight:550;color:var(--muted)}
.badge{display:inline-block;font-size:13px;font-weight:700;border:1px solid currentColor;border-radius:5px;padding:2px 8px;white-space:nowrap}
.pass .badge,.badge.pass{color:var(--teal);background:#eef8f4}.fail .badge,.badge.fail{color:var(--red);background:#fff1f2}.insufficient .badge,.badge.insufficient{color:var(--amber);background:#fff8e6}
.panel,.metric{border-top:1px solid var(--line);padding:20px 0}.panel{margin:14px 0}.panel h2{font-size:20px;margin-bottom:12px}.metric{margin-bottom:24px}
.section-heading{display:flex;align-items:baseline;justify-content:space-between;gap:16px;margin:24px 0 12px}.section-heading p{font-size:13px;color:var(--muted);margin:0}
.comparison-table{table-layout:fixed;margin-top:0}.comparison-table th:first-child{width:23%}.comparison-table td{width:38.5%;overflow-wrap:anywhere}.comparison-table .different{background:#edf6f4}.side-label{display:none}.different-label{display:block;font-size:12px;font-weight:400;color:#315e76}
.shared-context{border:0;border-top:1px solid var(--line);border-radius:0;margin:12px 0 0;background:transparent}.shared-context summary{padding:12px 0}.shared-context .detail-content{padding:0}
.context-list{display:grid;grid-template-columns:minmax(120px,1fr) 3fr;gap:8px 18px;margin:0}.context-list dt{font-weight:650;font-size:13px}.context-list dd{margin:0;overflow-wrap:anywhere;font-size:14px}
.change-notes{font-size:13px;color:var(--muted);margin:14px 0 0;padding-left:20px}.change-notes li+li{margin-top:6px}
.metric-heading{display:flex;align-items:flex-start;justify-content:space-between;gap:16px}.metric-heading>div{min-width:0}.metric h3,.metric h4{overflow-wrap:anywhere}.metric-heading>.badge{flex-shrink:0}.scope{font-size:13px;color:var(--muted);margin:4px 0}.metric-explanation{margin:10px 0 18px}
.values{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border:1px solid var(--line);border-radius:8px;background:var(--paper);overflow:hidden;margin:0}
.value{padding:12px;border-right:1px solid var(--line);min-width:0}.value:last-child{border:0}.value dt{font-size:13px;color:var(--muted)}.value dd{margin:4px 0 0;font-size:26px;font-weight:650;line-height:1.2;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.value small{display:block;margin-top:5px;font:12px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--muted);letter-spacing:0}.interval{margin:22px 0}.interval svg{display:block;width:100%;height:auto}.interval figcaption{overflow-wrap:anywhere;font-size:13px;color:var(--muted);margin-top:8px}.axis{stroke:var(--line);stroke-width:2}.range{stroke:var(--range);stroke-width:7;stroke-linecap:round}.estimate{fill:var(--paper);stroke:var(--range);stroke-width:3}.threshold{stroke:var(--red);stroke-width:2}.neutral{stroke:var(--neutral);stroke-width:1.5;stroke-dasharray:3 4}.allowed{fill:var(--allowed)}.tick{stroke:var(--neutral);stroke-width:1.5}.legend{display:block;margin-top:4px}.chart-annotations{min-height:24px;position:relative;font-size:12px;font-variant-numeric:tabular-nums}.chart-label{position:absolute;max-width:72%;overflow-wrap:anywhere}.chart-label.middle{transform:translateX(-50%)}.chart-label.end{transform:translateX(-100%)}.limit-label{top:0;color:var(--red)}.interval-plot{position:relative}.interval-bounds{position:absolute;inset:0;pointer-events:none;font-size:12px;font-variant-numeric:tabular-nums}.bound-label{bottom:calc(47.222222% + 10px);line-height:1.2;font-weight:650}.chart-key{display:inline-block;margin-right:18px}.chart-key i,.legend i{display:inline-block;margin-right:7px;vertical-align:middle}.estimate-key{width:10px;height:10px;border:2px solid var(--range);border-radius:50%}.interval-key{width:16px;border-top:3px solid var(--range)}.neutral-key{width:16px;border-top:2px dashed var(--neutral)}.threshold-key{height:12px;border-left:2px solid var(--red)}.axis-labels{position:relative;height:22px;font-size:13px;font-variant-numeric:tabular-nums;color:var(--muted)}.axis-labels span{position:absolute;transform:translateX(-50%);white-space:nowrap}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin-top:16px}caption{text-align:left;font-weight:650;padding:0 0 8px}th{text-align:left;color:var(--muted);font-size:13px;font-weight:650}th,td{padding:11px 12px;border-bottom:1px solid var(--line);vertical-align:top}th:first-child,td:first-child{padding-left:0}td:last-child,th:last-child{padding-right:0}tbody tr:last-child td,tbody tr:last-child th{border-bottom:0}
.interval-reading{margin:18px 0;font-size:14px}.interval-reading h4,.interval-reading h5{font-size:14px;margin:0 0 10px}.interval-reading dl{display:grid;grid-template-columns:100px minmax(0,1fr);gap:10px 16px;margin:0}.interval-reading dt{font-weight:650}.interval-reading dd{margin:0;color:var(--muted)}.interval-basis{margin:16px 0}.interval-basis p{font-size:14px;line-height:1.6}@media(max-width:600px){.interval-reading dl{grid-template-columns:1fr;gap:5px}.interval-reading dd+dt{margin-top:8px}}
.check-label{display:none}.context-heading{font-size:14px;margin:14px 0 8px}.checks-table td{white-space:normal;overflow-wrap:anywhere}.checks-table td:last-child{white-space:nowrap;overflow-wrap:normal}.checks-table th[scope="row"]{width:48%}.check-detail{display:block;font-size:13px;font-weight:400;margin-top:4px;color:var(--muted)}.check-fail{color:var(--red);font-weight:650}.check-pass{color:var(--teal)}.check-unknown{color:var(--amber)}.notes{font-size:13px;color:var(--muted);padding-left:20px;margin-bottom:0}.notes li+li{margin-top:6px}
.panel dl{margin:0}.panel dt{font-size:13px;font-weight:650;margin-top:10px}.panel dt:first-child{margin-top:0}.panel dd{margin:3px 0 0;color:var(--muted);font-size:14px;overflow-wrap:anywhere}.panel ol,.panel ul{padding-left:20px;font-size:14px;margin:0}.panel li+li{margin-top:8px}
.limits{color:var(--muted);font-size:14px;margin:24px 0}.limits h2{font-size:18px;margin-bottom:8px}.limits li+li{margin-top:6px}
details{border:1px solid var(--line);border-radius:8px;background:var(--paper);margin:10px 0}summary{overflow-wrap:anywhere;padding:14px 18px;font-size:14px;font-weight:650;cursor:pointer}details .detail-content{padding:0 18px 18px}pre{font:13px/1.6 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f6f2;border-radius:6px;padding:14px;max-height:480px;overflow:auto}code{overflow-wrap:anywhere}.footer{color:var(--muted);font-size:13px;margin-top:26px;border-top:1px solid var(--line);padding-top:16px}
a:focus-visible,summary:focus-visible,[tabindex]:focus-visible{outline:3px solid #277b91;outline-offset:4px}a,[tabindex]{scroll-margin-top:20px}.metric-group:target,.metric:target{border-color:#277b91}
.report-heading{margin:24px 0 14px}.report-heading h1{font-size:24px;margin:0}.report-heading>p:last-child{margin:0;color:var(--muted);font-size:15px}.review-context h2{font-size:14px;color:var(--muted);margin-bottom:10px}
.review-subjects{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin:0 0 16px}.review-subjects>div{min-width:0;border-left:2px solid var(--line);padding-left:14px}.review-subjects dt{font-size:12px;font-weight:650;color:var(--muted);margin-bottom:4px}.review-subjects dd{font-size:16px;font-weight:600;margin:0;overflow-wrap:anywhere}.context-status{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;list-style:none;padding:0;margin:0 0 12px;font-size:12px;color:var(--muted)}.context-status li{padding:10px 12px;background:#f5f6f2;border-radius:3px}.hero .verdict h2{font-size:32px;letter-spacing:-.03em;line-height:1.2;margin:0 0 14px}.interpretation-note{font-size:12px;color:var(--muted);max-width:90ch;margin:0 0 24px}.findings{border:0;padding:12px 0}.findings p:last-child{margin:12px 0 0;font-size:13px}.next-steps{background:#eef6f4;padding:20px 24px;border:0;border-radius:8px}.next-steps h3{font-size:13px;text-transform:uppercase;letter-spacing:.06em;margin-top:18px}.limits{border:0;border-top:1px solid var(--line);padding:20px 0}.section-heading>h2{font-size:24px}.metric-heading h3,.metric-heading h4{font-size:23px}.metric{border-top:3px solid var(--ink)}
@media screen and (max-width:650px){main{padding:20px 18px 40px;margin:0;border-top:0}.review-subjects{grid-template-columns:1fr!important}.context-status{grid-template-columns:1fr!important}.assurance{border:0;padding:0}h1{font-size:29px}.metric,.panel{padding:16px 0}.next-steps{padding:16px}.values{grid-template-columns:repeat(2,minmax(0,1fr))}.value:nth-child(2){border-right:0}.value:nth-child(-n+2){border-bottom:1px solid var(--line)}.value dd{font-size:20px}.family{max-width:160px}.section-heading{display:block}.section-heading p{margin-top:5px}.metric-heading{gap:8px;flex-direction:column}th,td{padding:10px 8px}.context-list{grid-template-columns:1fr}.context-list dd{margin-bottom:6px}.comparison-table{font-size:13px}.comparison-table thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}.comparison-table,.comparison-table tbody,.comparison-table tr,.comparison-table th,.comparison-table td{display:block;width:100%}.comparison-table th:first-child{width:100%}.comparison-table tbody tr{padding:10px 12px;border-bottom:1px solid var(--line)}.comparison-table tbody th,.comparison-table tbody td{padding:5px 0;border:0}.comparison-table .different-label{display:inline;margin-left:8px}.side-label{display:block;font-size:11px;color:var(--muted);font-weight:500;margin-bottom:2px}.checks-table{min-width:0}.checks-table caption{display:block;width:100%}.checks-table thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}.checks-table,.checks-table tbody,.checks-table tbody tr,.checks-table tbody th,.checks-table tbody td{display:block;width:100%}.checks-table th[scope="row"]{width:100%}.checks-table tbody tr{padding:12px 0;border-bottom:1px solid var(--line)}.checks-table tbody th,.checks-table tbody td{border:0;padding:5px 0}.checks-table tbody td{display:grid;grid-template-columns:90px minmax(0,1fr);white-space:normal;overflow-wrap:anywhere}.check-label{display:block;font-weight:400;color:var(--muted)}.interval{margin-inline:0}}
.unavailable .badge,.badge.unavailable{color:var(--muted);background:#f5f6f2}
.change-summary{font-size:14px;margin:14px 0 0}.review-action{font-size:15px;margin:14px 0}.result-counts{font-size:13px;font-weight:650;font-variant-numeric:tabular-nums}.finding-status{font-size:12px;font-weight:700;display:block;margin-bottom:3px}.finding-status.fail{color:var(--red)}.finding-status.insufficient{color:var(--amber)}.finding-status.unavailable{color:var(--muted)}
@page{margin:14mm;@bottom-left{content:"InvarLock · Model change review";font:8pt sans-serif;color:#62695e}@bottom-right{content:"Page " counter(page) " of " counter(pages);font:8pt sans-serif;color:#62695e}}
.identity-list>div{margin-bottom:10px;break-inside:avoid}.identity-list dt{font-size:12px;font-weight:650}.identity-list dd{margin:3px 0 0;font-size:12px;overflow-wrap:anywhere}
.fact-record{display:grid;grid-template-columns:180px minmax(0,1fr);gap:16px;padding:10px 0;margin:0;border-bottom:1px solid var(--line);font-size:13px}.fact-record dt{font-weight:650}.fact-record dd{margin:0}@media(max-width:600px){.fact-record{display:block}.fact-record dd{margin-top:5px}}
@media print{.fact-record{display:grid;grid-template-columns:140px minmax(0,1fr);font-size:8pt;padding:5px 0;break-inside:avoid}p{break-inside:avoid}*:focus{outline:none!important}.report-heading{padding:16px 0 12px;margin-bottom:12px}.report-heading h1{font-size:25pt}.report-heading .eyebrow{margin-bottom:6px}.interpretation-note{font-size:9pt;margin-bottom:14px}.review-context h2{margin-bottom:10px}.review-subjects{margin-bottom:10px}.review-subjects dd{font-size:10pt}.context-status{gap:8px;margin-bottom:8px}.context-status li{padding:6px 8px}.change-summary{font-size:10pt;margin-top:8px}.decision-summary{font-size:10pt}.hero .verdict h2{font-size:19pt;margin-bottom:10px}.review-action{font-size:10pt;margin-bottom:12px}.findings{padding:12px 0}.interval-reading h5{break-after:avoid}.interval-reading dt,.interval-reading dd{break-inside:avoid}.metric-lead{break-inside:avoid}.metric-explanation,caption,thead{break-after:avoid}.metric .checks-table{break-inside:avoid;font-size:9pt}body{background:white;font-size:10pt}main{max-width:none;padding:0;margin:0;box-shadow:none;border-top:0}.hero{display:block;margin-top:12px;padding:10px 0;break-inside:auto}.verdict{break-inside:avoid}.assurance{margin-top:12px;padding:0;border:0}.assurance dl>div{grid-template-columns:140px 1fr;padding:6px 0;break-inside:avoid}h1{font-size:25pt}.metric,.panel{padding:15px}.panel{margin:12px 0}details{break-inside:auto}details::details-content{display:block!important;content-visibility:visible!important;height:auto!important}details>.detail-content{display:block!important}details.evidence-detail:not([open])::details-content{display:none!important;content-visibility:hidden!important}details.evidence-detail:not([open])>.detail-content{display:none!important}summary{break-after:avoid}details>summary::marker{content:""}pre{max-height:none}.footer{font-size:9pt}.scroll{overflow:visible}a{color:inherit}.metric-group[hidden]{display:block!important}.metric-navigation,.metric-display-toggle,.metric-group>.section-heading>a{display:none}.overview-table,.checks-table{min-width:0;font-size:8pt;table-layout:fixed}.overview-table th{font-size:8pt}.overview-scroll{padding:0;border:0}.overview-table th,.overview-table td{padding:6px 4px}.overview-table .badge{font-size:8pt}.section-heading,.metric-heading,h2,h3,h4{break-after:avoid}tr,.interval{break-inside:avoid}.review-context,.findings,.limits,.next-steps,.notes{break-inside:auto}details.evidence-detail:not([open])>summary::after{content:" — available in HTML and original evidence";font-weight:400;font-size:9pt;color:var(--muted)}.checks-table td{white-space:normal}}
"""
)


_APPENDIX_STYLE = """
:root{--ink:#14223a;--muted:#495a75;--line:#cdd7e4;--paper:#fafbff;--accent:var(--link)}
main{max-width:1024px;box-shadow:none;margin:0 auto;overflow-wrap:anywhere}
a,.mark,summary{color:var(--link)}
.appendix-title{display:flex;align-items:baseline;gap:6px 20px;justify-content:space-between;flex-wrap:wrap}
.appendix-title h1{margin:0;font-size:clamp(26px,4vw,36px)}
.appendix-title b{font-size:18px}
.metric-lead .boundary{margin:0;border-radius:0;padding:12px}
.metric-lead .change-boundary{margin:0;padding:0;border:0}
.metric-lead .values:has(+.boundary){border-bottom-right-radius:0;border-bottom-left-radius:0}
@media screen{
  .appendix-title+.scope{margin:6px 0 8px;font-size:14px}
  details.subjects{border-top:1px solid var(--line)}
  .subjects summary{font-size:14px;padding:8px 0}
  .check-overview{display:flex;align-items:baseline;justify-content:space-between;flex-wrap:wrap;gap:2px 16px;padding:12px 0;border-bottom:2px solid var(--ink)}
  .check-overview strong{font:600 15px/1.45 var(--mono)}
  .check-overview+.metric{margin-top:18px}
  .metric-lead .metric-heading>div{display:flex;flex-wrap:wrap;gap:0 14px;align-items:baseline}
  .metric-lead .metric-explanation{margin:6px 0 12px}
  .metric-lead .values{border-radius:0;background:#eaf0f9}
  .metric-lead .value dt{font-weight:560}
  .metric-lead .value dd{font-size:clamp(20px,3vw,28px);font-variant-numeric:tabular-nums}
  .metric-lead .metric-heading{margin:0}
  .checks-table td{font-variant-numeric:tabular-nums}
  .checks-table td:last-child{font-weight:600}
  .checks-table .check-detail{font-weight:400}
}
.check-jump{display:inline-block;font-weight:600;font-size:14px;text-underline-offset:3px;padding:6px 0}
#decision-checks{scroll-margin-top:18px}
@media print{.check-jump{display:none}}
.appendix-title .pass{color:var(--teal)}.appendix-title .fail{color:var(--red)}
.subject-pair{margin:12px 0;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px 28px}
.subject-pair dt{color:var(--muted);font-size:13px}
.subject-pair dd{margin:0;font-size:14px}
.exceptions{padding-left:20px;margin:10px 0}
.visually-hidden{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden;white-space:nowrap}
.metric,.panel{border:0;box-shadow:none;padding:0;background:transparent}
.metric{margin:20px 0 30px}
.values{background:#f1f3ff;border:0;border-radius:12px}
.value small{font:13px/1.4 system-ui,sans-serif}
.value dd{font-size:21px;letter-spacing:-.025em}
.metric-explanation{font-size:14px}
.checks-table th,.checks-table td{padding:8px 10px}
details{border:0;border-bottom:1px solid var(--line);border-radius:0;margin:0}
summary{padding:12px 0;font-weight:550}
details .detail-content{padding:0 0 14px}
.interval{background:transparent;margin:12px 0}
.scope{margin:6px 0}
.follow-up{font-size:14px;max-width:78ch}
@media screen and (max-width:650px){.subject-pair{grid-template-columns:1fr}.checks-table th,.checks-table td{padding:6px 0}}
@media print{.value dd{font-size:12pt}.value small{font-size:8pt}}
"""


_MULTI_RESULT_STYLE = """
@media screen and (max-width:650px){
  .metric .result-details{margin:10px 0 0}
  .metric .result-details>summary{font-weight:600;min-height:44px}
  .metric .values{margin:12px 0}
  .metric .value{padding:10px}
  .metric .metric-heading{gap:5px}
  .metric-group .metric{margin:12px 0}
}
.priority-checks{font-variant-numeric:tabular-nums;font-size:14px;overflow-wrap:anywhere}
.priority-checks dl{margin:0}
.priority-checks dl div{border-top:1px solid var(--line);margin-top:10px;padding-top:9px;break-inside:avoid}
.priority-checks dd{display:flex;flex-wrap:wrap;align-items:baseline;gap:2px 12px;justify-content:space-between;margin:0;font-size:17px;font-weight:600}
.priority-checks dd span{font-size:14px;font-weight:450}
@media screen{.priority-checks{background:var(--graph);color:white;border-radius:4px;padding:16px 20px}.priority-checks dl div{border-color:#50616c}.priority-checks dd span{color:#dbe7ed}}
@media screen and (max-width:980px){
 .results-overview .overview-scroll{padding:0 10px}
 .results-overview .overview-table{min-width:0;margin:0;display:block}
 .overview-table thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
 .overview-table caption,.overview-table tbody{display:block}
 .overview-table tbody tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));padding:10px 0;border-top:1px solid var(--line);gap:6px}
 .overview-table tbody tr>*{padding:0;border:0;overflow-wrap:anywhere;font-size:14px;white-space:normal}
 .overview-table th,.overview-table td:nth-child(2),.overview-table td:nth-last-child(-n+2){grid-column:1/-1}
 .overview-table td[data-label]:before{display:block;content:attr(data-label);font-size:12px;color:var(--muted)}
 .overview-table .scope{margin:0}
 .overview-table td:nth-last-child(2):before{display:inline;margin-right:6px}
 .overview-table .overview-checks{padding-left:18px}
}

.metric-group>.section-heading h3{font-size:22px;margin:0}.metric-group>.section-heading>a{font-size:13px}.results-overview{margin:18px 0}.results-overview .section-heading p{max-width:48ch}.overview-scroll{border:1px solid var(--line);border-radius:8px;background:var(--paper);padding:4px 16px}.overview-table{margin:12px 0;min-width:840px}.overview-table a,.overview-table .scope{display:block}.overview-table .badge{white-space:normal}.overview-table tbody th{font-size:14px}.overview-table td{font-variant-numeric:tabular-nums}.overview-checks{margin:0;padding-left:16px}.overview-checks li+li{margin-top:4px}
.metric-controls{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin:18px 0}.metric-navigation{min-width:0;display:flex;flex-wrap:wrap;gap:8px}.metric-navigation a{max-width:100%;overflow-wrap:anywhere;display:block;padding:9px 14px;border:1px solid var(--line);border-radius:8px;background:var(--paper);font-weight:650;text-decoration:none}.metric-navigation a:hover{border-color:#277b91;background:#eaf3f7}.metric-navigation span{display:block;color:var(--muted);font-size:13px;font-weight:400}.metric-navigation [role="tab"][aria-selected="true"]{border-color:#145d7b;background:#e4f1f7;box-shadow:inset 0 -3px #145d7b}.metric-display-toggle{font:inherit;font-size:13px;border:1px solid var(--line);border-radius:7px;background:var(--paper);color:#145d7b;padding:9px 12px;cursor:pointer}.metric-display-toggle:focus-visible{outline:3px solid #277b91;outline-offset:4px}
"""


_STANDALONE_STYLE = """
@media screen{
  .report-heading{display:flex;align-items:baseline;justify-content:space-between;gap:4px 18px;flex-wrap:wrap;margin:16px 0 4px}

  .report-heading>p:last-child{font-size:13px}
  .interpretation-note{max-width:none;margin-bottom:0}
  .hero{border-bottom:1px solid var(--line);padding-bottom:20px}
  .hero .eyebrow{display:inline;margin-right:10px;font-weight:500}
  .hero .verdict h2{display:inline;font-size:1.25rem;line-height:1.25}
  .hero .verdict:not(:has(.observation)) h2{display:block;font:normal clamp(2rem,4.2vw,3.25rem)/1.15 var(--serif);margin:6px 0 12px}
  .hero .assurance dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));gap:0 22px}


  .hero .assurance{border-top:1px solid var(--line);padding:16px 0 0;margin-top:14px}
  .hero .assurance h2{font-size:16px}
  .hero .assurance dl>div{font-size:14px;line-height:1.45;padding:12px 0}
  .hero .assurance dt{font-size:13px;font-weight:600;margin-bottom:3px;overflow-wrap:anywhere}
  .hero .assurance .recipient-status>div{border-bottom:1px solid var(--line)}

  .hero .review-action strong{font-size:13px;margin-right:10px;color:var(--accent)}
  .hero .verdict .review-action{margin:12px 0;padding-top:14px;border-top:1px solid var(--ink)}

  .reading-label{display:flex;flex-wrap:wrap;align-items:baseline;gap:2px 14px;justify-content:space-between;margin:16px 0 10px}
  .reading-label span{color:var(--muted);font-size:13px}
  .scores-at-a-glance{display:flex;flex-wrap:wrap;margin:12px 0;gap:12px;font-variant-numeric:tabular-nums}
  .scores-at-a-glance>div{flex:1 1 0;max-width:100%}
  .scores-at-a-glance dt{font-size:13px;color:var(--muted)}
  .scores-at-a-glance dd{overflow-wrap:break-word;font:normal clamp(1.35rem,2.6vw,2.4rem)/1.25 var(--serif);letter-spacing:-.04em;margin:2px 0}
  .scores-at-a-glance div:last-child dd{color:var(--accent)}
  .scores-at-a-glance small{font:12px/1.5 system-ui,sans-serif;display:block;font-weight:450;letter-spacing:0;color:var(--muted)}
  .hero .boundary{margin:0}
  .hero .change-boundary{margin-top:12px;padding-top:10px}
  .hero .change-boundary dd{font-size:17px}
  .decision-notes{border:0;background:none;margin:0}
  .decision-notes summary{padding:6px 0}
  .report-jumps{display:flex;gap:0 20px;flex-wrap:wrap;font-size:14px;font-weight:600}
  .report-jumps a{padding:6px 0;text-underline-offset:.21em}

}
@media screen and (max-width:800px){


  .hero .boundary{padding:14px}
  .hero .scores-at-a-glance{gap:8px}
  .hero .scores-at-a-glance dd{font-size:clamp(1.15rem,5.85vw,1.9rem)}
  .report-jumps{gap:0 14px}
}
@media print{.report-jumps,.reading-label,.scores-at-a-glance{display:none}}
"""


def _report_script(*, enabled: bool) -> tuple[str, str]:
    """Pair the fixed script with the policy authorizing those exact bytes."""
    if not enabled:
        return "", ""
    from invarlock import report_explorer

    script = _METRIC_TABS_SCRIPT + "\n" + report_explorer.SCRIPT
    digest = base64.b64encode(hashlib.sha256(script.encode("utf-8")).digest()).decode(
        "ascii"
    )
    return script, f" script-src 'sha256-{digest}';"
