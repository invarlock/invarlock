"""Shared, non-authoritative presentation of explicit comparison facts.

Builders retain each evidence family's own validation and trust rules. These
views never authorize a signer, replay a score, or change a stored decision.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from html import escape as html_escape
from typing import Any, Literal

from invarlock.report_distributions import display_precision
from invarlock.report_insights import CaseReview
from invarlock.report_resources import Resource

_DISPLAY_CONTROL_RE = re.compile(
    r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069]"
)
_TERMINAL_CONTROL_RE = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069]"
)


def visible_controls(value: str) -> str:
    """Render control and bidirectional formatting characters visibly."""
    return _DISPLAY_CONTROL_RE.sub(
        lambda match: f"\\u{ord(match.group()):04x}",
        value,
    )


def terminal_text(value: str) -> str:
    """Make one dynamic terminal value unable to create or reorder lines."""
    return _TERMINAL_CONTROL_RE.sub(
        lambda match: f"\\u{ord(match.group()):04x}",
        value,
    )


def escape(value: str, quote: bool = True) -> str:
    """Show terminal control bytes literally before escaping report markup."""
    visible = visible_controls(value)
    return html_escape(visible, quote=quote)


def markdown_text(value: str) -> str:
    """Keep untrusted fields on one line and out of Markdown syntax."""
    value = escape(value, quote=False).replace("\n", " ").replace("\r", " ")
    for ch in "|\\`*[]()":
        value = value.replace(ch, f"&#{ord(ch)};")
    return re.sub(r"(?<!\w)_|_(?!\w)", "&#95;", value)


def xml_text(value: str) -> str:
    """Render controls visibly and replace characters forbidden by XML 1.0."""
    return "".join(
        character
        if character in "\t\n\r"
        or "\u0020" <= character <= "\ud7ff"
        or "\ue000" <= character <= "\ufffd"
        or "\U00010000" <= character <= "\U0010ffff"
        else (
            f"\\u{ord(character):04x}"
            if ord(character) <= 0xFFFF
            else f"\\U{ord(character):08x}"
        )
        for character in visible_controls(value)
    )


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


@dataclass(frozen=True)
class CheckView:
    name: str
    observed: str
    required: str
    passed: bool | None
    explanation: str = ""
    reason_id: str = ""

    def __post_init__(self) -> None:
        # Compatibility translation at the presentation boundary only.
        if not self.reason_id:
            from invarlock.report_reading import check_reason

            object.__setattr__(self, "reason_id", check_reason(self.name))

    @property
    def display_name(self) -> str:
        """Use the comparison label while retaining the original check name."""
        return (
            "Candidate " + self.name[8:]
            if self.name.startswith("Subject ")
            else self.name
        )


@dataclass(frozen=True)
class IntervalView:
    lower: float
    upper: float
    estimate: float
    threshold: float | None
    label: str
    unit: str
    threshold_direction: str | None = None
    neutral: float | None = None
    method: str = ""
    basis: tuple[str, ...] = ()

    def display(self, value: float, *, signed: bool = False) -> str:
        """Distinguish the bounds and policy markers without magnifying resampling noise."""
        bounds = (self.lower, self.upper)
        compared = bounds if value in bounds else (value,)
        points = (*compared, self.threshold, self.neutral)
        digits = display_precision(*(v for v in points if v is not None), digits=4)
        return number(value, signed=signed, digits=digits)


def display_label(value: str) -> str:
    """Present metric/scope identifiers only; leave authored text unchanged."""
    prefix = ""
    for component in ("Deterministic · ", "Judge · "):
        if value.startswith(component):
            prefix, value = component, value[len(component) :]
            break
    acronyms = {
        "qa": "QA",
        "nll": "NLL",
        "utf8": "UTF-8",
        "utf-8": "UTF-8",
        "f1": "F1",
        "api": "API",
        "http": "HTTP",
    }
    if value.lower() in acronyms:
        return prefix + acronyms[value.lower()]
    tokens = re.split(r"[_-]", value)
    if len(tokens) < 2 or any(
        re.fullmatch(r"[A-Za-z0-9]+", token) is None for token in tokens
    ):
        return prefix + value
    words = []
    index = 0
    while index < len(tokens):
        word = tokens[index]
        if word.lower() == "utf" and tokens[index + 1 : index + 2] == ["8"]:
            word = "utf8"
            index += 1
        words.append(acronyms.get(word.lower(), word))
        index += 1
    words[0] = words[0][0].upper() + words[0][1:]
    return prefix + " ".join(words)


@dataclass(frozen=True)
class ScoreView:
    """Typed display facts from validated records, never inferred from labels."""

    kind: str
    baseline: float | None
    candidate: float | None
    direction: str

    def labels(
        self, unit: str, *, percentage: bool = False, limits: tuple[float, ...] = ()
    ) -> tuple[str, str]:
        """Keep scores distinct from each other, policy limits and a perfect score."""
        scale = 100 if percentage else 1
        values = (self.baseline, self.candidate, *limits)
        points = [v * scale for v in values if v is not None]
        if self.kind in {"accuracy", "rubric"} or percentage:
            points.append(scale)
        digits = display_precision(*points, digits=4)
        suffix = "%" if percentage else " " + unit

        def label(value: float | None) -> str:
            if value is None:
                return "Unavailable"
            return number(value * scale, digits=digits) + suffix

        return label(self.baseline), label(self.candidate)


@dataclass(frozen=True)
class AnswerGroup:
    """One exact-match transition. Scored text is optional and bounded."""

    gained: bool
    punctuation: bool
    count: int
    examples: tuple[tuple[str, tuple[str, str, str] | None], ...]


@dataclass(frozen=True)
class MatchChanges:
    """Counts cover all paired cases. IDs are bounded examples for local review."""

    lost: int
    gained: int
    lost_ids: tuple[str, ...] = ()
    gained_ids: tuple[str, ...] = ()
    both_matched: int | None = None
    both_missed: int | None = None
    groups: tuple[AnswerGroup, ...] = ()


@dataclass(frozen=True)
class MetricView:
    name: str
    scope: str
    decision: str
    baseline: str
    candidate: str
    change: str
    count: str
    explanation: str
    checks: tuple[CheckView, ...] = ()
    interval: IntervalView | None = None
    notes: tuple[str, ...] = ()
    baseline_detail: str = ""
    candidate_detail: str = ""
    count_detail: str = ""
    count_label: str = "Observed pairs"
    evidence_source: str = ""
    scores: ScoreView | None = None
    quality_floor: str = "unknown"
    required: bool = True
    match_changes: MatchChanges | None = None
    count_summary: str = ""
    measurement_key: str = ""
    scoring_key: tuple[str, str] | None = None
    cases: CaseReview | None = None
    guidance: tuple[str, ...] = ()
    terminal_notes: tuple[str, ...] = ()
    show_recorded_name: bool = False
    show_recorded_scope: bool = False

    @property
    def display_name(self) -> str:
        return self.name if self.show_recorded_name else display_label(self.name)

    @property
    def display_scope(self) -> str:
        return self.scope if self.show_recorded_scope else display_label(self.scope)

    @property
    def display_explanation(self) -> str:
        """Translate generated policy prose only. JUnit retains its original message."""
        return display_explanation(self.explanation)


def display_explanation(text: str) -> str:
    """Use the same side labels for generated findings and summary sentences."""
    return (
        text.replace("a baseline or subject result", "a baseline or candidate result")
        .replace("subject's observed score", "candidate's observed score")
        .replace("subject's score interval", "candidate's score interval")
    )


@dataclass(frozen=True)
class CaseComparison:
    kind: str
    title: str
    summary: str
    note: str
    record_count: int
    groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    metrics: tuple[str, ...] = ()
    excluded: int = 0
    previous_digest: str = ""

    def applies_to(self, metric: MetricView) -> bool:
        if self.kind == "metrics":
            return metric.name in self.metrics
        return metric.match_changes is not None


@dataclass(frozen=True)
class AuthoredReview:
    """Separately attributed commentary; never serialized into signed evidence."""

    label: str
    byline: str
    context: tuple[tuple[str, str], ...]
    recommendation: str
    decision: str
    basis: tuple[tuple[str, str], ...]
    next_action: str
    summary: tuple[tuple[str, str], ...] = ()
    decision_state: str = ""


@dataclass(frozen=True)
class ReportView:
    title: str
    family: str
    decision: str
    summary: str
    metrics: tuple[MetricView, ...]
    assurance: tuple[tuple[str, str], ...]
    identity: tuple[tuple[str, str], ...] = ()
    subjects: tuple[tuple[str, str], ...] = ()
    next_steps: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    details: tuple[tuple[str, Any], ...] = ()
    technical: dict[str, Any] = field(default_factory=dict)
    context: tuple[tuple[str, str], ...] = ()
    changes: tuple[str, ...] = ()
    review: AuthoredReview | None = None
    handoff_links: tuple[tuple[str, str], ...] = ()
    decision_scope: str = ""
    critical_facts: tuple[tuple[str, str], ...] = ()
    explanations: tuple[tuple[str, str], ...] = ()
    owner_facts: tuple[tuple[str, str], ...] = ()
    resources: tuple[Resource, ...] = ()
    captured_runs: tuple[str, str] | None = None
    unsigned: bool = False
    technical_note: str = ""
    evidence_digest: str = ""
    selected_ids: tuple[str, ...] = ()
    case_comparisons: tuple[CaseComparison, ...] = ()


def _handoff_links(
    view: ReportView,
    *,
    markdown: bool = False,
    omit: tuple[str, ...] = (),
    current: str = "",
) -> str:
    links = []
    for label, target in view.handoff_links:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", target):
            raise ValueError("handoff links must name local package files")
        if target in omit:
            continue
        active = ' aria-current="page"' if target == current else ""
        links.append(
            f"[{escape(label)}]({target})"
            if markdown
            else f'<a href="{target}"{active}>{escape(label)}</a>'
        )
    return (" · " if markdown else "").join(links)


def _review_navigation(view: ReportView, current: str) -> str:
    links = _handoff_links(view, omit=("verification.receipt.json",), current=current)
    return (
        f'<nav class="views" aria-label="Review views">{links}</nav>' if links else ""
    )


def _handoff_footer(view: ReportView) -> str:
    if not view.handoff_links:
        return ""
    return (
        '<nav class="review-footer" aria-label="Review shortcuts">'
        '<a href="#top">Back to top</a>'
        '<a href="brief.html">Decision brief</a>'
        '<a href="technical-report.html">Technical appendix</a>'
        '<a href="verification.html">Recipient guide</a></nav>'
    )


def _record_link(source: str) -> str:
    """Only renderer-owned relative record paths become navigation."""
    from pathlib import PurePosixPath

    file = source.split("#", 1)[0]
    if (
        not file.startswith("evidence/")
        or not file
        or ":" in file
        or "\\" in file
        or file.startswith("/")
        or ".." in PurePosixPath(file).parts
    ):
        return escape(source or "Not supplied with this view")
    return f'<a href="{escape(file)}">{escape(source)}</a>'


def _metric_identifier_details(view: ReportView) -> tuple[tuple[str, Any], ...]:
    identifiers = [
        {
            "result": index,
            "metric": metric.name,
            "scope": metric.scope,
            "display_metric": metric.display_name,
            "display_scope": metric.display_scope,
        }
        for index, metric in enumerate(view.metrics, 1)
        if metric.display_name != metric.name or metric.display_scope != metric.scope
    ]
    return (
        (("Recorded metric and scope identifiers", identifiers),) if identifiers else ()
    )


@dataclass(frozen=True)
class _PolicyOutcome:
    """Keep the visible label, explanation and visual cue in agreement."""

    label: str
    reading: str
    tone: str


_UNAVAILABLE = _PolicyOutcome(
    "Decision unavailable",
    "The recorded outcome is unavailable. Establish it before drawing a conclusion.",
    "unavailable",
)
_UNMET = _PolicyOutcome(
    "Policy not met",
    "Inspect the unmet checks before considering release.",
    "fail",
)
_POLICY_OUTCOMES = {
    "pass": _PolicyOutcome(
        "Policy satisfied",
        "The recorded checks passed. Release approval is separate.",
        "pass",
    ),
    "fail": _UNMET,
    "regression": _UNMET,
    "insufficient_evidence": _PolicyOutcome(
        "More evidence needed",
        "The recorded evidence cannot support a conclusion yet.",
        "insufficient",
    ),
}


def decision_label(value: str) -> str:
    return _POLICY_OUTCOMES.get(value, _UNAVAILABLE).label


def decision_reading(value: str) -> str:
    return _POLICY_OUTCOMES.get(value, _UNAVAILABLE).reading


def _tone(value: str) -> str:
    return _POLICY_OUTCOMES.get(value, _UNAVAILABLE).tone


def number(
    value: float,
    *,
    signed: bool = False,
    distinct_from: float | None = None,
    digits: int = 4,
) -> str:
    """Use more digits when rounding would make distinct values look equal."""
    spec = f"+.{digits}g" if signed and value != 0 else f".{digits}g"
    text = format(value, spec)
    if (
        distinct_from is not None
        and value != distinct_from
        and text == format(distinct_from, spec)
    ):
        from invarlock.report_reading import exact_number

        return ("+" if signed and value > 0 else "") + exact_number(value)
    return text


def _status(check: CheckView) -> str:
    return (
        "Passed"
        if check.passed is True
        else "Not met"
        if check.passed is False
        else "Unavailable"
    )


def _interval_label(view: IntervalView, *, compact: bool = False) -> str:
    """Name the interval without repeating its measured bounds."""
    label = view.label
    if compact:
        label = label.replace("confidence interval", "CI")
    elif view.method:
        label += f" ({view.method})"
    return label


def _interval_summary(view: IntervalView, *, compact: bool = False) -> str:
    """Format interval values for the change tile and accessible description."""
    label = _interval_label(view, compact=compact)
    lower = view.display(view.lower, signed=view.neutral == 0)
    upper = view.display(view.upper, signed=view.neutral == 0)
    return f"{label}: {lower} to {upper} {view.unit}".strip()


def _interval_reading(view: IntervalView) -> tuple[tuple[str, str], ...]:
    """Explain geometry and endpoint rules without recalculating a verdict."""
    change = "The marker shows the observed change between candidate and baseline."
    if view.unit == "pp":
        change += " A change in percentage points (pp) is the candidate percentage minus the baseline percentage."
    elif view.unit == "ratio":
        change += " A ratio divides the candidate value by the baseline value; 1 means no change."
    reading = [
        ("Change", change),
        (
            "Interval",
            "The bar shows uncertainty around that change. Its left endpoint is the lower bound; its right endpoint is the upper bound. The interval level does not tell you how often model runs would pass or fail the policy.",
        ),
    ]
    if view.threshold is not None and view.threshold_direction in {
        "minimum",
        "maximum",
    }:
        reading.append(
            (
                "Policy rule",
                "The paired lower bound (left endpoint) must be at least the policy minimum. The whole interval must lie on the allowed side of the threshold for this bound check to pass."
                if view.threshold_direction == "minimum"
                else "The upper bound (right endpoint) must be at most the policy maximum. The whole interval must lie on the allowed side of the threshold for this bound check to pass.",
            )
        )
    if view.neutral is not None:
        reading.append(
            (
                "No change",
                "The dashed line marks no change. An interval crossing it includes changes in either direction. A worse observed score describes this run; policy rejection alone does not prove worse performance beyond these cases.",
            )
        )
    return tuple(reading)


def _interval_reading_html(view: IntervalView) -> str:
    result = '<details><summary>How to read this comparison</summary><div class="detail-content interval-reading"><dl>'
    result += "".join(
        f"<dt>{escape(label)}</dt><dd>{escape(text)}</dd>"
        for label, text in _interval_reading(view)
    )
    result += "</dl></div></details>"
    if view.basis:
        result += (
            '<details class="interval-basis"><summary>How this interval was calculated</summary><div class="detail-content">'
            + "".join(f"<p>{escape(text)}</p>" for text in view.basis)
            + "</div></details>"
        )
    return result


def _interval(view: IntervalView) -> str:
    values = [view.lower, view.upper, view.estimate]
    if view.threshold is not None:
        values.append(view.threshold)
    if view.neutral is not None:
        values.append(view.neutral)
    # Normalize before subtraction so extreme finite bounds remain drawable.
    scale = max(1.0, *(abs(value) for value in values))
    first, last = min(values) / scale, max(values) / scale
    padding = (last - first) * 0.12 or max(abs(first) * 0.1, 0.01)
    low, high = first - padding, last + padding

    def project(normalized: float) -> float:
        return 30 + (normalized - low) / (high - low) * 580

    def x(value: float) -> float:
        return project(value / scale)

    ticks = [first] if first == last else [first, first / 2 + last / 2, last]
    desired_step = (last - first) * (scale / 4)
    if desired_step > 0:
        magnitude = 10.0 ** math.floor(math.log10(desired_step))
        if magnitude > 0:
            # A subnormal power of ten may round down enough to put
            # the factor slightly above ten. Keep the largest tick size.
            factor = desired_step / magnitude
            step = (
                next((value for value in (1, 2, 5) if value >= factor), 10)
                * magnitude
                / scale
            )
            first_tick, last_tick = math.floor(low / step), math.ceil(high / step)
            axis_low, axis_high = first_tick * step, last_tick * step
            if (
                math.isfinite(axis_low * scale)
                and math.isfinite(axis_high * scale)
                and axis_low < axis_high
                and axis_low <= first <= last <= axis_high
            ):
                low, high = axis_low, axis_high
                ticks = [index * step for index in range(first_tick, last_tick + 1)]
    description = f"{_interval_summary(view)}. Estimate {view.display(view.estimate, signed=view.neutral == 0)} {view.unit}."
    graphics = []
    legend = ""
    allowed_legend = ""
    neutral_legend = ""
    if view.threshold is not None:
        description += f" Policy threshold {view.display(view.threshold)} {view.unit}."
        position = x(view.threshold)
        direction = view.threshold_direction
        if direction in {"minimum", "maximum"}:
            left, right = (
                (position, 610.0) if direction == "minimum" else (30.0, position)
            )
            graphics.append(
                f'<rect class="allowed" x="{left:.2f}" y="18" width="{right - left:.2f}" height="42"/>'
            )
            allowed_legend = '<span class="chart-key"><i class="allowed-key" aria-hidden="true"></i>Allowed change region</span>'
            description += f" Shading marks values at or {'above' if direction == 'minimum' else 'below'} the threshold."
        legend = "Policy threshold"
        graphics.append(
            f'<line class="threshold" x1="{position:.2f}" x2="{position:.2f}" y1="10" y2="66"/>'
        )
    if view.neutral is not None:
        position = x(view.neutral)
        graphics.append(
            f'<line class="neutral" x1="{position:.2f}" x2="{position:.2f}" y1="18" y2="60"/>'
        )
        neutral_legend = "No change"
        description += f" No change: {number(view.neutral)} {view.unit}."
    # Keep the neutral tick when full labels would overlap or put "1"
    # at a different position from the no-change marker.
    if view.neutral is not None and any(
        len(number(t * scale)) > 7 or view.display(t * scale) != number(t * scale)
        for t in ticks
    ):
        ticks = [view.neutral / scale]
    labels = []
    for tick in ticks:
        value = tick * scale
        position = project(tick)
        graphics.append(
            f'<line class="tick" x1="{position:.2f}" x2="{position:.2f}" y1="60" y2="67"/>'
        )
        labels.append(
            f'<span style="left:{position / 640 * 100:.2f}%">{escape(number(value))}</span>'
        )

    def annotation(value: float, text: str, kind: str) -> str:
        percent = x(value) / 640 * 100
        anchor = "start" if percent < 22 else "end" if percent > 78 else "middle"
        return (
            f'<span class="chart-label {kind} {anchor}" style="left:{percent:.2f}%">'
            + escape(text)
            + "</span>"
        )

    # Stack the labels when the bounds need to share a label or require
    # extra digits. A single centered label can cover the limit or estimate.
    stack_labels = x(view.upper) - x(view.lower) < 180 or any(
        view.display(v) != number(v) for v in values
    )
    annotations = []
    if view.threshold is not None:
        operator = {"minimum": "≥ ", "maximum": "≤ "}.get(
            view.threshold_direction or "", ""
        )
        limit = f"Limit {operator}{view.display(view.threshold)} {view.unit}".strip()
        annotations.append(
            f'<div class="limit-label">{escape(limit)}</div>'
            if stack_labels
            else annotation(view.threshold, limit, "limit-label")
        )
    if stack_labels:
        endpoints = f"{view.display(view.lower)} to {view.display(view.upper)}"
        annotations.append(
            f'<div class="bound-label">Interval {escape(endpoints)}</div>'
        )
        bounds = ""
    else:
        bounds = annotation(
            view.lower, view.display(view.lower), "bound-label"
        ) + annotation(view.upper, view.display(view.upper), "bound-label")
    return (
        '<figure class="interval"><div class="chart-annotations" aria-hidden="true">'
        + "".join(annotations)
        + '</div><div class="interval-plot"><svg viewBox="0 0 640 72" role="img" aria-label="'
        + escape(description, quote=True)
        + '">'
        + "".join(graphics)
        + '<line class="axis" x1="30" x2="610" y1="60" y2="60"/>'
        + f'<line class="range" x1="{x(view.lower):.2f}" x2="{x(view.upper):.2f}" y1="38" y2="38"/>'
        + f'<circle class="estimate" cx="{x(view.estimate):.2f}" cy="38" r="6"/>'
        + '</svg><div class="interval-bounds" aria-hidden="true">'
        + bounds
        + '</div></div><div class="axis-labels" aria-hidden="true">'
        + "".join(labels)
        + "</div>"
        + '<figcaption><span class="chart-key"><i class="estimate-key" aria-hidden="true"></i>Estimate'
        + '</span><span class="chart-key"><i class="interval-key" aria-hidden="true"></i>'
        + escape(_interval_label(view))
        + "</span>"
        + (
            ' <span class="chart-key"><i class="threshold-key" aria-hidden="true"></i>'
            + escape(legend.strip())
            + "</span>"
            if legend
            else ""
        )
        + (
            '<span class="chart-key"><i class="neutral-key" aria-hidden="true"></i>'
            + escape(neutral_legend)
            + "</span>"
            if neutral_legend
            else ""
        )
        + allowed_legend
        + "</figcaption></figure>"
    )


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


def _boundary_html(
    metric: MetricView, *, mode: Literal["plot", "summary", "values"] = "plot"
) -> str:
    from invarlock.report_reading import boundary_reading, change_boundary

    rows = change_boundary(metric)
    interval = metric.interval
    if not rows or not interval or interval.threshold is None:
        return ""
    tone = (
        "outside"
        if any(c.reason_id == "change" and c.passed is False for c in metric.checks)
        else "inside"
    )
    values = (
        '<dl class="change-boundary">'
        + "".join(
            f"<div><dt>{escape(k)}</dt><dd>{escape(v)}</dd></div>" for k, v in rows
        )
        + "</dl></figure>"
    )
    figure = f'<figure class="boundary {tone}">'
    if mode == "values":
        return figure + values
    caption = _interval_summary(interval, compact=True)
    if (
        metric.scores
        and metric.scores.kind == "loss"
        and interval.unit == "ratio"
        and interval.neutral == 1
    ):
        label = interval.label.replace(
            "paired-schedule ratio resampling interval", "paired resampling interval"
        )
        lower, upper = (interval.lower - 1) * 100, (interval.upper - 1) * 100
        digits = display_precision(lower, upper, digits=4)
        caption = (
            f"{label} for loss change · {lower:+.{digits}g}% to {upper:+.{digits}g}%"
        )
    opening = (
        f"{figure}<figcaption><strong>{boundary_reading(metric)}</strong>"
        f"<span>{escape(caption)}</span></figcaption>"
    )
    # A linear, per-result scale. The text remains authoritative at subpixel gaps.
    points = [interval.lower, interval.upper, interval.estimate, interval.threshold]
    if interval.neutral is not None:
        points.append(interval.neutral)
    start = min(points)
    span = max(points) - start
    if mode == "summary" or not all(map(math.isfinite, [*points, span])) or span == 0:
        return opening + values

    def position(value: float) -> float:
        return 5 + 90 * ((value - start) / span)

    lo, hi = position(interval.lower), position(interval.upper)
    zero = (
        f'<i class="zero" style="left:{position(interval.neutral):.4f}%"></i>'
        if interval.neutral is not None and interval.neutral != interval.threshold
        else ""
    )
    return (
        opening + f'<div class="boundary-track" aria-hidden="true">{zero}'
        f'<i class="cut" style="left:{position(interval.threshold):.4f}%"></i>'
        f'<i class="band" style="left:{lo:.4f}%;width:{hi - lo:.4f}%"></i>'
        f'<i class="point" style="left:{position(interval.estimate):.4f}%"></i></div>'
        '<div class="boundary-key" aria-hidden="true"><span class="point">Estimate</span>'
        '<span class="band">Interval</span><span class="cut">Policy limit</span>'
        + (
            '<span class="zero">No change</span>'
            if zero
            else "<span>Limit equals no change</span>"
            if interval.neutral == interval.threshold
            else ""
        )
        + "</div>"
        + values
    )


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


def _results_overview(metrics: tuple[MetricView, ...]) -> str:
    parts = [
        '<section class="results-overview" aria-labelledby="results-overview-heading"><div class="section-heading"><h2 id="results-overview-heading" tabindex="-1">All results at a glance</h2><p>Each row is one metric and scope; overlapping scopes are not additional independent cases.</p></div>',
        '<div class="scroll overview-scroll" tabindex="0" role="region" aria-label="All metric and scope results"><table class="overview-table"><caption>Recorded results and checks needing attention</caption><thead><tr>',
        '<th scope="col">Metric / scope</th><th scope="col">Decision</th><th scope="col">Baseline</th><th scope="col">Candidate</th><th scope="col">Change</th><th scope="col">Evidence count</th><th scope="col">Checks needing attention</th></tr></thead><tbody>',
    ]
    for index, metric in enumerate(metrics, 1):
        attention = "".join(
            f'<li class="check-{"fail" if check.passed is False else "unknown"}">{escape(check.display_name)}: {_status(check)}</li>'
            for check in metric.checks
            if check.passed is not True
        )
        checks = (
            f'<ul class="overview-checks">{attention}</ul>'
            if attention
            else "No failed or unavailable checks"
            if metric.checks
            else "Check details unavailable"
        )
        parts.append(
            f'<tr><th scope="row"><a href="#metric-result-{index}">{escape(metric.display_name)}<span class="scope">{escape(metric.display_scope)}</span></a></th>'
            + f'<td><span class="badge {_tone(metric.decision)}">{escape(decision_label(metric.decision))}</span></td>'
            + "".join(
                f'<td data-label="{label}">{escape(value)}</td>'
                for label, value in (
                    ("Baseline", metric.baseline),
                    ("Candidate", metric.candidate),
                    ("Change", metric.change),
                    ("Evidence", f"{metric.count} · {metric.count_label}"),
                )
            )
            + f"<td>{checks}</td></tr>"
        )
    parts.append("</tbody></table></div></section>")
    return "".join(parts)


@dataclass(frozen=True)
class _ComparisonContext:
    rows: tuple[tuple[str, str, str, bool], ...]
    matching: tuple[tuple[str, str], ...]
    additional: tuple[tuple[str, str], ...]


def _comparison_view(view: ReportView) -> _ComparisonContext:
    """Align unambiguous sides and compare displayed text, not hidden full values."""
    side_names = {"Baseline": "Baseline", "Subject": "Subject", "Candidate": "Subject"}
    grouped: dict[str, list[tuple[str, str, str]]] = {}
    shared = []
    matching = []
    for label, value in view.context:
        side, separator, name = label.partition(" ")
        if separator and name and side in side_names:
            grouped.setdefault(name, []).append((label, side_names[side], value))
        else:
            shared.append((label, value))
    paired = {}
    for name, entries in grouped.items():
        if len(entries) == 2 and {side for _, side, _ in entries} == {
            "Baseline",
            "Subject",
        }:
            paired[name] = {side: value for _, side, value in entries}
        else:
            # Repeated fields and competing Subject/Candidate labels cannot be
            # resolved by choosing whichever appeared first or last.
            shared.extend((label, value) for label, _, value in entries)
    rows = []
    subject_entries = []
    for label, value in view.subjects:
        side, _, name = label.partition(" ")
        subject_entries.append((side_names.get(side, side), name, value))
    unambiguous_subjects = (
        len(subject_entries) == 2
        and {side for side, _, _ in subject_entries} == {"Baseline", "Subject"}
        and len({name for _, name, _ in subject_entries}) == 1
    )
    subjects = (
        {side: value for side, _, value in subject_entries}
        if unambiguous_subjects
        else {}
    )
    subject_field = subject_entries[0][1] if unambiguous_subjects else ""
    if unambiguous_subjects and not subject_field:
        for field_name in ("Recorded model ID", "Recorded model key", "Recorded run"):
            prefix = field_name + ": "
            if all(
                value.startswith(prefix) and value[len(prefix) :]
                for value in subjects.values()
            ):
                subject_field = field_name
                subjects = {
                    side: value[len(prefix) :] for side, value in subjects.items()
                }
                break
    observed = paired.get("observed model", {})
    deployment = paired.get("deployment", {})
    represented = (
        unambiguous_subjects
        and not subject_field
        and all(
            side in observed
            and side in deployment
            and subjects.get(side)
            == f"Observed model: {observed[side]} · Deployment: {deployment[side]}"
            for side in ("Baseline", "Subject")
        )
    )
    if represented:
        # The complete displayed subject labels are already represented by rows.
        paired = {"observed model": paired["observed model"], **paired}
    elif unambiguous_subjects:
        rows.append(
            (
                subject_field[:1].upper() + subject_field[1:]
                if subject_field
                else "Subject identity",
                subjects["Baseline"],
                subjects["Subject"],
                subjects["Baseline"] != subjects["Subject"],
            )
        )
    else:
        shared.extend(view.subjects)
    for name, sides in paired.items():
        if sides["Baseline"] == sides["Subject"]:
            matching.append((name[:1].upper() + name[1:], sides["Baseline"]))
        else:
            rows.append(
                (name[:1].upper() + name[1:], sides["Baseline"], sides["Subject"], True)
            )
    return _ComparisonContext(tuple(rows), tuple(matching), tuple(shared))


_MATCHING_CONTEXT_NOTE = (
    "Matching previews do not establish equality of the complete retained fields."
)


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
        for label, entries in (
            ("Matching displayed fields", context.matching),
            ("Additional fields", context.additional),
        ):
            if not entries:
                continue
            parts.append(f'<h3 class="context-heading">{label}</h3>')
            if label == "Matching displayed fields":
                parts.append('<p class="scope">' + _MATCHING_CONTEXT_NOTE + "</p>")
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


def _detail_content(data: Any) -> str:
    # Preview text is intentionally not necessarily JSON: bounded walkers may
    # insert elision markers. Escape it directly rather than parsing it.
    if (
        isinstance(data, dict)
        and data.get("preview_only") is True
        and isinstance(data.get("text"), str)
    ):
        note = str(
            data.get("note", "Bounded preview; full values remain in the evidence.")
        )
        limits = data.get("limits", {})
        return (
            "<p>"
            + escape(note)
            + "</p><pre>"
            + escape(data["text"])
            + '</pre><p class="scope">Preview limits: '
            + escape(
                json.dumps(limits, ensure_ascii=False, sort_keys=True, allow_nan=False)
            )
            + "</p>"
        )
    return (
        "<pre>"
        + escape(
            json.dumps(
                data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
            )
        )
        + "</pre>"
    )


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


_INTERPRETATION_NOTE = (
    "Generated interpretation of recorded evidence. Use the signed evidence for "
    "verification and the owner's decision record for approval."
)
_DECISION_CONTEXT = (
    "Intended use and business context: Not supplied",
    "Decision owner and recommendation: Not supplied",
    "Organizational approval: Not recorded by this report",
)
_UNSIGNED_DECISION = (
    "Review the recorded limits and compare the tested cases with the intended use. "
    "Keep the original evidence unchanged. Recipient verification requires a new signed package."
)
UNSIGNED_ACTION = (
    "For recipient verification, ask the evaluator to use the original inputs and "
    "--signing-key to create new signed evidence in a fresh directory. Keep this copy unchanged."
)
_NEXT_DECISION = (
    "Compare the tested cases and requirements with the intended workload. "
    "Resolve required findings and verify the evidence with independently approved inputs. "
    "Record who accepts the remaining risks and which uses are excluded. "
    "Before rollout, name the monitoring owner, the trigger for restoring the baseline "
    "and the changes that require another review."
)
_MISSING_LIMITATIONS = (
    "Limitations were not supplied with this view. Their absence does not establish "
    "that the evaluated scope covers the intended use."
)
_MISSING_ASSURANCE = "Reporting checks were not supplied with this view."
_MISSING_CHECKS = (
    "Decision check details were not supplied with this view. Consult the original "
    "evidence before interpreting the recorded result."
)


def _interpretation_note(view: ReportView) -> str:
    if view.review:
        return (
            "Decision context, recommendation and review rationale are separately "
            "authored commentary. Technical results come from the retained evidence."
        )
    if view.unsigned:
        return "Generated interpretation · Recipient verification requires signed evidence."
    return _INTERPRETATION_NOTE


def _review_action(view: ReportView) -> str:
    from invarlock.report_explorer import first_check

    if action := first_check(view):
        return action
    if view.decision == "pass":
        return (
            "Confirm the intended use and inspect the retained results locally."
            if view.unsigned
            else "Confirm the intended use. Verify independently if you have not already."
        )
    if view.decision in {"fail", "regression"}:
        return "Review the unmet requirements before considering release."
    if view.decision == "insufficient_evidence":
        return "Resolve the missing or insufficient evidence before drawing a release conclusion."
    return "Establish the recorded outcome and evidence coverage before drawing a release conclusion."


def _result_counts(view: ReportView) -> str:
    counts = dict.fromkeys(("pass", "fail", "insufficient", "unavailable"), 0)
    for metric in view.metrics:
        counts[_tone(metric.decision)] += 1
    return " · ".join(
        f"{counts[tone]} {label}"
        for tone, label in (
            ("pass", "satisfied"),
            ("fail", "not met"),
            (
                "insufficient",
                "needs more evidence"
                if counts["insufficient"] == 1
                else "need more evidence",
            ),
            ("unavailable", "unavailable"),
        )
        if counts[tone]
    )


def _change_summary(view: ReportView) -> str:
    if not view.changes:
        return "No change description was supplied with this view."
    extra = len(view.changes) - 1
    return view.changes[0] + (
        f" {extra} additional comparison note{'s' if extra != 1 else ''} under What was compared."
        if extra
        else ""
    )


def _findings(view: ReportView) -> tuple[list[tuple[int, MetricView]], str]:
    from invarlock.report_reading import needs_review

    findings = [(i, m) for i, m in enumerate(view.metrics, 1) if needs_review(m)]
    findings.sort(key=lambda pair: not pair[1].required)
    if findings:
        note = (
            "One result needs review."
            if len(view.metrics) == 1
            else f"{len(findings)} of {len(view.metrics)} metric / scope results {'needs' if len(findings) == 1 else 'need'} review."
        )
    elif view.metrics:
        note = "No failed or unresolved metric results are recorded."
    else:
        note = "Metric results are unavailable in this view."
    return findings, note


def _review_sections(view: ReportView) -> list[tuple[str, tuple[tuple[str, str], ...]]]:
    """Keep authored restrictions out of generated facts, even in the appendix."""
    # The opening covers the comparison and assurance, and the limits have
    # their own section. Never deduplicate free-form author rows by label.
    repeated = {
        "Comparison",
        "Recorded policy result",
        "Evidence authentication",
        "Evidence limit",
    }
    facts = tuple(
        (k, v)
        for k, v in view.critical_facts
        if k not in repeated
        and (k, v) not in view.assurance
        and (view.review or (k, v) not in view.subjects)
    )
    owner = view.owner_facts
    sections = []
    if facts:
        sections.append(("Generated facts", facts))
    if view.review:
        owner = (
            tuple(
                row
                for row in owner
                if row[0]
                not in {
                    "Review attribution",
                    "Authored review date",
                    "Owner next action",
                }
            )
            + view.review.context
        )
    if owner:
        sections.append(("Owner scope and conditions", owner))
    if view.review and view.review.summary:
        sections.append(("Decision rationale", view.review.summary))
    return sections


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


def _score_parts(value: str, detail: str) -> tuple[str, str]:
    if value.endswith(" nats / byte") and not detail:
        return value.removesuffix(" nats / byte"), "nats / byte"
    return value, detail


def _metric_values(metric: MetricView, *, compact: bool) -> str:
    e = escape
    parts = []
    if compact:
        parts.append(
            '<details><summary>Score details</summary><div class="detail-content">'
        )
    parts.append(
        f'<p class="metric-explanation">{e(metric.display_explanation)}</p><dl class="values">'
    )
    change_detail = (
        _interval_summary(metric.interval, compact=True) if metric.interval else ""
    )
    for name, value, detail in [
        ("Baseline", metric.baseline, metric.baseline_detail),
        ("Candidate", metric.candidate, metric.candidate_detail),
        ("Change", metric.change, change_detail),
        (metric.count_label, metric.count, metric.count_detail),
    ]:
        value, detail = _score_parts(value, detail)
        sublabel = f"<small>{e(detail)}</small>" if detail else ""
        parts.append(
            f'<div class="value"><dt>{e(name)}</dt><dd>{e(value)}{sublabel}</dd></div>'
        )
    parts.append("</dl>")

    if compact:
        parts.append("</div></details>")
    return "".join(parts)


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


def comparison_label(view: ReportView) -> str:
    """Only promote already displayed, unambiguous identity and configuration fields."""
    context = _comparison_view(view)

    def short(value: str) -> str:
        value = " ".join(value.split())
        return value if len(value) <= 58 else value[:24] + "…" + value[-28:]

    parts = []
    rows = {name: (a, b, diff) for name, a, b, diff in context.rows}
    for label in (
        "Observed model",
        "Recorded model ID",
        "Recorded model key",
        "Model ID",
        "Recorded run",
        "Artifact",
        "Subject identity",
    ):
        if label in rows:
            a, b, different = rows[label]
            parts.append(
                f"{short(a)} → {short(b)}" if different else f"{short(a)} · both sides"
            )
            break
    for name in ("Workflow", "Task", "Dataset"):
        parts.extend(
            short(v)
            for k, v in (*context.matching, *context.additional)
            if k == name and not v.startswith(("Unavailable", "schedule/"))
        )
    # Prefer the settings that define what ran. Only use already-displayed
    # pairs, and never make a comparison between ambiguous or hidden values.
    skip = {
        "Observation window",
        "Recorded run",
        "Model ID",
        "Recorded model key",
        "Subject identity",
        "Recorded model ID",
        "Artifact",
        "Observed model",
    }
    priority = (
        "configuration",
        "quantization",
        "precision",
        "prompt",
        "role",
        "runtime",
        "deployment",
    )
    changes = [(k, a, b) for k, a, b, diff in context.rows if diff and k not in skip]

    def rank(item: tuple[str, str, str]) -> int:
        return next(
            (i for i, term in enumerate(priority) if term in item[0].lower()),
            len(priority),
        )

    for name, before, after in sorted(changes, key=rank)[:2]:
        a, b = short(before), short(after)
        if a == b:
            parts.append(f"Changed {short(name).lower()} (see recorded context)")
        else:
            if "→" in a or "→" in b:
                a, b = f"“{a}”", f"“{b}”"
            parts.append(f"{short(name)} {a} → {b}")
    if len(changes) > 2:
        parts.append(f"+{len(changes) - 2} more in recorded context")
    return " · ".join(parts)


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


def _standalone_intro(view: ReportView, *, compact: bool) -> str:
    from invarlock import report_explorer
    from invarlock.report_links import MISSED, action_link, filters, jump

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
    if view.review:
        recommendation = e(view.review.recommendation)
    else:
        step = _review_action(view)
        link = action_link(view, step)
        recommendation = e(step) + ("" if link in finding else link)
    action = f'<p class="review-action"><strong>{"Owner recommendation" if view.review else "Review action"}</strong> {recommendation}</p>'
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
            if (
                metric.quality_floor == "absent"
                and metric.scores
                and metric.scores.kind == "accuracy"
            ):
                pairs = metric.match_changes
                missed = (
                    pairs.lost + pairs.both_missed
                    if pairs and pairs.both_missed is not None
                    else 0
                )
                caveat = (
                    f"<strong>Candidate missed {missed:,} of {e(metric.count)}.</strong> "
                    if missed
                    else ""
                )
                missed_link = (
                    jump(1, filters(metric.cases, view), MISSED, "Inspect misses")
                    if missed and metric.cases
                    else ""
                )
                parts.append(
                    f'<p class="scope">{caveat}No minimum accuracy required.{missed_link}</p>'
                )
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
    parts.append('</div><aside class="assurance" aria-labelledby="assurance-heading">')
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
        parts.extend(f"<div><dt>{e(k)}</dt><dd>{e(v)}</dd></div>" for k, v in rows)
        parts.append("</dl>")
    if not view.assurance:
        parts.append(f"<p>{_MISSING_ASSURANCE}</p>")
    parts.append("</aside></section>")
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


def _check_groups(
    checks: tuple[CheckView, ...],
) -> Iterator[tuple[str, tuple[CheckView, ...]]]:
    """Keep failed and unknown checks in view. Only passes get a disclosure."""
    unresolved = tuple(check for check in checks if check.passed is not True)
    passed = tuple(check for check in checks if check.passed is True)
    if unresolved:
        yield "", unresolved
    if passed:
        yield f"Passed checks ({len(passed)})", passed


def _decision_checks(metric: MetricView, *, linked: bool) -> str:
    if not metric.checks:
        return f'<p class="missing-checks">{_MISSING_CHECKS}</p>'
    target = ' id="decision-checks"' if linked else ""
    parts = []
    for label, checks in _check_groups(metric.checks):
        if label:
            parts.append(
                f'<details class="passed-checks"><summary>{label}</summary><div class="detail-content">'
            )
        parts.append(
            f'<div{target} class="scroll" tabindex="0" role="region" aria-label="Decision checks"><table class="checks-table"><caption>Decision checks</caption><thead><tr><th scope="col">Check</th><th scope="col">Observed</th><th scope="col">Required</th><th scope="col">Result</th></tr></thead><tbody>'
        )
        target = ""
        parts.extend(_check_row(check) for check in checks)
        parts.append("</tbody></table></div>")
        if label:
            parts.append("</div></details>")
    return "".join(parts)


def _check_row(check: CheckView) -> str:
    e = escape
    tone = (
        "pass"
        if check.passed is True
        else "fail"
        if check.passed is False
        else "unknown"
    )
    detail = (
        f'<span class="check-detail">{e(check.explanation)}</span>'
        if check.explanation
        else ""
    )
    return f'<tr><th scope="row">{e(check.display_name)}{detail}</th><td data-label="Observed"><span class="check-label" aria-hidden="true">Observed</span>{e(check.observed)}</td><td data-label="Required"><span class="check-label" aria-hidden="true">Required</span>{e(check.required)}</td><td data-label="Result" class="check-{tone}"><span class="check-label" aria-hidden="true">Result</span>{_status(check)}</td></tr>'


def _interval_details(interval: IntervalView, *, compact: bool) -> str:
    detail = _interval(interval) + _interval_reading_html(interval)
    if not compact:
        return detail
    return (
        '<details><summary>Interval plot and method</summary><div class="detail-content">'
        + detail
        + "</div></details>"
    )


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


def render_html(view: ReportView) -> str:
    """Render escaped fields with optional offline navigation and case filters."""
    from invarlock import report_explorer
    from invarlock.report_reading import (
        can_summarize_change,
        needs_review,
        suggested_action,
    )

    e = escape
    multiple_results = len(view.metrics) > 1
    groups: dict[str, list[tuple[int, MetricView]]] = {}
    labels = {metric.name: metric.display_name for metric in view.metrics}
    for result_index, metric in enumerate(view.metrics, 1):
        groups.setdefault(metric.name, []).append((result_index, metric))
    appendix = bool(view.handoff_links and not view.review)
    style = _CSS + (_APPENDIX_STYLE if appendix else _STANDALONE_STYLE)
    if view.handoff_links:
        style += _REVIEW_NAV_STYLE
    if multiple_results:
        style += _MULTI_RESULT_STYLE
    explorer = any(report_explorer.interactive(view, m) for m in view.metrics)
    style += ".comparison-id{margin:3px 0;font-size:14px;font-weight:600;overflow-wrap:anywhere}"
    style += report_explorer.STYLE if explorer else ""
    style = "".join(line.strip() for line in style.splitlines()).replace(";}", "}")
    script, script_policy = _report_script(enabled=len(groups) > 1 or explorer)
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none';{script_policy}\">",
        f'<title>{e(decision_label(view.decision))} · {e(view.title)}</title><style>{style}</style></head><body><main id="top">',
        f'<header class="masthead">{_BRAND_MARK} InvarLock<span class="family">{e(view.family)}</span></header>',
        _review_navigation(
            view, "technical-report.html" if appendix else "review.html"
        ),
    ]
    compact = not appendix and can_summarize_change(view)
    if appendix:
        parts.append(_appendix_header(view))
    else:
        parts.append(_standalone_intro(view, compact=compact))
    if multiple_results or not appendix:
        parts.append(
            '<div class="section-heading"><h2 id="results-and-requirements">Results and requirements</h2></div>'
        )
    if multiple_results:
        parts.append(
            '<details id="all-results" class="overview-disclosure"'
            + (
                " open"
                if any(metric.decision != "pass" for metric in view.metrics)
                else ""
            )
            + '><summary>Compare all metric and scope results</summary><div class="detail-content">'
            + _results_overview(view.metrics)
            + "</div></details>"
        )
        if len(groups) > 1:
            parts.append(
                '<div class="metric-controls"><nav class="metric-navigation" aria-label="Metric results">'
                + "".join(
                    f'<a href="#metric-group-{index}">{e(labels[name])} <span>{len(group)} scope result{"s" if len(group) != 1 else ""}</span></a>'
                    for index, (name, group) in enumerate(groups.items(), 1)
                )
                + '</nav><button class="metric-display-toggle" type="button" hidden>Show all metrics</button></div>'
            )
    for group_index, (metric_name, group) in enumerate(groups.items(), 1):
        if multiple_results:
            parts.append(
                f'<section id="metric-panel-{group_index}" class="metric-group" aria-labelledby="metric-group-{group_index}"><div class="section-heading"><h3 id="metric-group-{group_index}" tabindex="-1">{e(labels[metric_name])}</h3><a href="#results-overview-heading">Back to overview</a></div>'
            )
        for result_index, metric in group:
            heading = (
                f"<h4>{e(metric.display_scope)}</h4>"
                if multiple_results
                else f"<h3>{e(metric.display_name)}</h3>"
            )
            context = (
                f"Metric: {e(metric.display_name)}"
                if multiple_results
                else f"Scope: {e(metric.display_scope)}"
            )
            badge = f'<span class="badge">{e(decision_label(metric.decision))}</span>'
            if (
                appendix
                and not multiple_results
                and metric.required
                and metric.decision == view.decision
            ):
                badge = ""
            parts.append(
                f'<section id="metric-result-{result_index}" tabindex="-1" class="metric {_tone(metric.decision)}"><div class="metric-lead"><div class="metric-heading"><div>{heading}<p class="scope">{context}</p></div>{badge}</div>'
            )
            parts.append(_metric_values(metric, compact=compact))
            if appendix:
                parts.append(_boundary_html(metric, mode="values"))
            parts.append("</div>")
            if not appendix:
                if multiple_results:
                    parts.append(_boundary_html(metric, mode="summary"))
                if metric.interval:
                    parts.append(_interval_details(metric.interval, compact=compact))
            parts.append(
                _decision_checks(metric, linked=appendix and not multiple_results)
            )
            parts.append(
                f'<p class="scope">Result {result_index} · Supporting record: {_record_link(metric.evidence_source)}</p>'
            )
            if appendix:
                if needs_review(metric):
                    parts.append(
                        f'<p class="follow-up"><strong>Suggested follow-up.</strong> {e(suggested_action(metric))}</p>'
                    )
                if metric.interval:
                    parts.append(_interval_details(metric.interval, compact=False))
            if metric.notes:
                parts.append(
                    '<details><summary>Measurement notes</summary><div class="detail-content"><ul class="notes">'
                    + "".join(f"<li>{e(n)}</li>" for n in metric.notes)
                    + "</ul></div></details>"
                )
            parts.append("</section>")
        if multiple_results:
            parts.append("</section>")
    if appendix:
        parts.append(report_explorer.html(view))
        parts.append(_appendix_support(view))
    parts.append(_evidence_details(view, labels))
    parts.append(
        _handoff_footer(view)
        + '<footer class="footer">InvarLock · Evidence report. The report may round numbers for display. The evidence bundle preserves the recorded values. This report is not an independent acceptance receipt.</footer></main></body></html>\n'
    )
    if script:
        parts[-1] = parts[-1].replace("</body>", f"<script>{script}</script></body>")
    return "".join(parts)


def _evidence_details(view: ReportView, labels: dict[str, str]) -> str:
    e = escape
    parts = [
        '<div class="section-heading"><h2>Evidence details</h2></div><p class="scope">The review, checks and methods print automatically. Open individual records below to print them too.</p>'
    ]
    if view.identity:
        parts.append(
            '<details><summary>Comparison and policy identities</summary><div class="detail-content"><dl class="identity-list">'
        )
        parts.extend(
            f"<div><dt>{e(k)}</dt><dd><code>{e(v)}</code></dd></div>"
            for k, v in view.identity
        )
        parts.append("</dl></div></details>")
    if view.technical_note:
        parts.append(f'<p class="scope">{e(view.technical_note)}</p>')
    for heading, data in (
        *_metric_identifier_details(view),
        *view.details,
        ("Exact comparison data", view.technical),
    ):
        parts.append(
            f'<details class="evidence-detail"><summary>{e(heading)}</summary><div class="detail-content">{_detail_content(data)}</div></details>'
        )
    for _, data in view.details:
        if not isinstance(data, dict) or not isinstance(data.get("metrics"), list):
            continue
        for item in data["metrics"]:
            if not isinstance(item, dict):
                continue
            preview = item.get("configuration")
            if (
                isinstance(preview, dict)
                and preview.get("preview_only") is True
                and isinstance(preview.get("text"), str)
            ):
                name = str(item.get("name", "Metric"))
                parts.append(
                    f'<details class="evidence-detail"><summary>{e(labels.get(name, display_label(name)))} configuration preview</summary><div class="detail-content">{_detail_content(preview)}</div></details>'
                )
    return "".join(parts)


def render_markdown(view: ReportView, *, include_details: bool = False) -> str:
    from invarlock import report_explorer
    from invarlock.report_reading import (
        can_summarize_change,
        change_boundary,
        observation,
        range_reading,
        suggested_action,
    )

    clean = markdown_text
    lead = observation(view.metrics[0]) if can_summarize_change(view) else ""
    lines = [
        f"# {clean(view.title)}",
        "",
        *([_handoff_links(view, markdown=True), ""] if view.handoff_links else []),
        *([clean(label), ""] if (label := comparison_label(view)) else []),
        _interpretation_note(view),
        "",
    ]
    decision_context = [
        "## Decision context",
        "",
        *(f"- **{clean(label)}:** {clean(value)}" for label, value in view.subjects),
        "",
        *(
            [
                f"**{clean(view.review.label)}**",
                "",
                f"**Owner decision:** {clean(view.review.decision)}",
                "",
                clean(view.review.byline),
                "",
            ]
            if view.review
            else [
                f"- {item}"
                for item in (() if view.critical_facts else _DECISION_CONTEXT)
            ]
        ),
        "",
        f"**Change context:** {clean(_change_summary(view))}",
        "",
    ]
    if view.review:
        lines += decision_context
    lines += [
        f"**Recorded policy result: {decision_label(view.decision)}**",
        *(
            [
                "",
                "**Unsigned local evidence** · Recipient verification requires signed evidence.",
            ]
            if view.unsigned
            else []
        ),
        "",
        *(
            [
                f"**{clean(lead)}**",
                "",
                clean(
                    range_reading(
                        view.metrics[0], concise=True, include_requirement=False
                    )
                ),
                "",
            ]
            if lead
            else [decision_reading(view.decision), "", clean(view.summary), ""]
        ),
        *(
            [
                f"- **{clean(k)}** {clean(v)}"
                for k, v in change_boundary(view.metrics[0])
            ]
            if len(view.metrics) == 1
            else []
        ),
        "",
        f"**{'Owner recommendation' if view.review else 'Review action'}:** {clean(view.review.recommendation) if view.review else clean(_review_action(view))}",
        "",
    ]

    lines += report_explorer.markdown(view)
    lines += ["## What was checked", ""]
    lines.extend(f"- **{clean(k)}:** {clean(v)}" for k, v in view.assurance)
    if not view.assurance:
        lines.append(_MISSING_ASSURANCE)
    lines.append("")
    if not view.review:
        lines += decision_context

    findings, note = _findings(view)
    lines += ["## Findings to review", "", note, ""]
    if view.metrics:
        lines += [_result_counts(view), ""]
    lines.extend(
        f"- {decision_label(m.decision)} — Result {i}: {clean(m.display_name)} · {clean(m.display_scope)} ({'required' if m.required else 'advisory'}) — {clean(m.display_explanation)} Suggested follow-up: {clean(suggested_action(m))} Supporting record: {clean(m.evidence_source or 'Not supplied with this view')}"
        for i, m in findings
    )
    lines += [
        "",
        "Supporting evidence: the numbered results and decision checks below.",
        "",
    ]
    for heading, rows in _review_sections(view):
        lines += ["", f"## {heading}", ""]
        lines.extend(f"- **{clean(k)}:** {clean(v)}" for k, v in rows)
    if view.explanations:
        lines += ["", "## Case and operational explanations", ""] + [
            f"- **{clean(k)}:** {clean(v)}" for k, v in view.explanations
        ]
    lines += ["", "## Scope and limitations", ""]
    lines.extend(f"- {clean(s)}" for s in (view.limitations or (_MISSING_LIMITATIONS,)))
    lines += [
        "",
        "## Decision follow-up" if view.review else "## Next decision",
        "",
        clean(view.review.next_action)
        if view.review
        else _UNSIGNED_DECISION
        if view.unsigned
        else _NEXT_DECISION,
        "",
    ]
    if view.next_steps and not view.review:
        lines += ["### Next steps", ""]
        lines.extend(f"{i}. {clean(s)}" for i, s in enumerate(view.next_steps, 1))
    if view.review:
        lines += ["", "## Review rationale", ""]
        lines.extend(f"- **{clean(k)}:** {clean(v)}" for k, v in view.review.basis)
    if view.subjects or view.context or view.changes:
        lines += ["## What was compared", ""]
        context = _comparison_view(view)
        # Paired lists retain full identifiers in narrow Markdown terminals;
        # table cells can silently ellipsize long model and artifact names.
        for label, baseline, subject, changed in context.rows:
            difference = "Differs" if changed else "Same displayed text"
            lines += [
                "",
                f"### {clean(label)}: {difference}",
                "",
                f"- **Baseline:** {clean(baseline)}",
                f"- **Candidate:** {clean(subject)}",
            ]
        for heading, entries in (
            ("Matching displayed fields", context.matching),
            ("Additional fields", context.additional),
        ):
            if entries:
                lines += ["", "### " + heading, ""]
                if heading == "Matching displayed fields":
                    lines += [_MATCHING_CONTEXT_NOTE, ""]
                lines.extend(f"- **{clean(k)}:** {clean(v)}" for k, v in entries)
        if view.changes:
            lines += ["", "### Recorded changes", ""]
            lines.extend(f"- {clean(change)}" for change in view.changes)
    if lead:
        lines += ["", "## Comparison summary", "", clean(view.summary), ""]
    for result_index, metric in enumerate(view.metrics, 1):
        lines += [
            "",
            f"## {clean(metric.display_name)}: {clean(metric.display_scope)}",
            "",
            f"**{decision_label(metric.decision)}**. {clean(metric.display_explanation)}",
            "",
            f"| Baseline | Candidate | Change | {clean(metric.count_label)} |",
            "| --- | --- | --- | --- |",
            "| "
            + " | ".join(
                map(
                    clean,
                    [metric.baseline, metric.candidate, metric.change, metric.count],
                )
            )
            + " |",
            "",
        ]
        for label, detail in (
            ("Baseline", metric.baseline_detail),
            ("Candidate", metric.candidate_detail),
            (metric.count_label, metric.count_detail),
        ):
            if detail:
                lines += [f"{clean(label)}: {clean(detail)}.", ""]
        if len(view.metrics) > 1:
            for label, value in change_boundary(metric):
                lines += [f"- **{clean(label)}** {clean(value)}", ""]
        if metric.interval:
            i = metric.interval
            lines += [
                f"{clean(_interval_label(i))}: [{i.display(i.lower)}, {i.display(i.upper)}] {clean(i.unit)}.",
                "",
                "### How to read this comparison",
                "",
            ]
            for label, explanation in _interval_reading(i):
                lines += [f"**{clean(label)}:** {clean(explanation)}", ""]
            if i.basis:
                lines += ["### How this interval was calculated", ""]
                for paragraph in i.basis:
                    lines += [clean(paragraph), ""]
        lines += ["### Decision checks", ""]
        if metric.checks:
            lines += [
                "| Check | Observed | Required | Result |",
                "| --- | --- | --- | --- |",
            ]
        lines.extend(
            "| "
            + " | ".join(
                map(clean, [c.display_name, c.observed, c.required, _status(c)])
            )
            + " |"
            for c in metric.checks
        )
        lines.append("")
        if not metric.checks:
            lines += [_MISSING_CHECKS, ""]
        lines += [
            f"Result {result_index} · Supporting record: {clean(metric.evidence_source or 'Not supplied with this view')}",
            "",
        ]
        lines.extend(f"- {clean(n)}" for n in metric.notes)
    lines += ["", "## Evidence identities", ""]
    lines.extend(f"- **{clean(k)}:** {clean(v)}" for k, v in view.identity)
    details = _metric_identifier_details(view)
    if include_details:
        if view.technical_note:
            lines.extend(["", clean(view.technical_note)])
        details += (*view.details, ("Exact comparison data", view.technical))
    for heading, data in details:
        lines += [
            "",
            f"## {clean(heading)}",
            "",
            "```json",
            visible_controls(
                json.dumps(
                    data,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
            ).replace("`", "\\u0060"),
            "```",
        ]
    return "\n".join(lines) + "\n"
