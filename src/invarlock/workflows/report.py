"""Self-contained presentation of recipient-verified profiles. No policy logic."""

import os
from collections.abc import Iterator
from fractions import Fraction
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

from invarlock._report.formatting import _detail_content, escape
from invarlock.captured_contracts import atomic_write, require_outside

from .contracts import SIDES, Doc, encode, require
from .evidence import verify, verify_records

_STYLE = """
main{max-width:1120px;margin:auto;padding:32px 4%}
h1{letter-spacing:-.035em;font-size:clamp(30px,5vw,46px);margin:24px 0 8px}
h2{margin-top:2em;scroll-margin-top:1em}
.result{font-size:1.15em;font-weight:600}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:12px 9px;text-align:right;border-bottom:1px solid #cad6e0}
th:first-child,td:first-child{text-align:left}
summary{padding:10px 0;cursor:pointer;overflow-wrap:anywhere}
a{color:#07598c;text-underline-offset:3px}a:focus-visible,summary:focus-visible{outline:3px solid #d97706}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px}
code,.links,h1,h2,p,th,td{overflow-wrap:anywhere}
.links a{display:inline-block;max-width:100%;margin:0 1em .3em 0}
.observations{padding:0 12px 4px;border-left:3px solid #24789b}
.observations p{margin:.4em 0}
@media screen{
thead th,td{overflow-wrap:normal}
th[scope=row]{min-width:12ch}
}
@media(max-width:720px){
thead{position:absolute;clip-path:inset(100%);width:1px;height:1px;overflow:hidden}
tbody,tr,td,th[scope=row]{display:block}
tr{padding:12px 0;border-bottom:1px solid #9cadbf}
td,th[scope=row]{padding:4px 0;border:0}
td:before{content:attr(data-label);float:left;font-weight:500}
}
"""


def _value(value: float | None, exact: str | None = None) -> str:
    if value is None:
        return "Missing"
    if (value == 0 and exact == "0") or (value == 1 and exact == "1"):
        return exact
    if exact is not None and Fraction(str(value)) != Fraction(exact):
        return exact
    return str(int(value)) if value == int(value) else repr(value)


def notices(result: Doc) -> Iterator[str]:
    """Disclose the limits of the evidence even in a collapsed review."""
    deployments = result.get("deployments", {})
    if result["synthetic"]:
        roles = [
            side
            for side in (*SIDES, "judge")
            if (deployments.get(side) or {}).get("provider") == "synthetic"
        ]
        if deployments.get("runner") == "synthetic":
            roles.append("runner")
        yield "Synthetic measurements" + (" · " + ", ".join(roles) if roles else "")
    hosted = [
        side
        for side in SIDES
        if (deployments.get(side) or {}).get("provider") == "hosted_chat"
    ]
    if hosted:
        yield "Hosted chat · " + ", ".join(hosted)
        yield (
            "The collector attests to the recorded exchanges. The artifact identifies the "
            "declared service configuration. Model and revision are owner labels. "
            "Verification cannot establish hidden weights, independent service provenance "
            "or repeatable generation."
        )
        yield (
            "Hosted token sums cover service-reported usage only. Local context estimates are excluded. "
            "Hosted elapsed time measures client wall time. Do not assume counts or timings "
            "are comparable across deployments. Billed cost is unknown."
        )
    if "machine_panel" in result:
        yield (
            "External machine ratings. Signatures identify the keys that attested to each result. "
            "Actual inference, grader independence and calibration remain unverified. "
            "Machine usage and charges are unknown."
        )
    elif any((w["rating"] or {}).get("reviewers") for w in result["workflows"]):
        yield "Ballot signatures identify keys. Human authorship and independent judgment remain unverified."
    if any(
        (w["rating"] or {}).get("method") == "all-required-v1"
        for w in result["workflows"]
    ):
        yield (
            "Criterion marks follow the reviewer order in plan.json. Each ballot covers the whole answer. "
            "Any failed criterion gives zero. An abstention with no failures leaves the ballot ungraded. "
            "Disputes and adjudication concern whole ballots. Reviewers can agree on zero for different reasons."
        )
    if any(
        row[side].get("assessment", {}).get("outcome") == "manual"
        for w in result["workflows"]
        for row in w["variants"]
        for side in SIDES
    ):
        yield "Includes manual referrals. A referral supplies no test result."


def pending_critical(workflow: Doc) -> list[str]:
    """Make pending critical grades visible without rewriting signed v1 results."""
    if "pending_critical" in workflow:
        return list(workflow["pending_critical"])
    failed = set(workflow["critical_failures"])
    return [
        row["id"]
        for row in workflow["variants"]
        if row["critical"]
        and row["subject"]["score"] is None
        and row["id"] not in failed
    ]


def pending_warning(workflow: Doc, pending: list[str]) -> str:
    legacy = (
        " · Legacy policy may still pass" if "pending_critical" not in workflow else ""
    )
    return f"{len(pending)} pending critical grade{'s' if len(pending) != 1 else ''}{legacy}"


ADVISORY = (
    "Advisory details are derived from the verified records. They do not change the policy result. "
    "Usage covers retained deployment replies on pairs where both scores reached the preferred endpoint. "
    "Attempts count admissions per variant. Reply times overlap and exclude unobserved work. "
    "Judge usage is separate. Billed cost is unknown."
)


def _service_usage(usage: Doc) -> str:
    reported = usage["service_reported_turns"]
    text = (
        f"{usage['input_tokens']} in / {usage['output_tokens']} out (service-reported tokens)"
        if reported
        else "No service usage reported"
    )
    return (
        f"{text} · Turns reported {reported} · usage unknown {usage['service_unknown_turns']} "
        f"· locally withheld {usage['service_withheld_turns']}"
    )


def usage_lines(info: Doc) -> list[str]:
    """Use the same conditional denominators on screen and in HTML."""
    coverage = f"{info['matched']} matched variants · Missing pairs {info['missing']}"
    if info["status"] == "ambiguous_endpoint":
        return [f"{coverage}. Rounding prevents reliable endpoint identification."]
    lines = [f"Both scored {info['endpoint']} on {info['included']} of {coverage}."]
    if info["included"]:
        for side in SIDES:
            usage = info[side]
            if usage["token_basis"] == "service_reported":
                lines.append(
                    f"{side.title()} · Attempts {usage['attempts']} · {_service_usage(usage)} "
                    f"· {usage['reply_ms']} ms summed client wall time"
                )
                continue
            basis = (
                "synthetic counts" if usage["token_basis"] == "synthetic" else "tokens"
            )
            clock = usage["clock"]
            elapsed = (
                "timing unavailable"
                if clock is None
                else f"{usage['reply_ms']} ms summed {clock.replace('_', ' ')}"
            )
            lines.append(
                f"{side.title()} · Attempts {usage['attempts']} · {usage['input_tokens']} in / "
                f"{usage['output_tokens']} out ({basis}) · {elapsed}"
            )
    return lines


def workflow_lines(explanation: Doc, workflow: str) -> list[str]:
    """Use the same coverage denominators on screen and in HTML."""
    lines = usage_lines(explanation["paired_usage"][workflow])
    if bounds := explanation.get("missing_grade_bounds", {}).get(workflow):
        ranges = " · ".join(
            f"{level.title()} {bounds[level][0]} to {bounds[level][1]}"
            for level in ("variants", "scenarios", "units")
        )
        lines.append(
            "Missing-grade bounds · subject minus baseline · "
            + ranges
            + ". Missing final grades range independently from 0 to 1 unless a mechanical failure fixes the outcome. "
            "The signed profile retains outer bounds. Missing pairs stay unresolved. These ranges exclude sampling uncertainty."
        )
    if sign := explanation.get("rounded_unit_delta_sign", {}).get(workflow):
        lines.append(
            f"Mean change across units · subject minus baseline · {sign} (rounded to 0)"
        )
    coverage = explanation.get("infrastructure_coverage", {}).get(workflow, {})
    for side, c in coverage.items():
        lines.append(
            f"{side.title()} · Infrastructure affected {c['affected_variants']} of "
            f"{c['variants']} variants · Primary status {c['primary_variants']} · "
            f"Multiple stages {c['multiple_stages']} · Deployment {c['deployment_variants']} · "
            f"Checker {c['checker_variants']} of {c['checker_jobs']} jobs "
            f"({c['checker_not_primary']} hidden by another status) · "
            f"Ratings affected {c['rating_variants']} variants "
            f"({c['rating_trial_failures']} failed trials, {c['rating_attempts']} attempts, {c['rating_slots']} slots)"
        )
    panels = explanation.get("reviewer_coverage", {})
    for side, panel in panels.get(workflow, {}).items():
        if not panel["answered_variants"]:
            lines.append(
                f"{side.title()} · Missing answers {panel['missing_answers']} · No ballots assigned"
            )
            continue
        line = (
            f"{side.title()} · Answers {panel['answered_variants']} · Missing answers {panel['missing_answers']} · "
            f"Numeric primary ballots {panel['primary_numeric']} of {panel['primary_ballots']} · "
            f"Primary abstentions {panel['primary_abstentions']} · "
            f"Variants with numeric disagreement {panel['numeric_conflicts']}"
        )
        if "primary_infrastructure" in panel:
            line += (
                f" · Malformed primary replies {panel['primary_malformed']}"
                f" · Primary infrastructure failures {panel['primary_infrastructure']}"
            )
        if panel["adjudicator_scheduled"] and "adjudicator_statuses" in panel:
            states = panel["adjudicator_statuses"]
            line += (
                f" · Adjudicator consultations {panel['adjudicator_consulted']}"
                f" · Numeric marks on consultation {panel['adjudicator_consulted_numeric']}"
                f" · Unused adjudicator ballots {panel['adjudicator_unused']}"
                f" · All adjudicator abstentions {states.get('abstained', 0)}"
                f" · Malformed replies {states.get('malformed', 0)}"
                f" · Infrastructure failures {states.get('infrastructure', 0)}"
            )
        elif panel["adjudicator_scheduled"]:
            line += (
                f" · Adjudicator consultations {panel['adjudicator_consulted']} "
                f"({panel['adjudicator_consulted'] - panel['adjudicator_consulted_numeric']} abstentions) · "
                f"Numeric marks on consultation {panel['adjudicator_consulted_numeric']} ("
                f"{panel['adjudicator_only_numeric']} without any numeric primary) · "
                f"Unused adjudicator ballots {panel['adjudicator_unused']}"
            )
        else:
            line += " · No adjudicator scheduled"
        lines.append(line)
        if "criterion_disagreements" in panel:
            count = panel["zero_after_mechanical_pass"]
            if "zero_after_assessor_pass" in panel:
                zeros = (
                    f"Zero grades after mechanical checks passed {count} · "
                    f"Zero grades after assessor reported a pass {panel['zero_after_assessor_pass']}"
                )
            else:
                zeros = f"Zero grades after a pass (mechanical and assessor counts combined) {count}"
            lines.append(
                f"{side.title()} variants · {zeros} · "
                f"Different primary criterion marks {panel['criterion_disagreements']} · "
                f"Unanimous primary zeros with different failed criteria {panel['unanimous_zero_different_failures']}"
            )
    return lines


def _repair_lines(repair: Doc) -> list[str]:
    lines = [f"Submission {repair['submission']}"]
    for label in ("before", "after"):
        run = repair[label]
        status = run["status"]
        if run["matches"] is not None:
            status = "matches expected" if run["matches"] else "differs from expected"
        if "observed" in run and run["status"] == "incomplete":
            status += f" ({run['observed']} observed, {run['interrupted']} interrupted, {run['invalid']} invalid)"
        lines.append(f"{label} {status}")
    if repair["paired_checks"] is not None:
        lines.append(
            f"{repair['paired_checks']} of {repair['suite_size']} checks paired"
        )
    else:
        lines.append(f"{repair['suite_size']} planned checks")
    if changes := repair["transitions"]:
        lines.append(
            f"fixed {changes['fixed']}, still failing {changes['still_failing']}, "
            f"preserved {changes['preserved']}, regressed {changes['regressed']}"
        )
    elif repair["retention"] == "vector_digest":
        lines.append("Whole suite result only")
    if repair["submission"] in ("edit", "identical_edit", "no_change"):
        lines.append("Behavior checks do not score the explanation")
    return lines


def observation_lines(pair: Doc, row: Doc) -> list[str]:
    lines = []
    for side in SIDES:
        item = pair[side]
        recorded = row[side]
        grade = recorded["score"]
        parts = [
            side.title(),
            "Ungraded"
            if grade is None
            else f"Grade {_value(grade, recorded.get('score_exact'))}",
        ]
        if "service_reported_turns" in recorded:
            parts.append(_service_usage(recorded))
        if grade is None and recorded["status"] == "review_required":
            parts.append("review required")
        outcome = recorded.get("assessment", {}).get("outcome")
        issues = item["issues"]
        # Explain the referral once, retaining independent deployment issues.
        if outcome in ("manual", "execute"):
            issues = [issue for issue in issues if issue != outcome]
        if issues:
            parts.append(
                ", ".join(
                    "Extra text followed a JSON object with a top-level call field. "
                    "The simulator treated the reply as a final answer and dispatched no call"
                    if issue == "terminal_call_trailing_text"
                    else issue
                    for issue in issues
                )
            )
        if recorded["status"] == "manual" or outcome == "manual":
            parts.append(
                "manual assessment referral · eligible for rating only"
                if recorded["mechanical"] == 1
                else "manual assessment referral · no test result"
            )
        elif outcome == "execute":
            parts.append("execution requested · no test result from request")
        elif not issues and outcome == "passed":
            parts.append("assessor reported pass")
        elif not issues and recorded["mechanical"] == 1:
            parts.append("mechanical checks passed")
        if actions := item.get("actions"):
            parts.append(
                "observed state matches goal"
                if actions["observed_goal_match"]
                else "observed state differs from goal"
            )
            match = actions["answer_match"]
            if match is None:
                parts.append("answer absent")
            else:
                parts.append("answer matches" if match else "answer differs")
            parts.append(
                f"missing required writes {actions['missing_required_writes']}"
            )
            parts.append(
                f"calls processed {actions['processed_calls']} "
                f"({actions['denied_calls']} denied, "
                f"{actions['state_changing_calls']} changed state)"
            )
        if defect := item.get("defect"):
            fixture = "faulty" if defect["declared_faulty"] else "clean"
            parts.append(f"Declared {fixture}")
            parts.append(
                f"Observed {defect['observed_inputs']} of {defect['planned_inputs']} inputs"
            )
            if defect["observed_mismatches"] is not None:
                parts.append(f"Observed mismatches {defect['observed_mismatches']}")
            if defect["claim"] in ("fault", "clear"):
                parts.append(f"Reported {defect['claim']}")
                if defect["example"]:
                    parts.append(f"example {defect['example']}")
                parts.append("Function checks do not score reason content")
        if repair := item.get("function_repair") or item.get("project_repair"):
            parts.extend(_repair_lines(repair))
        if rating := item.get("ratings"):
            marks = recorded["rating_values"]
            exact = recorded.get("rating_values_exact") or [None] * len(marks)
            labels = [
                _value(marks[i], exact[i]) if state == "numeric" else state
                for i, state in enumerate(rating["primary"])
            ]
            parts.append(f"{rating['source']} ({', '.join(labels)})")
            if rating["primary_disagreement"]:
                parts.append("numeric disagreement")
            if adj := rating["adjudicator"]:
                mark = _value(marks[-1], exact[-1]) if adj == "numeric" else adj
                parts.append(f"adjudicator {rating['adjudication']} ({mark})")
        line = " · ".join(parts).replace("_", " ")
        if criteria := recorded.get("criterion_review"):
            # Criterion IDs are exact lookup keys, including underscores.
            marks_by_id = []
            for name, item_marks in criteria.items():
                primary = (
                    ", ".join(
                        mark if mark is not None else "unavailable"
                        for mark in item_marks["primary"]
                    )
                    or "no answer"
                )
                conflict = (
                    " · different criterion marks" if item_marks["disagreement"] else ""
                )
                extra = item_marks["adjudicator"]
                if extra:
                    primary += f" · adjudicator mark {extra}"
                marks_by_id.append(f"{name} ({primary}{conflict})")
            line = " · ".join([line, *marks_by_id])
        lines.append(line)
    return lines


def _focus(result: Doc, ids: tuple[str, ...]) -> Doc:
    """Attach a navigation aid. Keep every verified workflow and score."""
    require(
        isinstance(ids, (tuple, list))
        and len(ids) <= 50
        and all(type(name) is str for name in ids)
        and len(set(ids)) == len(ids),
        "Choose up to 50 unique --case-id values",
    )
    if not ids:
        return result
    wanted = set(ids)
    total = missing = selected_missing = 0
    for workflow in result["workflows"]:
        total += len(workflow["variants"])
        missing += workflow["variant_results"]["missing"]
        for row in workflow["variants"]:
            if row["id"] in wanted:
                wanted.remove(row["id"])
                selected_missing += any(row[side]["score"] is None for side in SIDES)
    require(not wanted, "Requested case IDs are unavailable in the retained results")
    return {
        **result,
        "case_selection": {
            "purpose": "navigation_only",
            "case_ids": list(ids),
            "selected": len(ids),
            "selected_missing": selected_missing,
            "total": total,
            "missing": missing,
        },
    }


def _scope(selection: Doc) -> str:
    return (
        f"Selected variant pairs {selection['selected']} ({selection['selected_missing']} missing) · "
        f"Full review {selection['total']} ({selection['missing']} missing). "
        "Selection is for navigation only. Decisions use the full review. "
        "HTML and JSON still include all cases."
    )


def selection_lines(result: Doc) -> Iterator[str]:
    selection = result["case_selection"]
    yield _scope(selection)
    if "explanation" in result:
        return
    ids = selection["case_ids"]
    wanted = set(ids)
    rows = {
        row["id"]: row
        for w in result["workflows"]
        for row in w["variants"]
        if row["id"] in wanted
    }
    for name in ids:
        parts = [name]
        for side in SIDES:
            item = rows[name][side]
            score = _value(item["score"], item.get("score_exact"))
            parts.append(f"{side.title()} {score} ({item['status']})")
        yield " · ".join(parts)


def _observations(lines: list[str]) -> str:
    return (
        '<div class="observations">'
        + "".join(f"<p>{escape(line)}</p>" for line in lines)
        + "</div>"
    )


def render(result: Doc, evidence: Path, html: Path) -> str:
    return "".join(_html_parts(result, evidence, html))


def _html_parts(result: Doc, evidence: Path, html: Path) -> Iterator[str]:
    from invarlock._report.html_assets import _BRAND_MARK, _CSS

    require(result["verified"], "a verified profile is required")

    # Multiple variants can refer to the same evidence page. Bound reuse to this output.
    @lru_cache(maxsize=128)
    def link_to(shard: str) -> str:
        return quote(os.path.relpath(evidence / shard, html.parent))

    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">""",
        f'<title>Workflow review · {escape(result["run_id"])}</title><style>{_CSS}{_STYLE}</style></head><body><main id="top">',
        f'<header class="masthead">{_BRAND_MARK} InvarLock <span class="family">Workflow review</span></header>',
        f"<h1>{escape(result['run_id'])}</h1>",
        *(f"<p>{escape(note)}</p>" for note in notices(result)),
        f'<p class="result">Evidence verified · Policy {escape(result["policy_result"].replace("_", " "))} · Owner decision pending</p>',
        "<p>Scores weight declared independent units equally. Changes are subject minus baseline. Gains and losses count matched variants in the preferred direction.</p>",
    ]
    selected: dict[str, int] = {}
    if selection := result.get("case_selection"):
        selected = {name: i for i, name in enumerate(selection["case_ids"])}
        parts.append(
            f'<nav class="links" aria-label="Selected variants"><p>{escape(_scope(selection))}</p>'
        )
        for name, i in selected.items():
            parts.append(f'<a href="#selected-{i}">{escape(name)}</a>')
        parts.append("</nav>")
    if any(w["rating"] for w in result["workflows"]):
        parts.append(
            "<p>Displayed averages, changes and bounds are approximate. "
            "Expand each variant to inspect retained marks and exact fractions where available.</p>"
        )
    headers = [
        "Workflow",
        "Policy",
        "Baseline",
        "Subject",
        "Change",
        "Gains",
        "Losses",
        "Missing",
        "Units",
    ]
    parts.append(
        '<div class="scroll" tabindex="0" role="region" aria-label="Workflow decisions"><table><thead><tr>'
        + "".join(f'<th scope="col">{h}</th>' for h in headers)
        + "</tr></thead><tbody>"
    )
    rounded = result.get("explanation", {}).get("rounded_unit_delta_sign", {})
    for i, w in enumerate(result["workflows"]):
        summary = w["variant_results"]
        sign = rounded.get(w["id"])
        cells = [
            w["policy_result"].replace("_", " "),
            *(_value(w["scores"][side]) for side in SIDES),
            f"{sign} (rounded to 0)" if sign else _value(w["unit_results"]["delta"]),
            summary["gains"],
            summary["losses"],
            summary["missing"],
            w["independent_units"],
        ]
        parts.append(
            f'<tr><th scope="row"><a href="#w{i}">{escape(w["id"])}</a></th>'
            + "".join(
                f'<td data-label="{k}">{escape(str(v))}</td>'
                for k, v in zip(headers[1:], cells, strict=True)
            )
            + "</tr>"
        )
    parts.append(
        "</tbody></table></div><details><summary>Deployments, signer and evidence identities</summary>"
        + _detail_content(
            {
                k: v
                for k, v in result.items()
                if k not in ("workflows", "explanation", "case_selection")
            }
        )
        + "</details>"
    )
    explanation = result.get("explanation")
    if explanation:
        parts.append(f"<p>{ADVISORY}</p>")
    for i, w in enumerate(result["workflows"]):
        parts.append(
            f'<h2 id="w{i}">{escape(w["id"])} · {escape(w["policy_result"].replace("_", " "))}</h2>'
        )
        parts.append(
            f"<p>Metric · {escape(w['meaning'])} · {escape(w['unit'])} from 0 to 1 · {w['direction']} is better.</p>"
        )
        if (w["rating"] or {}).get("method") == "all-required-v1":
            parts.append(
                f'<p><a href="{link_to("plan.json")}">Criterion requirements and supporting evidence in plan.json</a></p>'
            )
        interval = w["interval"]
        bounds = (
            "Unavailable"
            if interval is None
            else " to ".join(str(x) for x in interval["delta"])
        )
        parts.append(
            f"<p>Scenarios {w['scenarios']} · Matched variants {w['variant_results']['matched']} · Critical failures {len(w['critical_failures'])} · Disputed {len(w['disputed'])}</p><p>Paired interval {escape(bounds)} · Allowed degradation {w['policy']['margin']}</p>"
        )
        pending = pending_critical(w)
        if pending:
            parts.append(
                f"<p><strong>{escape(pending_warning(w, pending))}</strong></p>"
            )
        if explanation:
            parts.append(_observations(workflow_lines(explanation, w["id"])))
        parts.append(
            "<details><summary>Coverage, uncertainty and rules</summary>"
            + _detail_content({k: v for k, v in w.items() if k != "variants"})
            + "</details>"
        )
        flagged = (
            ("critical failure", set(w["critical_failures"])),
            ("unresolved", set(w["unresolved"])),
            ("disputed", set(w["disputed"])),
            ("pending critical grade", set(pending)),
        )
        for row in w["variants"]:
            name = row["id"]
            flags = [label for label, slots in flagged if name in slots]
            attrs = f' open id="selected-{selected[name]}"' if name in selected else ""
            parts.append(
                f"<details{attrs}><summary>"
                + escape(name)
                + " · "
                + " → ".join(
                    _value(row[s]["score"], row[s].get("score_exact")) for s in SIDES
                )
                + (" · " + escape(", ".join(flags)) if flags else "")
                + "</summary>"
            )
            if explanation:
                parts.append(
                    _observations(observation_lines(explanation["variants"][name], row))
                )
            parts.append('<p class="links">')
            for side in SIDES:
                for shard in row[side]["evidence"]:
                    link = link_to(shard)
                    parts.append(f'<a href="{link}">{side} · {escape(shard)}</a> ')
            parts.append("</p>" + _detail_content(row) + "</details>")
            yield from parts
            parts.clear()
        parts.append('<a href="#top">Back to decisions</a>')
    parts.append("</main></body></html>")
    yield from parts


def check_destinations(evidence: Path, *paths: Path | None) -> None:
    """Check every destination before a verifier can issue a receipt."""
    targets = [path for path in paths if path is not None]
    for target in targets:
        require_outside(target, evidence)
    resolved = {p.resolve() for p in targets}
    require(len(resolved) == len(targets), "duplicate output path")
    require(
        all(parent not in resolved for path in resolved for parent in path.parents),
        "one workflow output cannot be a directory for another",
    )
    require(
        all(not p.exists() and not p.is_symlink() for p in targets),
        "workflow output already exists",
    )


def write_outputs(
    result: Doc, evidence: Path, html: Path | None, insights: Path | None
) -> None:
    if html:
        # Keep one encoded buffer for atomic publication and no full text copy.
        with BytesIO() as content:
            for part in _html_parts(result, evidence, html):
                content.write(part.encode())
            atomic_write(html, content.getvalue())
    if insights:
        atomic_write(insights, encode(result))


def report(
    evidence: Path,
    trust: Path,
    *,
    html: Path | None = None,
    insights: Path | None = None,
    explain: bool = False,
    case_ids: tuple[str, ...] = (),
) -> Doc:
    """Render the complete review. Case IDs focus navigation without hiding other evidence."""
    check_destinations(evidence, html, insights)
    if explain:
        from . import diagnostics

        result, plan, records = verify_records(evidence, trust)
        result = {**result, "explanation": diagnostics.explain(result, plan, records)}
        # The detached explanation no longer needs the full replay. Release
        # prompts, answers and traces before allocating the output buffers.
        del plan, records
    else:
        result = verify(evidence, trust)
    result = _focus(result, case_ids)
    write_outputs(result, evidence, html, insights)
    return result
