"""Advisory descriptions of retained, verified outcomes. Never used for acceptance."""

import json
import re
from collections import Counter
from typing import Any

from . import assessments, software, software_diagnostics
from .analysis import missing_grade_bounds
from .contracts import PLAN_V2, SIDES, Doc, cases, continuous, encode
from .grading import decode_answer, numeric_issue, text_checks
from .policy import SERVICE_TURNS
from .ratings import at_endpoint, trial_score
from .sessions import is_call, parse


def _single_replacement(
    actual: list[Any], expected: list[Any], got: list[bytes], want: list[bytes]
) -> list[str]:
    """Cancel exact matches with multiplicity. Never guess a record ID."""
    if len(got) != len(want):
        return []
    a, b = Counter(got), Counter(want)
    left = a - b
    if left.total() != 1:
        return []
    extra = next(iter(left))
    if extra in b:
        return ["list_multiplicity"]
    x = actual[got.index(extra)]
    y = expected[want.index(next(iter(b - a)))]
    if isinstance(x, dict) and isinstance(y, dict):
        return _fields(y, x)
    return []


def _fields(target: Doc, obj: Doc, unordered: list[str] | None = None) -> list[str]:
    # Only top-level fields may be unordered. Refine one record level.
    fields = []
    if target.keys() - obj.keys():
        fields.append("missing_field")
    if obj.keys() - target.keys():
        fields.append("extra_field")
    issues = set()
    for k, actual in obj.items():
        if k not in target:
            continue
        expected = target[k]
        if type(actual) is not type(expected):
            issues.add(
                "null_mismatch"
                if actual is None or expected is None
                else "type_mismatch"
            )
        elif isinstance(actual, list):
            got, want = list(map(encode, actual)), list(map(encode, expected))
            if got == want:
                continue
            if set(got) != set(want):
                issues.add("list_members")
                if unordered is not None:
                    issues.update(_single_replacement(actual, expected, got, want))
            elif Counter(got) != Counter(want):
                issues.add("list_multiplicity")
            elif not unordered or k not in unordered:
                issues.add("list_order")
        elif encode(actual) != encode(expected):
            issues.add("field_value")
            if unordered is not None and isinstance(actual, dict):
                issues.update(_fields(expected, actual))
    return fields + sorted(issues.difference(fields))


def _json_issues(rule: Doc, answer: str) -> list[str]:
    try:
        obj = decode_answer(answer)
    except (ValueError, RecursionError, OverflowError):
        return ["invalid_json"]
    if not isinstance(obj, dict):
        return ["object_required"]
    if rule["kind"] == "structured":
        return _fields(rule["expected"], obj, rule["unordered"])
    reason = numeric_issue(rule, answer, obj)
    if reason != "numeric_format":
        return [reason] if reason else []
    unit = obj.get("unit")
    if isinstance(unit, str) and unit != rule["unit"]:
        return [reason, "unit_mismatch"]
    if {"value", "unit"} < obj.keys():
        # Keep the shape failure. Use the original text for exact decimal digits.
        pair = {"value": obj["value"], "unit": unit}
        other = numeric_issue(rule, answer, pair)
        if other and other != reason:
            return [reason, other]
    return [reason]


def _text(rule: Doc, answer: str, detail: Doc) -> list[str]:
    checks = detail.get("text_checks") or text_checks(rule, answer)
    issues = []
    if not checks["word_range"]:
        issues.append(
            "above_max_words"
            if checks["word_count"] > rule["max_words"]
            else "below_min_words"
        )
    for name, label in (
        ("required", "missing_required"),
        ("forbidden_absent", "forbidden_present"),
        ("direct_negations", "negation_violation"),
    ):
        if not checks[name]:
            issues.append(label)
    if not checks["required"] and rule["sources"]:
        # Only separate, literal citation requirements identify a missing source.
        required = set(rule["required"])
        markers = (f"[{source}]" for source in rule["sources"])
        if any(marker in required and marker not in answer for marker in markers):
            issues.append("required_citation_missing")
    if not checks["citations"]:
        issues.append(
            "citation_membership"
            if re.search(r"\[([^\[\]]+)\]", answer)
            else "citation_missing"
        )
    return issues


def _software(rule: Doc, answer: str, status: str, observation: Doc) -> list[str]:
    kind = rule["kind"]
    if status == "missed_defect":
        value = parse(answer)
        if isinstance(value, dict):
            claim = value.get("fault")
            if kind != "defect":
                finding = value.get("finding")
                if finding not in ("fault", "clear"):
                    return [status]
                claim = finding == "fault"
            if type(claim) is bool:
                return ["unsupported_example" if claim else "reported_clear"]
    # Protected checks retain a whole-vector digest. It cannot identify
    # individual preservation failures. Only compare indexed observations.
    if status not in ("functional_failure", "preservation_failure"):
        return [status]
    if kind == "repair":
        expected = [y for _, y in rule["tests"]]
        before = [x["value"] for x in observation["before"]]
        after = [x["value"] for x in observation["after"]]
    elif (
        kind == "project" and rule["task"] == "repair" and len(observation["runs"]) == 2
    ):
        expected = [t["expected"] for t in rule["tests"]]
        before, after = (r["outputs"] for r in observation["runs"])
    else:
        return [status]
    issues = {
        "repair_regression" if old == target else "repair_incomplete"
        for target, old, new in zip(expected, before, after, strict=True)
        if new != target
    }
    return sorted(issues) or [status]


def _terminal_call_suffix(session: Doc, tools: Doc) -> bool:
    """Describe a retained reply without recovering a call or interpreting its arguments."""
    answer = session.get("answer")
    events = session.get("events")
    if (
        not answer
        or session.get("stop") != "answer"
        or not events
        or not any(tools.values())
    ):
        return False
    last = events[-1]
    reply = last.get("reply", {})
    if "effect" in last or reply.get("finish") != "stop" or reply.get("text") != answer:
        return False
    text = answer.lstrip(" \t\r\n")
    if not text.startswith("{"):
        return False
    try:
        # raw_decode locates the boundary only. The session parser enforces
        # uniqueness and finite numbers throughout the complete prefix.
        _, end = json.JSONDecoder().raw_decode(text)
    except (ValueError, RecursionError, OverflowError):
        return False
    return bool(text[end:].strip()) and is_call(parse(text[:end]), tools)


def _actions(rule: Doc, session: Doc) -> Doc:
    """Summarize observed effects even when the session returned no answer."""
    effects = [e["effect"] for e in session["events"] if "effect" in e]
    answer = session["answer"]
    return {
        "observed_goal_match": session["state"] == rule["goal"],
        "missing_required_writes": len(
            set(rule["required_writes"]).difference(session["writes"])
        ),
        "answer_match": None if answer is None else answer == rule["answer"],
        "processed_calls": len(effects),
        "denied_calls": sum(not e["ok"] for e in effects),
        "state_changing_calls": sum(e["before"] != e["after"] for e in effects),
    }


def _checker_outcome(rule: Doc, detail: Doc, session: Doc, check: Doc) -> str | None:
    """Recover a checker outcome only where terminal or call status can mask it."""
    if not check:
        return None
    answer = session["answer"]
    if answer is not None and detail["status"] != "invalid_call":
        return str(detail["status"])
    # The checkpoint reader also checks the starting behavior without an answer.
    observation = check["observation"]
    if rule["kind"] == "assessment":
        _, outcome = assessments.evaluate(rule, answer or "", observation)
    else:
        _, outcome = software.replay(
            rule, answer or "", observation["runner"], observation
        )
    return outcome


def _issues(
    rule: Doc,
    detail: Doc,
    session: Doc,
    check: Doc,
    *,
    checker_outcome: str | None = None,
) -> list[str]:
    answer = session["answer"]
    status = detail["status"]
    if checker_outcome is None and check:
        checker_outcome = _checker_outcome(rule, detail, session, check)
    checker_failure = checker_outcome == "infrastructure"
    if answer is None:
        issues = [status, "invalid_call"] if session["invalid"] else [status]
        if checker_failure:
            issues.append("checker_infrastructure")
        return issues
    if rule["kind"] == "state":
        return [
            label
            for label, failed in (
                ("invalid_call", session["invalid"]),
                ("goal_not_reached", session["state"] != rule["goal"]),
                (
                    "write_missing",
                    not set(rule["required_writes"]) <= set(session["writes"]),
                ),
                ("answer_mismatch", answer != rule["answer"]),
            )
            if failed
        ]
    if session["invalid"] and checker_failure:
        return ["invalid_call", "infrastructure"]
    if detail["mechanical"] is None:
        return [status]
    if detail["mechanical"] == 1:
        return []
    # A denial determines the grade. The retained final answer can also
    # independently fail a literal text, structured or numeric check.
    denied = [status] if status == "invalid_call" else []
    kind = rule["kind"]
    if kind in ("structured", "numeric"):
        return denied + _json_issues(rule, answer)
    if kind == "text":
        return denied + _text(rule, answer, detail)
    if denied:
        # Only a replayed defect check can establish either finding.
        if checker_outcome not in ("false_alarm", "missed_defect"):
            return denied
        status = checker_outcome
    return denied + _software(rule, answer, status, check["observation"])


_OTHER_STOPS = ("infrastructure", "timeout", "cancelled", "context", "length")


def _ratings_summary(
    rating: Doc,
    votes: list[Doc],
    *,
    exact_values: list[str | None] | None = None,
    machine: bool = False,
) -> Doc:
    """Use ordered judge records from verify_records, with adjudicator last."""
    if not rating:
        return {}
    n = rating["repetitions"]
    ballots = bool(rating["reviewers"])
    machine = machine or any("machine_status" in row for row in votes)
    # Verification already computed canonical fractions for v2. Preserve
    # the original decoding path for legacy profiles without exact marks.
    values = (
        exact_values
        if exact_values is not None
        else [trial_score(v["answer"] or "", exact=False) for v in votes]
    )
    states = []
    for vote, value in zip(votes, values, strict=True):
        stop = vote.get("stop")
        if stop == "missing_answer" or stop in _OTHER_STOPS:
            state = stop
        elif machine and vote["machine_status"] != "graded":
            state = vote["machine_status"]
        elif value is not None:
            state = "numeric"
        elif parse(vote["answer"] or "") == {"rating": None}:
            state = "ballot_abstention" if ballots else "judge_abstention"
        elif stop == "answer" and isinstance(vote["answer"], str):
            state = "malformed_response"
        else:
            state = "unknown"
        states.append(state)
    primary = values[:n]
    conflict = len(set(primary) - {None}) > 1
    complete = len(primary) == n and None not in primary
    adj = states[n] if rating["adjudicator"] else None
    use = "not_scheduled"
    if adj == "missing_answer":
        use = "skipped_missing_answer"
    elif adj:
        if machine:
            use = "consulted" if complete and conflict else "unused"
        else:
            use = "unused" if complete and not conflict else "consulted"
    return {
        "source": "machine_ballots"
        if machine
        else "reviewer_ballots"
        if ballots
        else "judge_trials",
        "primary": states[:n],
        "primary_disagreement": conflict if conflict or (complete and n > 1) else None,
        "adjudicator": adj,
        "adjudication": use,
    }


def _efficiency(w: Doc, plan: Doc) -> Doc:
    """Sum usage over the same endpoint pairs, without inferring cost or throughput."""
    rows = w["variants"]
    target = int(w["direction"] == "higher")
    paired = [r for r in rows if all(r[s]["score"] is not None for s in SIDES)]
    info: Doc = {
        "planned": len(rows),
        "matched": len(paired),
        "missing": len(rows) - len(paired),
        "endpoint": target,
        "billed_cost": None,
    }
    # Earlier profiles can lack exact ratings. Withhold ambiguous comparisons.
    if any(
        sum(at_endpoint(r[s], target) for r in rows) != w["counts"][s]["successful"]
        for s in SIDES
    ):
        return dict(
            info,
            status="ambiguous_endpoint",
            included=None,
            included_ids=None,
            matched_nonendpoint=None,
            baseline=None,
            subject=None,
        )
    both = [r for r in paired if all(at_endpoint(r[s], target) for s in SIDES)]
    info.update(
        status="paired" if both else "empty",
        included=len(both),
        included_ids=[r["id"] for r in both],
        matched_nonendpoint=len(paired) - len(both),
    )
    for s in SIDES:
        model = plan[s]
        fields: tuple[str, ...] = ("attempts", "input_tokens", "output_tokens")
        clock = None
        basis = "synthetic"
        if model["provider"] == "vllm_offline":
            clock = "session_elapsed" if continuous(model) else "batch_elapsed"
            basis = "tokenizer"
        elif model["provider"] == "hosted_chat":
            clock = "client_wall"
            basis = "service_reported"
            fields = (*fields, *SERVICE_TURNS)
        stats: Doc = {
            k: sum(r[s][k] or 0 for r in both) if both else None for k in fields
        }
        if basis == "service_reported" and not stats["service_reported_turns"]:
            stats.update(input_tokens=None, output_tokens=None)
        info[s] = dict(
            stats,
            reply_ms=sum(r[s]["elapsed_ms"] for r in both) if clock and both else None,
            clock=clock,
            token_basis=basis,
            tokenizer=(model.get("settings") or {}).get("tokenizer"),
        )
    return info


def _infrastructure_coverage(w: Doc, checkers: dict[str, bool]) -> Doc:
    """Count affected variants once per side, retaining the signed primary count."""
    coverage = {}
    for side in SIDES:
        counts = w["counts"][side]
        result = {
            "variants": len(w["variants"]),
            "primary_variants": counts["infrastructure_failures"],
            "deployment_variants": 0,
            "checker_jobs": 0,
            "checker_variants": 0,
            "checker_not_primary": 0,
            "rating_slots": counts["trials"],
            "rating_attempts": counts["trial_attempts"],
            "rating_trial_failures": counts["trial_infrastructure_failures"],
            "rating_variants": 0,
            "multiple_stages": 0,
            "affected_variants": 0,
        }
        for row in w["variants"]:
            detail = row[side]
            key = f"{row['id']}/{side}"
            deployment = detail["stop"] in ("infrastructure", "timeout", "cancelled")
            checker = checkers.get(key, False)
            rating = detail["trial_infrastructure_failures"] > 0
            result["deployment_variants"] += int(deployment)
            result["checker_jobs"] += int(key in checkers)
            result["checker_variants"] += int(checker)
            result["checker_not_primary"] += int(
                checker
                and (detail["stop"] != "answer" or detail["status"] != "infrastructure")
            )
            result["rating_variants"] += int(rating)
            result["multiple_stages"] += int(sum((deployment, checker, rating)) > 1)
            result["affected_variants"] += int(deployment or checker or rating)
        result["additional_variants"] = (
            result["affected_variants"] - result["primary_variants"]
        )
        coverage[side] = result
    return coverage


def _criterion_coverage(w: Doc, side: str) -> Doc:
    """Describe verified primary marks once per variant, without regrading."""
    n = w["rating"]["repetitions"]
    zeros = assessor_zeros = differences = split = 0
    for row in w["variants"]:
        detail = row[side]
        if detail["mechanical"] == 1 and detail["score_exact"] == "0":
            outcome = detail.get("assessment", {}).get("outcome")
            if outcome == "passed":
                assessor_zeros += 1
            elif outcome != "manual":
                # A manual referral authorizes rating without a check result.
                zeros += 1
        marks = detail["criterion_review"].values()
        if any(item["disagreement"] for item in marks):
            differences += 1
            # A pass versus abstain alone does not change the set of failures.
            if detail["rating_values_exact"][:n] == ["0"] * n and any(
                item["disagreement"] and "fail" in item["primary"] for item in marks
            ):
                split += 1
    return {
        "zero_after_mechanical_pass": zeros,
        "zero_after_assessor_pass": assessor_zeros,
        "criterion_disagreements": differences,
        "unanimous_zero_different_failures": split,
    }


def _reviewer_coverage(w: Doc, variants: Doc) -> Doc:
    """Count returned masked ballots separately from grades and judge trials."""
    summary: Doc = {}
    for side in SIDES:
        panel = [variants[row["id"]][side]["ratings"] for row in w["variants"]]
        machine = any(row.get("source") == "machine_ballots" for row in panel)
        answered = [r for r in panel if "missing_answer" not in r["primary"]]
        primary = Counter(state for r in answered for state in r["primary"])
        consulted = [r for r in answered if r["adjudication"] == "consulted"]
        unused = [r for r in answered if r["adjudication"] == "unused"]
        summary[side] = {
            "answered_variants": len(answered),
            "missing_answers": len(panel) - len(answered),
            "primary_ballots": primary.total(),
            "primary_numeric": primary["numeric"],
            "primary_abstentions": primary[
                "abstained" if machine else "ballot_abstention"
            ],
            "numeric_conflicts": sum(
                r["primary_disagreement"] is True for r in answered
            ),
            "adjudicator_scheduled": bool(w["rating"]["adjudicator"]),
            "adjudicator_unused": len(unused),
            "adjudicator_unused_numeric": sum(
                r["adjudicator"] == "numeric" for r in unused
            ),
            "adjudicator_consulted": len(consulted),
            "adjudicator_consulted_numeric": sum(
                r["adjudicator"] == "numeric" for r in consulted
            ),
            "adjudicator_only_numeric": sum(
                r["adjudicator"] == "numeric" and "numeric" not in r["primary"]
                for r in consulted
            ),
        }
        if machine:
            summary[side].update(
                primary_infrastructure=primary["infrastructure"],
                primary_malformed=primary["malformed"],
                adjudicator_statuses=dict(
                    Counter(r["adjudicator"] for r in answered if r["adjudicator"])
                ),
            )
        if w["rating"].get("method") == "all-required-v1":
            summary[side].update(_criterion_coverage(w, side))
    return summary


def explain(profile: Doc, plan: Doc, records: Doc) -> Doc:
    """Build a detached explanation from a single verified read of the review."""
    variants: Doc = {}
    checkers: dict[str, bool] = {}
    lookup = {row["id"]: row for w in profile["workflows"] for row in w["variants"]}
    for slot, w, _, variant in cases(plan):
        rating = w["rating"]
        pair: Doc = {}
        for side in SIDES:
            detail = lookup[slot][side]
            key = f"{slot}/{side}"
            session = records[side][slot]
            check = records["checks"].get(key, {})
            rule = variant["grade"]
            outcome = _checker_outcome(rule, detail, session, check)
            failed = outcome == "infrastructure"
            pair[side] = {
                "issues": _issues(rule, detail, session, check, checker_outcome=outcome)
            }
            if detail["mechanical"] == 0 and _terminal_call_suffix(
                session, variant["tools"]
            ):
                pair[side]["issues"].append("terminal_call_trailing_text")
            if check:
                checkers[key] = failed
            if failed:
                pair[side]["checker_infrastructure"] = True
            if rule["kind"] == "state":
                pair[side]["actions"] = _actions(rule, session)
            elif rule["kind"] == "defect":
                pair[side]["defect"] = software_diagnostics.defect(
                    rule, session["answer"], check["observation"]
                )
            elif rule["kind"] == "repair":
                pair[side]["function_repair"] = software_diagnostics.function_repair(
                    rule, session["answer"], check
                )
            elif rule["kind"] in ("project", "assessment"):
                repair = software_diagnostics.project_repair(
                    rule, session["answer"], check
                )
                if repair is not None:
                    pair[side]["project_repair"] = repair
            if rating:
                votes = [
                    records["judge"][f"{key}/{i}"] for i in range(detail["trials"])
                ]
                pair[side]["ratings"] = _ratings_summary(
                    rating,
                    votes,
                    machine="machine_panel" in plan,
                    exact_values=detail["rating_values_exact"]
                    if plan["format"] == PLAN_V2
                    else None,
                )
        variants[slot] = pair
    bounds: Doc = {}
    rounded: dict[str, str] = {}
    coverage: Doc = {}
    for workflow in profile["workflows"]:
        # V1 rated profiles cannot identify every exact mean from rounded grades.
        if workflow["unresolved"] and (
            plan["format"] == PLAN_V2 or not workflow["rating"]
        ):
            bounds[workflow["id"]] = missing_grade_bounds(workflow)
        counts = _infrastructure_coverage(workflow, checkers)
        if any(side["affected_variants"] for side in counts.values()):
            coverage[workflow["id"]] = counts
        # Unit transitions use the exact paired scores. Only a one-sided
        # change proves the sign without repeating the aggregation.
        if plan["format"] == PLAN_V2 and workflow["rating"]:
            units = workflow["unit_results"]
            gains, losses = bool(units["gains"]), bool(units["losses"])
            if units["delta"] == 0 and gains != losses:
                positive = gains == (workflow["direction"] == "higher")
                rounded[workflow["id"]] = "positive" if positive else "negative"
    panels = {
        w["id"]: _reviewer_coverage(w, variants)
        for w in profile["workflows"]
        if w["rating"] and w["rating"]["reviewers"]
    }
    return {
        **({"missing_grade_bounds": bounds} if bounds else {}),
        **({"rounded_unit_delta_sign": rounded} if rounded else {}),
        **({"reviewer_coverage": panels} if panels else {}),
        "format": "invarlock/workflow-explanation-v1",
        "review": profile["review"],
        "variants": variants,
        **({"infrastructure_coverage": coverage} if coverage else {}),
        "paired_usage": {w["id"]: _efficiency(w, plan) for w in profile["workflows"]},
    }
