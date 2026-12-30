"""Replay case gates separately from independent-unit statistical decisions."""

from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from statistics import fmean
from typing import Any

from invarlock.judge_measurements.statistics import (
    GateDecision,
    combine_decisions,
    decide_effect,
    decide_subject_bound,
    hoeffding_interval,
)
from invarlock.paired_exact_match import paired_exact_match_statistics

from . import assessments, ratings, software
from .analysis import forecast, paired_summary
from .contracts import PLAN_V2, SIDES, Doc, digest
from .grading import grade

type Score = Fraction | None
type Pair = tuple[Score, Score]

SERVICE_TURNS = (
    "service_reported_turns",
    "service_unknown_turns",
    "service_withheld_turns",
)


def _generation(events: list[Doc], hosted: bool) -> Doc:
    """Only a hosted reply with retained service evidence carries observed usage."""
    generation = []
    elapsed = inputs = outputs = reported = unknown = withheld = 0
    for event in events:
        reply = event["reply"]
        generation.append([event["history"], reply["text"], reply["finish"]])
        if hosted and reply["finish"] == "tool_calls":
            generation[-1].append(reply["service"]["call"])
        elapsed += reply["elapsed_ms"]
        if hosted and reply["service"] is None:
            # Local context admission uses a request-size estimate. A failed
            # exchange can also have zero placeholders and unknown consumption.
            if reply["finish"] == "context":
                withheld += 1
            else:
                unknown += 1
            continue
        reported += 1
        inputs += reply["input_tokens"]
        outputs += reply["output_tokens"]
    result: Doc = {
        "generation": digest(generation),
        "elapsed_ms": elapsed,
        "input_tokens": inputs if reported or not hosted else None,
        "output_tokens": outputs if reported or not hosted else None,
    }
    if hosted:
        result.update(
            service_reported_turns=reported,
            service_unknown_turns=unknown,
            service_withheld_turns=withheld,
        )
    return result


def _observe(
    w: Doc,
    v: Doc,
    slot: str,
    side: str,
    records: Doc,
    runner: str,
    *,
    exact: bool = False,
    machine: bool = False,
    hosted: bool = False,
) -> tuple[Score, Doc]:
    row = records[side][slot]
    answer = row["answer"]
    status = row["stop"]
    links = [row["shard"]]
    rule = v["grade"]
    mechanical: int | None = None
    details: Doc = {}
    if rule["kind"] == "assessment":
        check = records["checks"][f"{slot}/{side}"]
        links.append(check["shard"])
        # The checkpoint reader authenticates the checker and exact request before analysis.
        body = check["observation"]["body"]
        route = body["outcome"]
        details["assessment"] = {k: rule[k] for k in ("method", "material", "assessor")}
        details["assessment"].update(
            outcome=route, observation=digest(check["observation"])
        )
        if answer is not None:
            mechanical, status = assessments.evaluate(
                rule, answer, check["observation"]
            )
            if (
                route == "manual"
                and not machine
                and "suite" not in rule
                and w["rating"]
                and w["rating"]["reviewers"]
            ):
                mechanical = 1
    elif rule["kind"] in ("defect", "repair", "project"):
        check = records["checks"][f"{slot}/{side}"]
        links.append(check["shard"])
        mechanical, reason = software.replay(
            rule, answer or "", runner, check["observation"]
        )
        if answer is not None:
            status = reason
    elif answer is not None:
        mechanical = grade(rule, answer, row, details=details)
    if "functions" in v["tools"]:
        details["tools"] = {
            "calls": sum("effect" in event for event in row["events"]),
            "simulator": v["tools"]["simulator"]["kind"],
            "final_state": digest(row["state"]),
            "invalid": row["invalid"],
        }
    if answer is None:
        # A checker can classify an empty submission, but a session that never
        # returned an answer must keep its actual terminal event. A prior denied
        # action neither erases a hard limit nor turns a worker loss into a grade.
        mechanical = (
            0
            if status in ("call_limit", "turn_limit", "token_limit", "length")
            else None
        )
    elif row["invalid"] and (
        mechanical is not None or rule["kind"] in ("assessment", "project")
    ):
        mechanical, status = 0, "invalid_call"
    rating = w["rating"]
    votes = []
    judge_inputs = judge_outputs = judge_elapsed = 0
    trial_failures = trial_attempts = 0
    scores: list[Score] = []
    disputed = False
    value: Score = None if mechanical is None else Fraction(mechanical)
    if status == "review_required" and not rating:
        # A valid mechanical result is useful evidence, even when a required
        # reviewer has not been assigned and the final grade must stay open.
        value = None
    if rating:
        n = rating["repetitions"] + int(bool(rating["adjudicator"]))
        votes = [records["judge"][f"{slot}/{side}/{rep}"] for rep in range(n)]
        if machine:
            statuses = [
                vote["machine_status"] if "machine_status" in vote else vote["stop"]
                for vote in votes
            ]
            details["machine_statuses"] = statuses
            trial_failures = statuses.count("infrastructure")
        for vote in votes:
            links.append(vote["shard"])
            stop = vote.get("stop")
            trial_failures += stop in ("infrastructure", "timeout", "cancelled")
            if stop != "missing_answer":
                trial_attempts += vote["attempts"]
            for event in vote.get("events", ()):
                reply = event["reply"]
                judge_inputs += reply["input_tokens"]
                judge_outputs += reply["output_tokens"]
                judge_elapsed += reply["elapsed_ms"]
        scores = [ratings.trial_score(r["answer"] or "", exact=exact) for r in votes]
        value, disputed = ratings.resolve(votes, rating, values=scores)
        if "criteria" in v:
            details["criterion_review"] = ratings.criterion_review(
                v["criteria"], votes, rating
            )
        if mechanical is None or answer is None:
            value = None
        elif mechanical == 0 and value is not None:
            value = Fraction(0 if w["direction"] == "higher" else 1)
        if exact:
            details["score_exact"] = str(value) if value is not None else None
            details["rating_values_exact"] = [
                str(x) if x is not None else None for x in scores
            ]
    graded = [x for x in scores if x is not None]
    return value, {
        **details,
        "score": float(value) if value is not None else None,
        "answer_sha256": digest(answer),
        **_generation(row["events"], hosted),
        "attempts": row["attempts"],
        "stop": row["stop"],
        "judge_usage": {
            "input_tokens": None if machine else judge_inputs,
            "output_tokens": None if machine else judge_outputs,
            "elapsed_ms": None if machine else judge_elapsed,
        },
        "status": status,
        "mechanical": mechanical,
        "rating_values": [float(x) if x is not None else None for x in scores],
        "disputed": disputed,
        "trials": len(votes),
        "graded_trials": len(graded),
        "rating_range": float(max(graded) - min(graded)) if len(graded) > 1 else None,
        "trial_infrastructure_failures": trial_failures,
        "trial_attempts": trial_attempts,
        "evidence": list(dict.fromkeys(links)),
    }


def _combine(values: list[Score], rated: bool) -> Score:
    # The average and the minimum both equal a unanimous score, including
    # all-missing groups. Keep exact fractions for mixed ratings.
    if values and values.count(values[0]) == len(values):
        return values[0]
    if None in values:
        return None
    present = [x for x in values if x is not None]
    return sum(present, Fraction()) / len(values) if rated else min(present)


def _statistical(w: Doc, design: Doc, units: list[Pair]) -> tuple[Doc | None, str]:
    p = w["policy"]
    if any(None in pair for pair in units):
        return None, "insufficient_evidence"
    sides = [[pair[i] for pair in units if pair[i] is not None] for i in range(2)]
    interval: Doc
    if w["rating"]:
        subject = [Fraction(x) for x in sides[1] if x is not None]
        effects = [
            b - a for a, b in zip(sides[0], subject, strict=True) if a is not None
        ]

        def bound(values: list[Fraction], lower: int) -> Any:
            return hoeffding_interval(
                values,
                lower_bound=Decimal(lower),
                upper_bound=Decimal(1),
                alpha=Decimal(str(design["alpha"])),
                comparisons=design["family"],
            )

        delta = bound(effects, -1)
        level = bound(subject, 0)
        interval = {
            "delta": [str(delta.lower), str(delta.upper)],
            "subject": [str(level.lower), str(level.upper)],
        }

        def wide(i: Any) -> bool:
            return Fraction(i.upper) - Fraction(i.lower) > Fraction(
                str(p["maximum_width"])
            )

        gates = [
            GateDecision(
                "insufficient_evidence"
                if wide(delta)
                else decide_effect(
                    delta,
                    direction=w["direction"],
                    margin=Decimal(str(p["margin"])),
                    minimum_units=p["minimum_units"],
                )
            )
        ]
        if p["subject_bound"] is not None:
            gates.append(
                GateDecision(
                    "insufficient_evidence"
                    if wide(level)
                    else decide_subject_bound(
                        level,
                        direction=w["direction"],
                        bound=Decimal(str(p["subject_bound"])),
                        minimum_units=p["minimum_units"],
                    )
                )
            )
        return interval, combine_decisions(gates)
    stats = paired_exact_match_statistics(
        [int(x) for x in sides[0] if x is not None],
        [int(x) for x in sides[1] if x is not None],
    )
    ci = stats.effect_size_confidence_interval
    lo, hi = ci.lower_pp / 100, ci.upper_pp / 100
    interval = {"delta": [lo, hi], "mcnemar_p": stats.mcnemar_exact_two_sided_p_value}
    if len(units) < p["minimum_units"] or hi - lo > p["maximum_width"]:
        return interval, "insufficient_evidence"
    return interval, "pass" if lo >= -p["margin"] else "regression" if hi < -p[
        "margin"
    ] else "insufficient_evidence"


def profile(plan: Doc, w: Doc, records: Doc) -> Doc:
    v2 = plan.get("format") == PLAN_V2
    hosted = {side for side in SIDES if plan[side]["provider"] == "hosted_chat"}
    design = forecast(w, plan["family"], plan["alpha"])
    counts = {
        side: Counter(
            dict.fromkeys(
                (
                    "planned",
                    "attempted",
                    "attempts",
                    "completed",
                    "graded",
                    "missing",
                    "infrastructure_failures",
                    "successful",
                    "turns",
                    "trials",
                    "graded_trials",
                    "input_tokens",
                    "output_tokens",
                    "latency_ms",
                ),
                0,
            )
        )
        for side in SIDES
    }
    variants = []
    scenarios = []
    pairs: list[Pair] = []
    grouped: dict[str, list[Pair]] = defaultdict(list)
    critical = []
    pending = []
    critical_regressions = []
    unresolved = []
    disputed = []
    rated = bool(w["rating"])
    machine = rated and "machine_panel" in plan
    best = int(w["direction"] == "higher")
    for scenario in w["scenarios"]:
        local: list[Pair] = []
        for v in scenario["variants"]:
            slot = "/".join((w["id"], scenario["id"], v["id"]))
            entry: Doc = {
                "id": slot,
                "critical": scenario["critical"],
                "unit": scenario["unit"],
            }
            values = []
            for side in SIDES:
                score, detail = _observe(
                    w,
                    v,
                    slot,
                    side,
                    records,
                    plan["runner"],
                    exact=v2,
                    machine=machine,
                    hosted=side in hosted,
                )
                entry[side] = detail
                row = records[side][slot]
                c = counts[side]
                c.update(
                    planned=1,
                    attempted=1,
                    attempts=row["attempts"],
                    completed=int(row["answer"] is not None),
                    graded=int(score is not None),
                    missing=int(score is None),
                    infrastructure_failures=int(
                        detail["status"] in ("infrastructure", "timeout", "cancelled")
                    ),
                    successful=int(score == best),
                    turns=len(row["events"]),
                    trials=detail["trials"],
                    graded_trials=detail["graded_trials"],
                    trial_infrastructure_failures=detail[
                        "trial_infrastructure_failures"
                    ],
                    trial_attempts=detail["trial_attempts"],
                    input_tokens=detail["input_tokens"] or 0,
                    output_tokens=detail["output_tokens"] or 0,
                    latency_ms=detail["elapsed_ms"],
                )
                if side in hosted:
                    c.update({k: detail[k] for k in SERVICE_TURNS})
                if not machine:
                    c.update(
                        judge_input_tokens=detail["judge_usage"]["input_tokens"],
                        judge_output_tokens=detail["judge_usage"]["output_tokens"],
                        judge_latency_ms=detail["judge_usage"]["elapsed_ms"],
                    )
                values.append(score)
            a, b = values
            local.append((a, b))
            pairs.append((a, b))
            if None in values:
                unresolved.append(slot)
            failed = entry["subject"]["mechanical"] == 0 or (
                b is not None and b != best
            )
            if failed and scenario["critical"]:
                critical.append(slot)
                if a is not None and b is not None and ((a > b) if best else (a < b)):
                    critical_regressions.append(slot)
            elif scenario["critical"] and b is None:
                pending.append(slot)
            if any(entry[s]["disputed"] for s in SIDES):
                disputed.append(slot)
            variants.append(entry)
        scenario_pair = (
            _combine([p[0] for p in local], rated),
            _combine([p[1] for p in local], rated),
        )
        scenarios.append(scenario_pair)
        grouped[scenario["unit"]].append(scenario_pair)
    units = [
        (_combine([p[0] for p in g], rated), _combine([p[1] for p in g], rated))
        for g in grouped.values()
    ]
    interval, decision = _statistical(w, design, units)
    policy = w["policy"]
    if policy["role"] == "must_pass":
        decision = (
            "regression"
            if any(b is not None and b != best for a, b in pairs)
            or any(v["subject"]["mechanical"] == 0 for v in variants)
            else "pass"
        )
    if policy["role"] == "descriptive":
        decision = "insufficient_evidence" if v2 and pending else "descriptive"
    elif unresolved and decision != "regression":
        decision = "insufficient_evidence"
    if critical:
        decision = "regression"
    rates = {
        side: fmean(float(x) for p in units if (x := p[i]) is not None)
        if all(p[i] is not None for p in units)
        else None
        for i, side in enumerate(SIDES)
    }
    usage: Doc = {}
    for side, totals in counts.items():
        row_counts: Doc = dict(totals) if machine or side in hosted else totals
        if side in hosted and not totals["service_reported_turns"]:
            row_counts.update(input_tokens=None, output_tokens=None)
        if machine:
            row_counts.update(
                judge_input_tokens=None, judge_output_tokens=None, judge_latency_ms=None
            )
        usage[side] = row_counts
    return {
        **design,
        "meaning": w["meaning"],
        "aggregation": w["aggregation"],
        "counts": usage,
        "scores": rates,
        "variant_results": paired_summary(pairs, w["direction"]),
        "scenario_results": paired_summary(scenarios, w["direction"]),
        "unit_results": paired_summary(units, w["direction"]),
        "interval": interval,
        "critical_failures": critical,
        **({"pending_critical": pending} if v2 else {}),
        "critical_regressions": critical_regressions,
        "matched_ids": [
            r["id"] for r in variants if all(r[s]["score"] is not None for s in SIDES)
        ],
        "reuse": "unresolved" if unresolved else "frozen_rules_or_thresholds",
        "missing_policy": "complete_pairs_required",
        "unresolved": unresolved,
        "disputed": disputed,
        "exclusions": [],
        "policy_result": decision,
        "variants": variants,
        "coverage_met": (len(pairs) - len(unresolved)) / len(pairs)
        >= policy["coverage"],
        "rating": w["rating"],
        "reference_validation": "not_established" if rated else None,
    }


def analyze(plan: Doc, records: Doc) -> Doc:
    profiles = [profile(plan, w, records) for w in plan["workflows"]]
    required = [
        GateDecision(w["policy_result"])
        for w in profiles
        if w["policy_result"] != "descriptive"
    ]
    return {
        "format": "invarlock/workflow-profile-v2"
        if plan["format"] == PLAN_V2
        else "invarlock/workflow-profile-v1",
        "run_id": plan["run_id"],
        **({"machine_panel": plan["machine_panel"]} if "machine_panel" in plan else {}),
        "workflows": profiles,
        "policy_result": combine_decisions(required),
        "owner_decision": None,
        "billed_cost": None,
        "synthetic": any(
            plan[k] and plan[k]["provider"] == "synthetic" for k in (*SIDES, "judge")
        )
        or plan["runner"] == "synthetic",
    }
