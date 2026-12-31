"""Compare verified synthetic or offline vLLM controls. No inference or acceptance."""

import argparse
import json
import math
from collections import Counter
from copy import deepcopy
from pathlib import Path

from invarlock.engine import workflows
from invarlock.evidence_pack_json import parse_json_bytes
from invarlock.workflows.contracts import digest
from invarlock.workflows.ratings import at_endpoint
from invarlock.workflows.schedule_comparison import compare_role
from invarlock.workflows.schedule_facts import schedule_facts


def stages(profile):
    """Count verified session outcomes separately from judge trials."""
    result = {}
    for role in ("baseline", "subject"):
        provider = profile["deployments"][role]["provider"]
        if provider not in ("synthetic", "vllm_offline"):
            raise ValueError(
                f"{role} generation controls require synthetic or vllm_offline deployments"
            )
        rows = [v[role] for w in profile["workflows"] for v in w["variants"]]
        counts = [w["counts"][role] for w in profile["workflows"]]
        elapsed = sorted(r["elapsed_ms"] for r in rows)
        result[role] = {
            "sessions": len(rows),
            "final_answers": sum(c["completed"] for c in counts),
            "missing_finals": sum(c["planned"] - c["completed"] for c in counts),
            "graded": sum(c["graded"] for c in counts),
            "successful": sum(c["successful"] for c in counts),
            "infrastructure_failures": sum(
                c["infrastructure_failures"] for c in counts
            ),
            "input_tokens": sum(r["input_tokens"] for r in rows),
            "output_tokens": sum(r["output_tokens"] for r in rows),
            "attempts": sum(r["attempts"] for r in rows),
            "timeouts": sum(r["status"] == "timeout" for r in rows),
            "incomplete": sum(r["score"] is None for r in rows),
            "p50_session_ms": elapsed[math.ceil(0.50 * len(elapsed)) - 1],
            "p95_session_ms": elapsed[math.ceil(0.95 * len(elapsed)) - 1],
        }
    return result


def _outcome_counts(workflow, role, records):
    rows = workflow["variants"]
    counts = workflow["counts"][role]
    endpoint = int(workflow["direction"] == "higher")
    successes = {v["id"] for v in rows if at_endpoint(v[role], endpoint)}
    totals = {
        "planned": counts["planned"],
        "final": counts["completed"],
        "nonblank": sum(bool((records[v["id"]]["answer"] or "").strip()) for v in rows),
        "graded": counts["graded"],
        "successful": counts["successful"],
    }
    # A rounded score may look like an endpoint. Keep the exact verified count.
    return totals, successes if len(successes) == counts["successful"] else None


def _outcomes(left, right):
    """Compare successful variant IDs within each deployment across verified runs."""
    result = {"baseline": {}, "subject": {}}
    other = {w["id"]: w for w in right[0]["workflows"]}
    for workflow in left[0]["workflows"]:
        name = workflow["id"]
        for role, groups in result.items():
            first, a = _outcome_counts(workflow, role, left[2][role])
            second, b = _outcome_counts(other[name], role, right[2][role])
            groups[name] = {
                "first": first,
                "second": second,
                "shared_successful": None if a is None or b is None else len(a & b),
            }
    return result


def _json_identity(text):
    """Ignore object order, whitespace and escapes. Preserve number spellings."""
    if text is None:
        return None
    try:
        # Reject duplicates and nonfinite values before parsing losslessly.
        parse_json_bytes(text.encode(), label="answer")
        return digest(
            json.loads(
                text,
                parse_int=lambda raw: {"number": raw},
                parse_float=lambda raw: {"number": raw},
                object_pairs_hook=lambda pairs: {"object": dict(pairs)},
            )
        )
    except (ValueError, RecursionError):
        return None


def _case(v, side, records):
    slot, row = v["id"], v[side]
    answer = records[side][slot]["answer"]
    trials = []
    for rep, rating in enumerate(row.get("rating_values_exact", row["rating_values"])):
        vote = records["judge"][f"{slot}/{side}/{rep}"]
        events = vote.get("events")
        rendered = events[0]["reply"]["rendered"] if events else vote.get("reviewer")
        trials.append(
            {"input": rendered, "reply": digest(vote["answer"]), "rating": rating}
        )
    return {
        "answer": row["answer_sha256"] if answer is not None else None,
        "json": _json_identity(answer),
        "mechanical": row["mechanical"],
        "score": row.get("score_exact", row["score"]),
        "trials": trials,
    }


def summarize(evidence, trust):
    return _summarize(workflows.verify_records(evidence, trust))


def _summarize(panel):
    report, original, records = panel
    # Only order, run labels and physical admission controls may differ.
    plan = deepcopy(original)
    plan.pop("run_id")
    for role in ("baseline", "subject", "judge"):
        if plan[role] is None:
            continue
        for key in ("batch_size", "batch_tokens"):
            plan[role].pop(key)
    plan["workflows"].sort(key=lambda w: w["id"])
    for w in plan["workflows"]:
        w["scenarios"].sort(key=lambda s: s["id"])
        for s in w["scenarios"]:
            s["variants"].sort(key=lambda v: v["id"])
    identities = {
        f"{v['id']}/{side}": (v[side]["generation"], v[side]["status"])
        for w in report["workflows"]
        for v in w["variants"]
        for side in ("baseline", "subject")
    }
    return {
        "synthetic": report["synthetic"],
        "review": report["review"],
        "control": digest(
            [
                plan,
                {
                    k: {key: value for key, value in facts.items() if key != "model"}
                    for k, facts in report["providers"].items()
                    if facts
                },
            ]
        ),
        "observations": identities,
        "cases": {
            f"{v['id']}/{side}": _case(v, side, records)
            for w in report["workflows"]
            for v in w["variants"]
            for side in ("baseline", "subject")
        },
        "stages": stages(report),
    }


def _case_counts(a, b, key):
    first, second = a["observations"][key], b["observations"][key]
    x, y = a["cases"][key], b["cases"][key]
    counts = Counter(
        trace_changed=first[0] != second[0],
        status_changed=first[1] != second[1],
        missing_judge_inputs=0,
        matched_judge_inputs=0,
        changed_answer_judge_inputs=0,
        changed_rendering_judge_inputs=0,
    )
    for field in ("answer", "mechanical", "score"):
        missing = x[field] is None or y[field] is None
        counts[field + "_missing"] = missing
        counts[field + "_changed"] = not missing and x[field] != y[field]
    counts["json_equivalent"] = (
        counts["answer_changed"] and x["json"] is not None and x["json"] == y["json"]
    )
    counts["trace_changed_same_answer"] = (
        counts["trace_changed"]
        and not counts["answer_missing"]
        and not counts["answer_changed"]
    )
    # The control hash pins question, reference, rubric, judge and trial order.
    for left, right in zip(x["trials"], y["trials"], strict=True):
        if counts["answer_missing"]:
            counts["missing_judge_inputs"] += 1
            continue
        if counts["answer_changed"]:
            group = "changed_answer"
        elif left["input"] != right["input"]:
            group = "changed_rendering"
        else:
            group = "matched"
        missing = left["rating"] is None or right["rating"] is None
        counts[f"{group}_judge_inputs"] += 1
        counts[f"{group}_judge_reply_changes"] += left["reply"] != right["reply"]
        counts[f"{group}_rating_missing"] += missing
        counts[f"{group}_rating_changes"] += (
            not missing and left["rating"] != right["rating"]
        )
    return counts


def _diagnostics(a, b):
    groups = {"baseline": {}, "subject": {}}
    differences = {}
    for key in sorted(a["cases"]):
        workflow, _, _, role = key.split("/")
        counts = _case_counts(a, b, key)
        total = groups[role].setdefault(workflow, Counter(sessions=0))
        total.update(counts)
        total["sessions"] += 1
        changes = {k: v for k, v in counts.items() if v and k != "matched_judge_inputs"}
        if changes:
            differences[key] = changes
    return {
        "scope": "One retained observation per session per review. This comparison cannot establish repeatability or attribute differences to batching.",
        "by_role": groups,
        "differences": differences,
    }


def _token_controls(left, right, diagnostics, changed):
    # Use the same verified turn comparison as the schedule verifier. Physical
    # cohort changes and rating-only changes are diagnostics, not token drift.
    workers = set()
    controls = {}
    diagnostics["token_controls"] = controls
    fields = {"inputs", "tokens", "stop_ids", "output_lengths", "turns"}
    missing = []
    for role in ("baseline", "subject"):
        settings = left[1][role].get("settings") or {}
        if settings.get("token_evidence") != "sha256-v1":
            continue
        facts = [schedule_facts(panel, role) for panel in (left, right)]
        result = compare_role(left, right, role)
        counters = (
            "sessions matched_turns comparable_turns changed_widths changed_cohorts "
            "changed_inputs changed_tokens changed_stop_ids changed_output_lengths "
            "changed_text missing_inputs missing_tokens missing_stop_ids missing_outcomes"
        )
        controls[role] = {k: result[k] for k in counters.split()}
        controls[role].update(
            requested_caps=[panel[1][role]["batch_size"] for panel in (left, right)],
            observed_peaks=[run["peak"] for run in facts],
        )
        if all(run["worker_ids"] for run in facts):
            diagnostics["reused_worker"] = bool(diagnostics["reused_worker"])
        for run in facts:
            ids = run["worker_ids"]
            if not workers.isdisjoint(ids):
                diagnostics["reused_worker"] = True
            workers.update(ids)
        for delta in result["differences"]:
            key = f"{delta['id']}/{role}"
            if fields.intersection(delta["changes"]):
                changed.add(key)
                row = diagnostics["differences"].setdefault(key, {})
                row["token_trace_changed"] = True
            if "inputs" in delta["changes"] or (fields | {"outcomes"}).intersection(
                delta["missing"]
            ):
                missing.append(key)
    return sorted(missing)


def _changed_renderings(left, right):
    # Older records still bind rendered inputs. Compare only equal histories.
    # After an answer changes, later turns may legitimately diverge.
    changed = []
    for role in ("baseline", "subject"):
        for slot, row in left[2][role].items():
            other = right[2][role][slot]
            turns = zip(row["events"], other["events"], strict=False)
            if any(
                a["history"] == b["history"]
                and any(
                    a["reply"][k] != b["reply"][k] for k in ("rendered", "input_tokens")
                )
                for a, b in turns
            ):
                changed.append(f"{slot}/{role}")
    return sorted(changed)


def compare(first, trust, second, other_trust):
    left = workflows.verify_records(first, trust)
    right = workflows.verify_records(second, other_trust)
    a, b = _summarize(left), _summarize(right)
    if a["review"] == b["review"]:
        raise ValueError("repeat controls require distinct verified reviews")
    if (
        a["control"] != b["control"]
        or a["observations"].keys() != b["observations"].keys()
    ):
        raise ValueError("controls have different workloads, deployments or policies")
    incomplete = sum(r["incomplete"] for p in (a, b) for r in p["stages"].values())
    changed = {k for k, v in a["observations"].items() if b["observations"][k] != v}
    diagnostics = _diagnostics(a, b)
    diagnostics["reused_worker"] = None
    diagnostics["changed_renderings"] = _changed_renderings(left, right)
    missing = _token_controls(left, right, diagnostics, changed)
    return {
        "comparable": incomplete == 0
        and not missing
        and not diagnostics["changed_renderings"]
        and not diagnostics["reused_worker"],
        "incomplete_token_controls": missing,
        "incomplete": incomplete,
        "synthetic": a["synthetic"],
        "sessions": len(a["observations"]),
        "reviews": [a["review"], b["review"]],
        "outcomes": _outcomes(left, right),
        "stages": [a["stages"], b["stages"]],
        "diagnostics": diagnostics,
        "changed": sorted(changed),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "trust", "second", "other_trust"):
        parser.add_argument(name, type=Path)
    result = compare(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2))
    if result["changed"] or not result["comparable"]:
        raise SystemExit(1)
