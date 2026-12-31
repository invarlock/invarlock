"""Compare two verified schedules for one deployment without exposing responses."""

from collections import Counter

from .contracts import SIDES, Doc, cases, encode, require

type Panel = tuple[Doc, Doc, Doc]

_TURN_FIELDS = (
    "inputs",
    "tokens",
    "stop_ids",
    "text",
    "finishes",
    "output_lengths",
    "effects",
)
_SESSION_FIELDS = ("answers", "states", "statuses", "mechanical", "scores")
_MISSING = ("inputs", "tokens", "stop_ids", "mechanical", "scores", "outcomes")


def _index(panel: Panel, role: str) -> dict[str, tuple[Doc, Doc]]:
    profile, plan, records = panel
    require(profile["verified"] is True, "unverified schedule")
    rows = records[role]
    grades: dict[str, Doc] = {}
    for workflow in profile["workflows"]:
        for variant in workflow["variants"]:
            key = variant["id"]
            require(key not in grades, "duplicate schedule grade")
            grades[key] = variant[role]
    planned = [key for key, *_ in cases(plan)]
    require(
        len(planned) == len(rows)
        and set(planned) == grades.keys() == rows.keys()
        and all(row["id"] == key for key, row in rows.items()),
        "schedule records differ from inventory",
    )
    return {key: (rows[key], grades[key]) for key in planned}


def _turn(left: Doc, right: Doc) -> Counter[str]:
    a, b = left["reply"], right["reply"]
    x, y = a.get("tokens") or {}, b.get("tokens") or {}
    inputs = (
        (left.get("history"), right.get("history")),
        (a.get("rendered"), b.get("rendered")),
        (a.get("input_tokens"), b.get("input_tokens")),
    )
    missing_input = any(None in pair for pair in inputs)
    changed_input = any(i != j for i, j in inputs if None not in (i, j))
    missing_tokens = x.get("sha256") is None or y.get("sha256") is None
    missing_stop = any(
        "stop_id" not in tokens
        or (tokens["stop_id"] is None and reply["finish"] != "length")
        for tokens, reply in ((x, a), (y, b))
    )
    return Counter(
        matched_turns=1,
        comparable_turns=int(not missing_input and not changed_input),
        missing_inputs=int(missing_input),
        changed_inputs=int(changed_input),
        missing_tokens=int(missing_tokens),
        changed_tokens=int(not missing_tokens and x["sha256"] != y["sha256"]),
        missing_stop_ids=int(missing_stop),
        changed_stop_ids=int(not missing_stop and x["stop_id"] != y["stop_id"]),
        changed_widths=int(bool(x and y) and x["width"] != y["width"]),
        changed_cohorts=int(bool(x and y) and x["cohort"] != y["cohort"]),
        changed_text=int(a["text"] != b["text"]),
        changed_finishes=int(a["finish"] != b["finish"]),
        changed_output_lengths=int(a["output_tokens"] != b["output_tokens"]),
        changed_effects=int(
            any(
                encode(left.get(k)) != encode(right.get(k))
                for k in ("effect", "witness")
            )
        ),
    )


def _outcome(left: Doc, right: Doc, a: Doc, b: Doc) -> Counter[str]:
    counts = Counter(
        changed_answers=int(left["answer"] != right["answer"]),
        changed_states=int(
            any(encode(left[k]) != encode(right[k]) for k in ("state", "writes"))
        ),
        changed_statuses=int(
            a["status"] != b["status"]
            or left["invalid"] != right["invalid"]
            or left["stop"] != right["stop"]
        ),
        missing_outcomes=int(
            any(
                not row["events"]
                or row["stop"] in ("cancelled", "timeout", "context", "infrastructure")
                for row in (left, right)
            )
        ),
    )
    for name, key in (("mechanical", "mechanical"), ("scores", "score")):
        if key == "score" and ("score_exact" in a or "score_exact" in b):
            key = "score_exact"
        missing = a.get(key) is None or b.get(key) is None
        counts[f"missing_{name}"] = int(missing)
        counts[f"changed_{name}"] = int(not missing and a[key] != b[key])
    return counts


def compare_role(reference: Panel, candidate: Panel, role: str) -> Doc:
    """Use verify_records results after checking cross-plan compatibility.

    Matched turns share a case and zero-based index. Comparable turns also
    have identical histories and rendered inputs. Differences after divergence
    remain visible but do not establish schedule sensitivity on identical input.
    Width and cohort are scheduling observations, never output differences.
    """
    require(role in SIDES, "unknown schedule role")
    before, after = _index(reference, role), _index(candidate, role)
    require(before and before.keys() == after.keys(), "schedule case sets differ")
    totals: Counter[str] = Counter(
        sessions=len(before),
        matched_turns=0,
        comparable_turns=0,
        changed_widths=0,
        changed_cohorts=0,
    )
    for field in (*_TURN_FIELDS, *_SESSION_FIELDS):
        totals[f"changed_{field}"] = 0
    for field in _MISSING:
        totals[f"missing_{field}"] = 0
    differences = []
    for key in sorted(before):
        left, a = before[key]
        right, b = after[key]
        counts = _outcome(left, right, a, b)
        first = None
        for i, (u, v) in enumerate(zip(left["events"], right["events"], strict=False)):
            require(u["turn"] == v["turn"] == i, "misordered schedule turns")
            turn = _turn(u, v)
            if first is None and any(turn[f"changed_{f}"] for f in _TURN_FIELDS):
                first = i
            counts.update(turn)
        changes = [
            f for f in (*_TURN_FIELDS, *_SESSION_FIELDS) if counts[f"changed_{f}"]
        ]
        missing = [f for f in _MISSING if counts[f"missing_{f}"]]
        tail = len(left["events"]) - len(right["events"])
        counts["reference_only_turns"] = max(tail, 0)
        counts["candidate_only_turns"] = max(-tail, 0)
        if tail:
            changes.append("turns")
            missing.append("turns")
            if first is None:
                first = counts["matched_turns"]
        changed = bool(changes)
        incomplete = bool(missing or counts["changed_inputs"])
        totals.update(counts)
        totals.update(
            changed_sessions=int(changed), incomplete_sessions=int(incomplete)
        )
        if changed or incomplete:
            differences.append(
                {
                    "id": key,
                    "first_divergence": first,
                    "changes": changes,
                    "missing": missing,
                    "reference_only_turns": counts["reference_only_turns"],
                    "candidate_only_turns": counts["candidate_only_turns"],
                }
            )
    return {
        **totals,
        "changed": bool(totals["changed_sessions"]),
        "incomplete": bool(totals["incomplete_sessions"]),
        "differences": differences,
    }
