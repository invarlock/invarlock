"""Describe checked software behavior separately from the submitted answer."""

from collections import Counter
from collections.abc import Iterable

from . import projects
from .contracts import Doc
from .sessions import parse


def _transitions(
    rows: Iterable[tuple[object, object, object]],
) -> dict[str, int] | None:
    counts = {"fixed": 0, "still_failing": 0, "preserved": 0, "regressed": 0}
    for old, new, target in rows:
        if old == target:
            key = "preserved" if new == target else "regressed"
        else:
            key = "fixed" if new == target else "still_failing"
        counts[key] += 1
    return counts if any(counts.values()) else None


def function_repair(rule: Doc, answer: str | None, check: Doc) -> Doc | None:
    """Only compare checked edits. Unchanged functions reuse their before rows."""
    if rule["kind"] != "repair":
        return None
    record = check["observation"]
    before, after = record["before"], record["after"]
    expected = [y for _, y in rule["tests"]]
    if answer is None or not after:
        submission = "missing" if answer is None else "invalid"
    elif record["starting"] == record["resulting"]:
        submission = (
            "no_change" if parse(answer)["source"] is None else "identical_edit"
        )
    else:
        submission = "edit"

    def stage(rows: list[Doc], status: str = "not_scheduled") -> Doc:
        counts = Counter(r["status"] for r in rows)
        n = counts["observed"]
        failed = None
        if rows:
            status = "observed" if n == len(expected) else "incomplete"
            if n:
                failed = sum(
                    r["value"] != y
                    for r, y in zip(rows, expected, strict=True)
                    if r["status"] == "observed"
                )
        return {
            "status": status,
            "observed": n,
            "interrupted": counts["interrupted"],
            "invalid": counts["invalid"],
            "failed_checks": failed,
            "matches": failed == 0 if status == "observed" else None,
        }

    transitions = None
    if submission == "edit":
        transitions = _transitions(
            (a["value"], b["value"], y)
            for a, b, y in zip(before, after, expected, strict=True)
            if a["status"] == b["status"] == "observed"
        )
    return {
        "submission": submission,
        "retention": "per_test",
        "suite_size": len(expected),
        "before": stage(before),
        "after": stage([], "reused_before")
        if submission in ("no_change", "identical_edit")
        else stage(after),
        "paired_checks": sum(transitions.values()) if transitions else 0,
        "transitions": transitions,
        "reason_content_scored_by_checker": False,
    }


def _submission(suite: Doc, answer: str | None, checked: bool) -> str:
    if answer is None:
        return "missing"
    if not checked:
        return "unassessed"
    candidate, _ = projects.parse_submission(suite, answer)
    if candidate is None:
        return "invalid"
    edits = candidate["edits"]
    if not edits:
        return "no_change"
    if projects.tree(edits).items() <= suite["starting"].items():
        return "identical_edit"
    return "edit"


def project_repair(rule: Doc, answer: str | None, check: Doc) -> Doc | None:
    """Use only replayed runs, never free-form notes or a score as a proxy for one."""
    if rule["kind"] not in ("project", "assessment"):
        return None
    indexed = rule["kind"] == "project"
    suite = rule if indexed else rule.get("suite")
    if not suite or suite["task"] != "repair":
        return None
    observation = check["observation"]
    if indexed:
        retention = "per_test"
        runs = observation["runs"]
        expected = [t["expected"] for t in suite["tests"]]
    else:
        body = observation["body"]
        runs = body["details"]["runs"] if body["outcome"] == "checked" else []
        retention = "vector_digest" if runs else "unavailable"
        expected = suite["expected"]

    def stage(index: int) -> Doc:
        status = "not_scheduled" if runs else "unavailable"
        matches: bool | None = None
        failed: int | None = None
        if index < len(runs):
            status = runs[index]["status"]
            if status == "observed":
                outputs = runs[index]["outputs"]
                matches = outputs == expected
                if indexed:
                    failed = sum(x != y for x, y in zip(outputs, expected, strict=True))
        return {"status": status, "matches": matches, "failed_checks": failed}

    before, after = stage(0), stage(1)
    transitions = None
    if indexed and before["status"] == after["status"] == "observed":
        transitions = _transitions(
            zip(runs[0]["outputs"], runs[1]["outputs"], expected, strict=True)
        )
    return {
        "submission": _submission(suite, answer, bool(runs)),
        "retention": retention,
        "suite_size": len(expected) if indexed else suite["count"],
        "before": before,
        "after": after,
        "paired_checks": sum(transitions.values()) if transitions else None,
        "transitions": transitions,
        "reason_content_scored_by_checker": False,
    }


def defect(rule: Doc, answer: str | None, observation: Doc) -> Doc:
    """Separate the reported fault from the evidence for its chosen input."""
    claim = "missing_answer" if answer is None else "invalid_submission"
    example = None
    # Replay already checked the submission and its binding. Only valid
    # function answers have an after vector, including interrupted checks.
    if answer is not None and observation["after"]:
        value = parse(answer)
        claim = "fault" if value["fault"] else "clear"
        example = value["example"]
    evidence = None if example is None else "untested"
    observed = mismatches = 0
    for (x, expected), item in zip(rule["tests"], observation["before"], strict=True):
        if item["status"] != "observed":
            if x == example:
                evidence = "unobserved"
            continue
        observed += 1
        differs = item["value"] != expected
        mismatches += int(differs)
        if x == example:
            evidence = "differs_from_expected" if differs else "matches_expected"
    return {
        "declared_faulty": rule["faulty"],
        "claim": claim,
        "example": evidence,
        "planned_inputs": len(rule["tests"]),
        "observed_inputs": observed,
        "missing_inputs": len(rule["tests"]) - observed,
        "observed_mismatches": mismatches if observed else None,
        "reason_content_scored_by_checker": False,
    }
