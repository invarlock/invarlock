"""Summarize pull request workflow times, including queueing and retries."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from math import ceil
from pathlib import Path
from statistics import median

# These run on every pull request into staging. Include any additional workflows
# actually dispatched, such as path-dependent evaluator SDK checks.
EXPECTED = {
    "CI",
    "Container Front Door",
    "Documentation CI",
    "CodeQL Security Analysis",
    "repo-hygiene",
    "pre-commit",
    "Supply Chain PR Scan",
}
WINDOW = 100
TARGET = 180
LIMIT = 300
RECENT = 20


def _p95(seconds: list[int]) -> int:
    return sorted(seconds)[ceil(0.95 * len(seconds)) - 1]


def _timing_row(label: str, seconds: list[int]) -> str:
    within = sum(d <= TARGET for d in seconds)
    over = sum(d > LIMIT for d in seconds)
    return (
        f"| {label} | {median(seconds):g}s | {_p95(seconds)}s | {max(seconds)}s "
        f"| {within} | {over} |"
    )


def _finisher(group: list[dict], end: str) -> str:
    names = {r["name"] for r in group if r["updated_at"] == end}
    if len(names) > 1:
        return "Tied finish"
    # Keep arbitrary workflow names out of the Markdown summary.
    name = names.pop()
    return name if name in EXPECTED or name == "Evaluator SDK capture" else "Other"


def _recent_summary(seconds: list[int], late: Counter[str]) -> list[str]:
    if len(seconds) < RECENT:
        return []
    lines = [
        "",
        "### Recent successful heads",
        "",
        "| Window | Median | p95 | Longest | Within 3 min | Over 5 min |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        _timing_row(f"Latest {RECENT}", seconds[:RECENT]),
    ]
    if len(seconds) >= 2 * RECENT:
        lines.append(_timing_row(f"Previous {RECENT}", seconds[RECENT : 2 * RECENT]))
    if late:
        counts = ", ".join(f"{name} ({late[name]})" for name in sorted(late))
        lines.extend(
            [
                "",
                f"**Finished last on runs over 3 minutes** ({late.total()} of the latest {RECENT})",
                "",
                counts,
            ]
        )
    return lines


def summarize(runs: list[dict], repository_url: str) -> str:
    """Use one observation per head and ignore duplicated pages of the API."""
    latest = {}
    for run in sorted(runs, key=lambda r: (r["run_attempt"], r["updated_at"])):
        latest[int(run["id"])] = run
    by_head = defaultdict(list)
    for run in sorted(latest.values(), key=lambda r: r["created_at"], reverse=True):
        by_head[run["head_sha"]].append(run)
    outcomes = Counter()
    durations = []
    recent_late: Counter[str] = Counter()
    breaches = []
    retried = 0
    for group in by_head.values():
        if len(durations) == WINDOW:
            break
        # Release PRs also dispatch the main guard on title and readiness edits.
        # Those edits are independent of the time taken to validate a revision.
        names = {r["name"] for r in group}
        if "Main branch guard" in names:
            outcomes["main"] += 1
            continue
        if any(r["status"] != "completed" for r in group):
            outcomes["pending"] += 1
            continue
        if any(r["conclusion"] == "cancelled" for r in group):
            outcomes["cancelled"] += 1
            continue
        if any(r["conclusion"] != "success" for r in group):
            outcomes["failed"] += 1
            continue
        if EXPECTED - names:
            outcomes["incomplete"] += 1
            continue
        first = min(r["created_at"] for r in group)
        last = max(group, key=lambda r: r["updated_at"])
        elapsed = datetime.fromisoformat(last["updated_at"]) - datetime.fromisoformat(
            first
        )
        if elapsed.total_seconds() < 0:
            raise ValueError("Workflow ended before it started")
        seconds = ceil(elapsed.total_seconds())
        if len(durations) < RECENT and seconds > TARGET:
            recent_late[_finisher(group, last["updated_at"])] += 1
        durations.append(seconds)
        retried += any(r["run_attempt"] > 1 for r in group)
        if seconds > LIMIT:
            run_id = int(last["id"])
            breaches.append(
                f"- [{run_id}]({repository_url}/actions/runs/{run_id}) · {seconds}s"
            )

    lines = [
        "## Pull request feedback time",
        "",
        f"Latest {sum(outcomes.values()) + len(durations)} distinct PR heads. "
        "Elapsed time runs from the first workflow creation to the final update, including retries.",
        "",
        f"**{len(durations)} successful** ({retried} retried), "
        f"{outcomes['pending']} pending, {outcomes['cancelled']} cancelled, "
        f"{outcomes['failed']} unsuccessful, {outcomes['incomplete']} missing workflows "
        f"and {outcomes['main']} main-branch heads excluded.",
    ]
    if durations:
        p95 = _p95(durations)
        lines.extend(
            [
                "",
                "| Successful heads | Median | p95 | Longest | Within 3 min | Over 5 min |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
                _timing_row(str(len(durations)), durations),
            ]
        )
        if p95 > TARGET:
            print(
                f"::warning::PR feedback p95 reached {p95}s (target {TARGET}s).",
                file=sys.stderr,
            )
            lines.extend(["", "**The 3-minute p95 target was exceeded.**"])
        lines.extend(_recent_summary(durations, recent_late))
        if breaches:
            print(
                f"::warning::PR feedback exceeded {LIMIT}s on {len(breaches)} of {len(durations)} successful heads. Longest {max(durations)}s.",
                file=sys.stderr,
            )
            lines.extend(["", "### Over 5 minutes by last workflow", "", *breaches])
    if len(durations) < WINDOW:
        lines.extend(
            [
                "",
                "Fewer than 100 complete successes. Treat these timings as preliminary.",
            ]
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-url", required=True)
    parser.add_argument("pages", type=Path, nargs="+")
    args = parser.parse_args(argv)
    runs = [run for page in args.pages for run in json.loads(page.read_text())]
    print(summarize(runs, args.repository_url))


if __name__ == "__main__":
    main()
