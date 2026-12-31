"""Check a recorded schedule for a fresh preflight. Never launches inference."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from heapq import nlargest
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from invarlock.captured_contracts import json_object, read_file
from invarlock.engine import workflows
from invarlock.workflows.contracts import (
    cases,
    digest,
    effective_batch_size,
    encode,
    read,
    require,
)
from invarlock.workflows.opening_capacity import opening_capacity


class Sample(NamedTuple):
    """Independent operator inputs. Only the named review is signed."""

    review: str
    role: str
    device: str
    peak_bytes: int
    wall_seconds: float
    source: str = "illustration"
    guard_stopped: bool | None = None
    extra_peak_bytes: int | None = None


def _reservations(plan, records, role):
    """Signed opening demand and a conservative bound on later tool turns."""
    model = plan[role]
    cap = model["batch_size"]
    inputs, extended = [], []
    for key, _, _, variant in cases(plan):
        events = records[role][key]["events"]
        if not events:
            return None
        count = events[0]["reply"]["input_tokens"]
        cost = count + model["output"]
        if count <= 0 or cost > model["context"]:
            return None
        inputs.append(count)
        extended.append(model["context"] if any(variant["tools"].values()) else cost)
    frame = effective_batch_size(model, plan["limits"])
    full = len(inputs) >= cap
    return {
        "frame_cap": frame,
        "active_token_limit": model["batch_tokens"],
        **opening_capacity(inputs, model, frame),
        "worst_opening_tokens": sum(nlargest(cap, inputs)) + cap * model["output"]
        if full
        else None,
        "any_turn_upper_bound": sum(nlargest(cap, extended)) if full else None,
    }


def _finals(profile, records, role):
    stops = Counter(r["stop"] for r in records[role].values())
    nonblank = sum(bool((r["answer"] or "").strip()) for r in records[role].values())
    # An empty response can be exactly what a state rule requires.
    final = bool(nonblank) or any(
        v[role]["mechanical"] == 1 for w in profile["workflows"] for v in w["variants"]
    )
    return dict(stops), nonblank, final


def compare(
    requirements, runs, *, role, before, candidate, device, samples, minimum_free_bytes
):
    """Consider only the named higher cap on the same signed workload.

    Supply two independently retained Samples in before/candidate order.
    The result can justify a fresh preflight, never execution or acceptance.
    """
    q = workflows.qualify_schedules(requirements, runs)
    require(q["verified"] is True and role in q["roles"], "missing qualified role")
    selected = q["roles"][role]
    runtime, checks = selected["runtime"], selected["comparisons"]
    require(
        device == runtime["device"]
        and type(minimum_free_bytes) is int
        and minimum_free_bytes > 0
        and before in q["reviews"]
        and candidate in checks
        and checks[candidate]["kind"] == "batch",
        "unexpected device or candidate",
    )
    serial = checks[candidate]["against"]
    a, b = (selected["runs"][key] for key in (before, candidate))
    require(
        selected["runs"][serial]["cap"] == 1
        and (
            before == serial
            or (
                checks[before]["kind"] == "batch"
                and checks[before]["against"] == serial
            )
        )
        and a["cap"] < b["cap"],
        "distinct increasing caps with a shared serial control required",
    )
    first, second = samples
    for name, row in ((before, first), (candidate, second)):
        require(
            isinstance(row, Sample)
            and row.source in ("operator", "illustration")
            and (row.guard_stopped is None or type(row.guard_stopped) is bool)
            and (
                row.extra_peak_bytes is None
                or (
                    type(row.extra_peak_bytes) is int
                    and 0 < row.extra_peak_bytes <= runtime["memory"]
                )
            )
            and row.review == q["reviews"][name]["review"]
            and row.role == role
            and row.device == device
            and type(row.peak_bytes) is int
            and 0 < row.peak_bytes <= runtime["memory"]
            and type(row.wall_seconds) in (int, float)
            and 0 < row.wall_seconds < 2**63
            and isfinite(row.wall_seconds),
            "unmatched observation",
        )
    policy = read(requirements, 256 * 1024)
    require(q["requirements"] == digest(policy), "changed schedule requirements")

    def replay(name, sample):
        approved = next(r for r in policy["runs"] if r["name"] == name)
        with TemporaryDirectory() as tmp:
            # The OS may provide a symlinked temporary root. Resolve only the
            # private directory we created, never an operator-supplied path.
            trust = Path(tmp).resolve(strict=True) / "trust.json"
            trust.write_bytes(encode(approved["trust"]))
            panel = workflows.verify_records(
                runs[name], trust, include_checkpoint_times=sample.source == "operator"
            )
        require(panel[0]["review"] == sample.review, "changed schedule review")
        # One session cannot outlast the stage. At most cap sessions overlap.
        durations = [
            v[role]["elapsed_ms"] for w in panel[0]["workflows"] for v in w["variants"]
        ]
        floor_ms = max(max(durations), sum(durations) // panel[1][role]["batch_size"])
        require(
            sample.source != "operator" or sample.wall_seconds >= floor_ms / 1000,
            "stage shorter than session durations allow at this cap",
        )
        if sample.source == "operator":
            clocks = [r["checkpoint_times"] for r in panel[2][role].values()]
            span_ns = max(c["ended_ns"] for c in clocks) - min(
                c["started_ns"] for c in clocks
            )
            require(
                sample.wall_seconds >= (span_ns // 1_000_000) / 1000,
                "stage shorter than the signed checkpoint span",
            )
        return panel

    if first.source == "operator":
        replay(before, first)
    profile, plan, records = replay(candidate, second)
    stops, nonblank, final = _finals(profile, records, role)
    widths = Counter(
        event["reply"].get("tokens", {}).get("width")
        for row in records[role].values()
        for event in row["events"]
    )
    reached = a["peak"] == a["cap"] and b["peak"] == b["cap"]
    sampled = max(first.peak_bytes, second.peak_bytes)
    peak = max(sampled, first.extra_peak_bytes or 0, second.extra_peak_bytes or 0)
    free = runtime["memory"] - peak
    gain = (
        second.wall_seconds < first.wall_seconds if q["result"] == "qualified" else None
    )
    simulated = profile["synthetic"] or (first.source, second.source) != (
        "operator",
        "operator",
    )
    guard = (first.guard_stopped, second.guard_stopped)
    reasons = [
        key
        for key, blocked in (
            ("illustration", simulated),
            ("schedule_" + q["result"], gain is None),
            ("cap_not_reached", not reached),
            ("not_faster", gain is False),
            ("no_final", not final),
            ("memory_floor", free < minimum_free_bytes),
            ("guard_stopped", True in guard),
            ("guard_unknown", None in guard),
        )
        if blocked
    ]
    return {
        "schedule": q["result"],
        "requirements": q["requirements"],
        "before": first._asdict(),
        "candidate": second._asdict(),
        "sessions_per_arm": b["sessions"],
        "synthetic": simulated,
        "before_cap": a["cap"],
        "requested": b["cap"],
        "observed_peak": b["peak"],
        "turns_at_cap": widths[b["cap"]],
        "turns_with_width": widths.total() - widths[None],
        "turns_without_width": widths[None],
        "both_caps_reached": reached,
        "reservations": _reservations(plan, records, role),
        "measured_gain": gain,
        "sampled_free_bytes": runtime["memory"] - sampled,
        "least_observed_free_bytes": free,
        "before_peak": a["peak"],
        "candidate_stops": stops,
        "nonblank_finals": nonblank,
        "minimum_free_bytes": minimum_free_bytes,
        "memory_floor_met": free >= minimum_free_bytes,
        "withheld": reasons,
        "candidate_for_preflight": None if reasons else second.review,
    }


def recommend(requirements, runs, observations, expected_sha256):
    """Reverify the schedules. Pin operator observations outside their packages."""
    raw = read_file(observations, 16384)
    require(sha256(raw).hexdigest() == expected_sha256, "unmatched observations")
    data = json_object(raw, "observations", canonical=False)
    require(
        set(data)
        == {"before", "candidate", "device", "role", "minimum_free_bytes", "samples"}
        and isinstance(data["samples"], list)
        and len(data["samples"]) == 2,
        "invalid observation inputs",
    )
    data["samples"] = [Sample(**row) for row in data["samples"]]
    return {
        **compare(requirements, runs, **data),
        "observations_sha256": expected_sha256,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("requirements", type=Path, help="Recipient schedule requirements")
    p.add_argument(
        "observations",
        type=Path,
        help="Two independent observations and comparison settings",
    )
    p.add_argument("expected_sha256", help="Independent digest of the operator file")
    p.add_argument(
        "--workflow-run",
        action="append",
        required=True,
        metavar="NAME=EVIDENCE",
        help="Repeat for every approved schedule",
    )
    p.add_argument("--json", action="store_true", help="Print the diagnostic as JSON")
    args = p.parse_args(argv)
    try:
        paths = {}
        for item in args.workflow_run:
            name, _, value = item.partition("=")
            require(
                name and value.strip() and name not in paths, "invalid schedule path"
            )
            paths[name] = Path(value)
        result = recommend(
            args.requirements, paths, args.observations, args.expected_sha256
        )
    except (OSError, ValueError, LookupError, TypeError, ArithmeticError, RuntimeError):
        error = (
            "Check the schedule requirements, evidence and independent observations."
        )
        print(
            json.dumps({"error": error, "candidate_for_preflight": None})
            if args.json
            else error
        )
        return 4
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(
            f"Schedule {result['schedule']}. Candidate peak {result['observed_peak']} of {result['requested']}."
        )
        print(
            f"{result['turns_at_cap']} of {result['turns_with_width']} recorded turn admissions "
            f"reached the cap. {result['turns_without_width']} lacked a width."
        )
        if bounds := result["reservations"]:
            print(
                f"Opening upper bound {bounds['max_opening_concurrency']} with "
                f"{result['sessions_per_arm']} sessions, a frame limit of {bounds['frame_cap']} "
                f"and a budget of {bounds['active_token_limit']} tokens."
            )
        if result["withheld"]:
            labels = {
                "illustration": "illustrative inputs",
                "schedule_changed": "changed outputs",
                "schedule_insufficient_evidence": "incomplete control coverage",
                "cap_not_reached": "requested peak not reached",
                "not_faster": "no elapsed time improvement",
                "no_final": "no nonblank or mechanically valid final answer",
                "memory_floor": "insufficient free memory",
                "guard_stopped": "monitor stopped the run",
                "guard_unknown": "missing monitor status",
            }
            print(
                "No recommendation ("
                + ", ".join(labels[k] for k in result["withheld"])
                + ")."
            )
        else:
            print(
                "Recheck the recorded candidate in a fresh preflight before any authorized run."
            )
    return int(bool(result["withheld"]))


if __name__ == "__main__":
    raise SystemExit(main())
