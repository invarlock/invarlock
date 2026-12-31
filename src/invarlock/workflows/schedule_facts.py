"""Audit scheduling observations after signed workflow records have been replayed."""

from collections import defaultdict
from itertools import groupby
from typing import NamedTuple

from .contracts import (
    SIDES,
    Doc,
    cases,
    continuous,
    digest,
    effective_batch_size,
    require,
)


class _Admission(NamedTuple):
    ordinal: int
    identifier: str
    scope: str
    width: int
    cohort: str
    inputs: int


def _audit_worker(
    admissions: list[_Admission], model: Doc, *, gaps_possible: bool
) -> list[str]:
    """Return unique session IDs in first-admission order for a single worker."""
    admissions.sort(key=lambda a: a.ordinal)
    ordinals = {a.ordinal for a in admissions}
    require(len(ordinals) == len(admissions), "duplicate worker admission ordinal")
    if not gaps_possible:
        require(max(ordinals) == len(ordinals) - 1, "missing worker admission ordinal")

    members: dict[str, set[str]] = defaultdict(set)
    widths: dict[str, int] = {}
    for a in admissions:
        members[a.cohort].add(a.scope)
        require(
            widths.setdefault(a.cohort, a.width) == a.width, "inconsistent cohort width"
        )
    if not gaps_possible:
        scopes = {a.scope for a in admissions}
        for cohort, width in widths.items():
            require(width <= len(scopes), "cohort exceeds worker session count")
            if width == len(scopes):
                require(digest(sorted(scopes)) == cohort, "full worker cohort differs")
                members[cohort] = scopes

    # A cohort is the active set after a group of admissions, including
    # requests that survived earlier steps. Equal digests need not identify
    # one tick. A later turn can enter exactly the same group of peers.
    previous: set[str] | None = set()
    last_width = 0
    latest: dict[str, int] = {}
    for cohort, group in groupby(admissions, key=lambda a: a.cohort):
        width = widths[cohort]
        prompt_budget = model["batch_tokens"] - width * model["output"]
        # A repeated scope means a later tick. By that point the first
        # admission group with this digest must already have been formed.
        arrivals: set[str] = set()
        block = list(group)
        for item in block:
            if item.scope in arrivals:
                break
            arrivals.add(item.scope)
        known = members[cohort]
        require(len(known) <= width, "too many scopes for admission cohort")
        if not gaps_possible:
            require(
                width <= last_width + len(arrivals), "impossible admission cohort width"
            )
            if previous is not None:
                possible = previous | arrivals
                require(
                    known <= possible and len(possible) >= width,
                    "impossible admission cohort members",
                )
                if len(possible) == width:
                    known.update(possible)
            # The first width admissions must occupy the first tick. In
            # later runs of a repeated digest, only the last admission
            # gives an unambiguous view of all known peers' latest turns.
            if not last_width:
                require(
                    sum(a.inputs for a in block[:width]) <= prompt_budget,
                    "initial cohort exceeds token budget",
                )
            latest.update((a.scope, a.inputs) for a in block)
            require(
                sum(latest.get(scope, 1) for scope in known) + width - len(known)
                <= prompt_budget,
                "admission cohort exceeds token budget",
            )
        if len(known) == width:
            require(digest(sorted(known)) == cohort, "admission cohort differs")
            previous = known
        else:
            # Without a completion trace, the identity of surviving peers
            # may be ambiguous. Do not invent their departure order.
            previous = None
        last_width = width
    return list(dict.fromkeys(a.identifier for a in admissions))


def schedule_facts(run: tuple[Doc, Doc, Doc], role: str) -> Doc:
    """Summarize a role from verify_records, with no decision about repeatability.

    Workers are listed by their first canonical case position. Within each
    worker the order digest uses the first observed admission of each session.
    A cancelled turn may have occupied an ordinal without returning a reply.
    Width measures admitted requests, not concurrent execution in a GPU kernel.
    """
    profile, plan, records = run
    require(
        profile.get("verified") is True and role in SIDES,
        "expected a verified baseline or subject",
    )
    return audit_admissions(plan, records, role)


def audit_admissions(plan: Doc, records: Doc, role: str) -> Doc:
    """Cross-check the admitted peer sets after individual record replay."""
    model = plan[role]
    require(
        model.get("provider") == "vllm_offline"
        and continuous(model)
        and model["settings"].get("token_evidence") == "sha256-v1",
        "continuous vLLM token evidence required",
    )
    rows = records.get(role, {})
    identifiers = [i for i, _, _, _ in cases(plan)]
    require(rows.keys() <= set(identifiers), "unexpected schedule case")
    max_width = min(len(identifiers), effective_batch_size(model, plan["limits"]))
    workers: dict[str, list[_Admission]] = defaultdict(list)
    owners: dict[str, str] = {}
    peak = 0
    missing = False
    incomplete = False
    for identifier in identifiers:
        row = rows.get(identifier)
        if not row or not row.get("events"):
            missing = True
            continue
        require(row["id"] == identifier, "unexpected scheduling identity")
        missing |= row.get("attempts") != 1
        incomplete |= row["stop"] in (
            "cancelled",
            "timeout",
            "infrastructure",
            "context",
        )
        scope = digest([role, identifier])
        worker = None
        prior = -1
        for turn, event in enumerate(row["events"]):
            reply = event["reply"]
            require(
                event["turn"] == turn
                and reply["request_id"]
                == digest([scope, turn, event["history"], reply["rendered"]]),
                "scheduling request differs",
            )
            if reply["finish"] not in ("length", "stop"):
                missing = True
                continue
            tokens = reply.get("tokens")
            require(isinstance(tokens, dict), "missing required token evidence")
            incomplete |= reply["finish"] == "stop" and tokens["stop_id"] is None
            ordinal, width = tokens["ordinal"], tokens["width"]
            require(
                worker is None or worker == tokens["worker"], "session worker changed"
            )
            require(prior < ordinal, "session admission ordinal decreased")
            require(1 <= width <= max_width, "invalid admission cohort width")
            inputs = reply["input_tokens"]
            require(type(inputs) is int and inputs > 0, "invalid admission prompt")
            worker, prior = tokens["worker"], ordinal
            require(
                owners.setdefault(tokens["cohort"], worker) == worker,
                "admission cohort shared across workers",
            )
            peak = max(peak, width)
            workers[worker].append(
                _Admission(ordinal, identifier, scope, width, tokens["cohort"], inputs)
            )

    groups = [
        _audit_worker(items, model, gaps_possible=missing) for items in workers.values()
    ]
    return {
        "peak": peak,
        "workers": len(groups),
        "worker_sessions": [len(group) for group in groups],
        "order": digest([identifier for group in groups for identifier in group]),
        "incomplete": incomplete or missing,
        "worker_ids": list(workers),
    }
