"""Bound the retained wire format separately from the output text allowance."""

from base64 import b64decode, b64encode
from pathlib import Path

from . import volumes
from .contracts import (
    PAGE_LIMIT,
    PLAN_LIMIT,
    PLAN_V2,
    SIDES,
    Doc,
    call_metadata_bytes,
    cases,
    continuous,
    digest,
    encode,
    fields,
    load_with_size,
    native_tools,
    require,
    sha256_digest,
)
from .sessions import Session

REPLIES = "invarlock/workflow-replies-v1"
# Allow for the signed header (receipt and attempts), index entry and
# signed admission file. The collector still checks actual encoded bytes.
_HEADER = 4096
# Maximum canonical signed page overhead excluding rows and the encoded
# receipt, with eight attempts, six-digit page indices and 19-digit timestamps.
_FIXED_HEADER = 1441
# The hosted receipt is 200 bytes including the trailing LF, covered once
# by _HEADER. Each reply adds a service member containing two SHA-256 digests
# (187 bytes with its separator) or null when no response is available.
# On interruption the signed diagnostic replaces the completed page. It
# repeats the slot (up to 290 bytes), turn, status and request commitment
# per entry. Including the 512 bytes in _session_bytes, reserve 1 KiB/turn
# plus the same compact encoding of bounded text for either representation.
_SERVICE_EVENT = 512
_ENTRY = 192
_MARKER = 1024
# A signed reviewer decision is stored once in ballots.json. The per-trial
# record contains a bounded slot, reviewer fingerprint, a scalar or null
# and at most 16 ordered criterion marks. A machine vote with the longest
# job ID, 16 abstentions, status and response digest fits in 712 bytes.
_REVIEW_ROW = 1024
_MACHINE_ENVELOPE = 1024
_MACHINE_TRIAL = 384


def machine_ballot_bytes(trials: int) -> int:
    """Bound one signed external ballot independently of answer length."""
    # The current empty signed envelope is 804 bytes. A trial with its token,
    # status, response digest and 16 abstentions takes 355 bytes with separator.
    return _MACHINE_ENVELOPE + _MACHINE_TRIAL * trials


def machine_ballots_page_bytes(trials: int, signers: int) -> int:
    """Include every file, its signer key and the outer collector signature."""
    # A quoted SHA-256 fingerprint with a colon and separator takes 75 bytes.
    return _HEADER + (_MACHINE_ENVELOPE + 75) * signers + _MACHINE_TRIAL * trials


def compact(plan: Doc) -> bool:
    return plan.get("checkpoint_encoding") == "replies-v1"


def _reply(reply: Doc) -> Doc:
    # Keep ordinary answers readable. Escapes can otherwise expand one
    # byte to six bytes. Choose a single canonical representation.
    text = reply["text"]
    raw = text.encode()
    # Printable ASCII needs one extra byte per quote or backslash, plus
    # two enclosing quotes and the trailing newline in canonical JSON.
    size = (
        len(raw) + 3 + text.count('"') + text.count("\\")
        if type(text) is str and text.isascii() and text.isprintable()
        else len(encode(text))
    )
    return _sized_reply(reply, raw, size)


def _sized_reply(reply: Doc, raw: bytes, size: int) -> Doc:
    if size <= 4 * ((len(raw) + 2) // 3) + 2:
        return reply
    result = dict(reply)
    del result["text"]
    result["text_b64"] = b64encode(raw).decode("ascii")
    return result


def _trace_and_replies(row: Doc) -> tuple[str, list[Doc]]:
    events = row["events"]
    answer = row.get("answer")
    if (
        type(answer) is str
        and len(answer) >= 1024
        and type(row) is dict
        and type(events) is list
        and events
        and type(events[-1]) is dict
        and type(events[-1]["reply"]) is dict
        and events[-1]["reply"]["text"] is answer
    ):
        # The same final string occurs twice in the committed trace. Encode it
        # once, retaining canonical JSON for every other value. If a state or
        # observation also contains our placeholder, hash the full record.
        marker = {"text": None}
        reply = events[-1]["reply"]
        last = {**events[-1], "reply": {**reply, "text": marker}}
        frame = encode({**row, "answer": marker, "events": [*events[:-1], last]})
        parts = frame.split(b'{"text":null}', 3)
        del frame
        if len(parts) == 3:
            content = encode(answer, newline=False)
            trace = sha256_digest(content.join(parts))
            replies = [_reply(event["reply"]) for event in events[:-1]]
            replies.append(_sized_reply(reply, answer.encode(), len(content) + 1))
            return trace, replies
        del parts
    return digest(row), [_reply(event["reply"]) for event in events]


def pack(row: Doc) -> Doc:
    if "events" not in row:  # No model event for a ballot or missing answer.
        return row
    witnesses = [event.get("witness") for event in row["events"]]
    trace, replies = _trace_and_replies(row)
    return {
        **({"witnesses": witnesses} if any(w is not None for w in witnesses) else {}),
        "id": row["id"],
        "trace": trace,
        "replies": replies,
    }


def expand(session: Session, row: Doc) -> Doc:
    """After authentication, recompute the simulator trace and verify its binding."""
    fields(
        row, "id trace replies witnesses" if "witnesses" in row else "id trace replies"
    )
    replies = row["replies"]
    require(
        isinstance(replies, list) and 0 < len(replies) <= session.limits["turns"],
        "invalid compact turn count",
    )
    witnesses = row.get("witnesses", [None] * len(replies))
    require(
        isinstance(witnesses, list) and len(witnesses) == len(replies),
        "missing or extra tool witness",
    )
    for item, witness in zip(replies, witnesses, strict=True):
        require(isinstance(item, dict), "invalid compact reply")
        reply = dict(item)
        if "text_b64" in reply:
            encoded = reply.pop("text_b64")
            require(
                "text" not in reply
                and isinstance(encoded, str)
                and len(encoded)
                <= 4 * ((session.limits["bytes"] - session.size + 2) // 3),
                "invalid compact text",
            )
            reply["text"] = b64decode(encoded, validate=True).decode("utf-8")
        session.apply(reply, witness=witness)
    record = session.record()
    expected = pack(record)
    # Typed reply metadata is validated by apply() and copied unchanged.
    # The only transformed reply field is a string. Compare its exact wire
    # spelling (including Base64 pad bits), plus the id and trace digests.
    # Recomputed witnesses can contain arbitrary JSON, including signed zero.
    if (
        type(expected["id"]) is str
        and expected["id"] == row["id"]
        and expected["trace"] == row["trace"]
    ):
        matches = expected["replies"] == replies and (
            ("witnesses" not in expected and "witnesses" not in row)
            or encode(expected.get("witnesses")) == encode(row.get("witnesses"))
        )
    else:
        # Preserve canonical type distinctions and encoding errors even
        # for malformed identities passed directly by a Python caller.
        matches = encode(expected) == encode(row)
    require(matches, "compact session trace differs from replay")
    return record


def _session_bytes(plan: Doc, tools: bool) -> int:
    limits = plan["limits"]
    # Identifier and trace digest, one provider envelope per turn, plus
    # padded base64 including at most one trailing quantum per turn.
    turns = limits["turns"] if tools else 1
    return int(512 + 512 * turns + 4 * ((limits["bytes"] + 2) // 3))


def _model_bytes(plan: Doc, case: Doc) -> int:
    tools = case["tools"]
    size = _session_bytes(plan, any(tools.values()))
    simulator = tools.get("simulator", {})
    if simulator.get("kind") == "operator-v1":
        size += int(simulator["observation_bytes"]) + 256 * plan["limits"]["turns"]
    return int(size)


def _hosted_side(plan: Doc, role: str) -> bool:
    return (
        role in SIDES
        and plan.get("format") == PLAN_V2
        and compact(plan)
        and (plan.get(role) or {}).get("provider") == "hosted_chat"
    )


def _reply_metadata(plan: Doc, role: str, tools: bool) -> int:
    if _hosted_side(plan, role):
        # The bound covers the escaped ID, name, optional index and visible text.
        # The original arguments already occupy the ordinary text allowance.
        extra = (
            call_metadata_bytes(plan[role]) if tools and native_tools(plan[role]) else 0
        )
        return (_SERVICE_EVENT + extra) * (int(plan["limits"]["turns"]) if tools else 1)
    model = plan.get(role)
    if not model or "token_evidence" not in (model.get("settings") or {}):
        return 0
    # Each continuous page has one receipt. Three SHA-256 identities and
    # bounded integer fields add fewer than 384 canonical bytes per reply.
    return 32 + 384 * (int(plan["limits"]["turns"]) if tools else 1)


def _job_metadata(plan: Doc, role: str, job: Doc) -> int:
    if role in SIDES:
        return _reply_metadata(plan, role, any(job["case"]["tools"].values()))
    if role == "judge" and not job.get("reviewer"):
        if "prompt" not in job or job["prompt"]["answer"] is not None:
            return _reply_metadata(plan, role, False)
    return 0


def _check_bytes(rule: Doc) -> int:
    if rule["kind"] == "project":
        from .projects import reservation

        return reservation(rule)
    if rule["kind"] == "assessment":
        from .assessments import reservation as assessment_size

        return assessment_size(rule)
    # Both before and after observations may contain a runner result
    # up to the isolated worker's stdout limit.
    return 2048 + 2 * len(rule["tests"]) * (8192 + 64)


def row_bytes(plan: Doc, role: str, job: Doc) -> int:
    if role == "checks":
        return _check_bytes(job["rule"])
    if (
        role == "judge"
        and job.get("reviewer")
        and ("packaging" in plan or "machine_panel" in plan)
    ):
        return _REVIEW_ROW
    return _job_metadata(plan, role, job) + (
        _session_bytes(plan, False)
        if role == "judge"
        else _model_bytes(plan, job["case"])
    )


def reserve(
    plan: Doc, role: str, group: list[Doc], *, receipt: Doc | None = None
) -> int:
    # The live worker supplies runtime strings unavailable during projection.
    # Charge their escaped bytes once per page, including on the expanded path.
    extra = (
        max(0, _FIXED_HEADER + len(encode(receipt)) - _HEADER)
        if receipt is not None
        else 0
    )
    if not compact(plan):
        size = (
            int((2 * plan["limits"]["bytes"] + _HEADER) * len(group))
            + sum(_job_metadata(plan, role, item) for item in group)
            + extra
        )
    else:
        size = _HEADER + extra + sum(row_bytes(plan, role, item) for item in group)
    if extra or _hosted_side(plan, role):
        # Runtime facts cannot change the canonical page boundaries on replay.
        require(
            size <= volumes.page_limit(plan),
            "runtime receipt exceeds page capacity before admission"
            if extra
            else "hosted replies exceed page capacity before admission",
        )
    return size


def marker_bytes(plan: Doc) -> int:
    return _MARKER if compact(plan) else 0


def project(plan: Doc) -> Doc:
    """Project without opening a worker or assuming outputs resemble a pilot."""
    return _project(plan, len(encode(plan)))


def _project(plan: Doc, plan_bytes: int) -> Doc:
    limits = plan["limits"]
    rows = check_rows = invocations = reviews = payload = largest = metadata = 0
    for _, w, _, variant in cases(plan):
        rows += 2
        size = _model_bytes(plan, variant)
        for side in SIDES:
            extra_bytes = _reply_metadata(plan, side, any(variant["tools"].values()))
            metadata += extra_bytes
            payload += size + extra_bytes
            largest = max(largest, size + extra_bytes)
        if r := w["rating"]:
            trials = 2 * (r["repetitions"] + int(bool(r["adjudicator"])))
            rows += trials
            trial_size = (
                _REVIEW_ROW
                if r["reviewers"] and ("packaging" in plan or "machine_panel" in plan)
                else _session_bytes(plan, False)
            )
            if not r["reviewers"]:
                extra_bytes = _reply_metadata(plan, "judge", False)
                if extra_bytes:
                    metadata += trials * extra_bytes
                    trial_size += extra_bytes
                    largest = max(largest, trial_size)
            payload += trials * trial_size
            if r["reviewers"]:
                reviews += trials
        rule = variant["grade"]
        if rule["kind"] in ("defect", "repair", "project", "assessment"):
            check_rows += 2
            size = _check_bytes(rule)
            largest = max(largest, size)
            payload += 2 * size
            if rule["kind"] in ("defect", "repair"):
                invocations += (
                    2 * len(rule["tests"]) * (2 if rule["kind"] == "repair" else 1)
                )
    extra: Doc = {}
    if compact(plan):
        # An individual page per job bounds both batch and continuous schedules.
        pages = rows + check_rows
        ballots = 2048 * reviews
        if "machine_panel" in plan:
            # Every signer, including a shared adjudicator, has one signed
            # file. The collector binds them all in one indivisible page.
            ballots = machine_ballots_page_bytes(
                reviews, len(plan["machine_panel"]["members"])
            )
        elif reviews and "packaging" in plan:
            # One signed envelope per reviewer, one digest and a bounded
            # fraction, null or 16 short marks per decision. Ballots remain a single page.
            reviewers = {
                key
                for w in plan["workflows"]
                if (rating := w["rating"])
                for key in [*rating["reviewers"], rating["adjudicator"]]
                if key
            }
            ballots = _HEADER + 1024 * len(reviewers) + 256 * reviews
        index = _HEADER + _ENTRY * (pages + int(bool(reviews)))
        checkpoints = payload + pages * _HEADER + ballots
        journal = checkpoints + pages * _MARKER * limits["attempts"]
        limit = volumes.page_limit(plan)
        # The machine page bound already includes the collector signature.
        ballot_page = ballots if "machine_panel" in plan else ballots + _HEADER
        oversized = max(largest + _HEADER, ballot_page) > limit
        if "packaging" in plan:
            o = plan["packaging"]
            fill = o["volume_bytes"] - limit
            bound = min(pages + int(bool(reviews)), (checkpoints + fill - 1) // fill)
            index += bound * 128
            oversized |= bound > o["max_volumes"]
            extra.update(
                volume_bytes=o["volume_bytes"],
                max_volumes=o["max_volumes"],
                projected_max_volumes=bound,
            )
        package = plan_bytes + checkpoints + index
        oversized |= index > PAGE_LIMIT
    else:
        # Keep the original duplicate-text estimate for historical plans.
        package = (
            plan_bytes
            + rows * (2 * limits["bytes"] + 4096)
            + check_rows * 4096
            + invocations * 128
            + metadata
        )
        journal = (
            package - plan_bytes + (rows + check_rows) * _MARKER * limits["attempts"]
        )
        oversized = False
    return {
        "checkpoint_encoding": plan.get("checkpoint_encoding", "expanded"),
        "plan_bytes": plan_bytes,
        "projected_bytes": package,
        "projected_journal_bytes": journal,
        **extra,
        "package_limit": volumes.capacity(plan),
        "journal_limit": limits["journal_bytes"],
        "storage_warning": "check reservations or split the plan"
        if oversized
        or package > volumes.capacity(plan)
        or journal > limits["journal_bytes"]
        else None,
    }


def load_for_collection(
    plan_path: Path, trust_path: Path, role: str
) -> tuple[Doc, Doc]:
    """Check deployment volume reservations against this read's canonical size."""
    plan, trust, size = load_with_size(plan_path, trust_path)
    check_collection_capacity(plan, role, size)
    return plan, trust


def requires_reservation(plan: Doc) -> bool:
    """Both deployments share the journal, including the local side of a hosted run."""
    return (
        "packaging" in plan
        or "machine_panel" in plan
        or any(_hosted_side(plan, side) for side in SIDES)
    )


def check_collection_capacity(plan: Doc, role: str, size: int) -> None:
    if role in SIDES and requires_reservation(plan):
        require(
            _project(plan, size)["storage_warning"] is None,
            "insufficient volume reservation",
        )


def _expanded_payload(case: Doc, limits: Doc) -> int:
    """Upper envelope for variable JSON values in an expanded model row."""
    state, tools = case["initial"], case["tools"]
    budget = int(limits["bytes"])
    calls = int(limits["calls"]) if any(tools.values()) else 0
    observation = 4  # null for writes and invalid calls
    for key in tools["read"]:
        observation = max(observation, len(encode(state[key], newline=False)))
    if calls >= 2 and not set(tools["read"]).isdisjoint(tools["write"]):
        # A replacement must fit the set call and its 8,192-character limit.
        observation = max(observation, min(budget, 6 * 8192 + 2))
    # Each byte may escape to six, in both reply and final answer. A set is
    # valid JSON, so at most twofold escaping applies to it and the remaining
    # allowance covers its retained value, written key and array separator.
    return (
        12 * budget
        + 2 * (calls + 1)  # reply delimiters
        + 6  # answer delimiters or null, and writes brackets
        + (
            2
            if type(state) is dict and not state
            else len(encode(state, newline=False))
        )
        + calls * observation
    )


def _expanded_risk(plan: Doc, projection: Doc) -> str | None:
    """Stress the historical text allowance without changing admission or replay."""
    package = projection["package_limit"] - projection["projected_bytes"]
    journal = projection["journal_limit"] - projection["projected_journal_bytes"]
    remaining = min(package, journal)
    scope = "package" if remaining == package else "journal"
    # The original projection already includes two copies of unescaped text
    # plus metadata, check records and journal markers. Only charge the excess.
    included = 2 * int(plan["limits"]["bytes"])

    def width(model: Doc) -> int:
        return 1 if continuous(model) else int(model["batch_size"])

    payload: dict[str, int] = {}
    trials = 0
    for slot, workflow, _, case in cases(plan):
        size = _expanded_payload(case, plan["limits"])
        remaining -= len(SIDES) * (size - included)
        if remaining < 0:
            return scope
        payload[slot] = size + _HEADER
        if (rating := workflow["rating"]) and not rating["reviewers"]:
            trials += len(SIDES) * rating["repetitions"]

    # Check actual page membership only when a full batch could overflow.
    largest = max(payload.values())
    for side in SIDES:
        if largest * width(plan[side]) > PAGE_LIMIT:
            from .schedule import jobs, pages

            for group in pages(plan, side, jobs(plan, side, {})):
                if sum(payload[job["id"]] for job in group) > PAGE_LIMIT:
                    return "page"
    if trials:
        # Model judges have a single reply, empty state and no tools.
        size = 12 * int(plan["limits"]["bytes"]) + 10
        if (size + _HEADER) * min(trials, width(plan["judge"])) > PAGE_LIMIT:
            return "page"
        remaining -= (size - included) * trials
    return scope if remaining < 0 else None


def _masked_tasks(plan: Doc) -> Doc | None:
    """Bound private copies with an answer at every planned position."""
    from .ratings import prompt, task_header

    members = {m["signer"]: m for m in plan.get("machine_panel", {}).get("members", [])}

    sizes: dict[str, int] = {}
    for workflow in plan["workflows"]:
        rating = workflow["rating"]
        if not rating or not rating["reviewers"]:
            continue
        # Reviewer and assignment tokens have equal encoded lengths.
        token = rating["reviewers"][0]
        extra = len(encode(rating["rubric"], newline=False)) - 2
        extra += 6 * plan["limits"]["bytes"]  # Worst-case JSON escaping.
        subtotal = 0
        for scenario in workflow["scenarios"]:
            for variant in scenario["variants"]:
                empty = {token: prompt(variant, "", "")}
                # Replace the item braces with a comma. Deduct the final
                # spare comma only once per file, even for shared reviewers.
                subtotal += len(encode(empty, newline=False)) - 1 + extra
        for reviewer in [*rating["reviewers"], rating["adjudicator"]]:
            if reviewer:
                if reviewer not in sizes:
                    # Human v1 and v2 formats have equal lengths. A machine
                    # header includes the exact, variable-length member.
                    header = task_header(reviewer, machine=members.get(reviewer))
                    sizes[reviewer] = len(encode(header)) - 1
                sizes[reviewer] += len(SIDES) * subtotal
    if not sizes:
        return None
    largest = max(sizes.values())
    return {
        "files": len(sizes),
        "projected_bytes": sum(sizes.values()),
        "largest_file_bytes": largest,
        "warning": "A private task file could exceed the default 64 MiB reader limit. Check reviewer capacity or split the plan."
        if largest > PLAN_LIMIT
        else None,
    }


def load_projected(plan_path: Path, trust_path: Path) -> tuple[Doc, Doc, Doc]:
    plan, trust, size = load_with_size(plan_path, trust_path)
    return plan, trust, preflight_projection(plan, size)


def preflight_projection(plan: Doc, size: int) -> Doc:
    projection = _project(plan, size)
    if masked := _masked_tasks(plan):
        projection["masked_tasks"] = masked
    if (
        not compact(plan)
        and projection["storage_warning"] is None
        and (scope := _expanded_risk(plan, projection))
    ):
        projection["storage_warning"] = (
            "Allowing for escaped text, state and repeated observations "
            f"can exceed the {scope} budget. Check representative outputs or use replies-v1."
        )
    return projection


def storage_requirements(plan_path: Path, trust_path: Path) -> Doc:
    """Size an independently pinned plan offline, without runtime preflight."""
    _, trust, projection = load_projected(plan_path, trust_path)
    return {
        "format": "invarlock/workflow-storage-v1",
        "plan": trust["plan"],
        "inventory": trust["inventory"],
        **projection,
    }
