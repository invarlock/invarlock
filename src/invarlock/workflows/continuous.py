"""Host-owned session scheduling. A worker sees messages and opaque turn IDs."""

import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .contracts import (
    PAGE_LIMIT,
    Doc,
    count_window,
    digest,
    effective_batch_size,
    encode,
    fields,
    read,
    require,
)
from .count_groups import count_groups
from .providers import DockerWorker, count_inputs
from .sessions import Session


@dataclass
class Controls:
    path: Path | None
    plan: str
    role: str
    slots: set[str]

    def poll(self) -> tuple[bool, set[str]]:
        if self.path is None:
            return False, set()
        value = read(self.path, 64 * 1024)
        fields(value, "plan role drain cancel")
        slots = value["cancel"]
        require(
            value["plan"] == self.plan
            and value["role"] == self.role
            and type(value["drain"]) is bool
            and isinstance(slots, list)
            and all(isinstance(i, str) for i in slots)
            and len(slots) == len(set(slots))
            and set(slots) <= self.slots,
            "invalid workflow control",
        )
        return value["drain"], set(slots)


@dataclass
class LocalSlot:
    """A judge checkpoint that needs no model request."""

    identifier: str
    commit: Callable[[], None]


def _next_opening(
    pending: Iterator[Session | LocalSlot], controls: Controls, cancelled: set[str]
) -> tuple[Session | None, bool, set[str]]:
    """Apply holds to host-only judge slots as well as model openings."""
    for item in pending:
        if item.identifier in cancelled:
            continue
        if not isinstance(item, LocalSlot):
            return item, False, cancelled
        # One refill can cross many local checkpoints. Check each admission.
        if controls.path is not None:
            drain, cancelled = controls.poll()
            if drain:
                return None, True, cancelled
            if item.identifier in cancelled:
                continue
        item.commit()
    return None, False, cancelled


@dataclass
class Turn:
    session: Session
    count: Doc
    grouped: bool

    @property
    def budget(self) -> int:
        return int(self.count["input_tokens"] + self.session.model["output"])

    @property
    def key(self) -> str:
        return self.session.request_id(self.count["rendered"])

    def confirm_undispatched(self, worker: DockerWorker) -> None:
        # Dispatch normally checks the rendered digest. A stop before dispatch
        # needs an independent position check for its grouped count instead.
        if self.grouped:
            require(
                count_inputs(worker, [self.session])[0] == self.count,
                "terminal count differs from grouped result",
            )

    def stop(self, reason: str, elapsed: int) -> None:
        self.session.apply(
            {
                **self.count,
                "request_id": self.key,
                "finish": reason,
                "text": "",
                "output_tokens": 0,
                "elapsed_ms": elapsed,
            }
        )


def _count_turns(worker: DockerWorker, group: list[Session]) -> list[Turn]:
    counts = count_inputs(worker, group)
    turns = [Turn(s, c, len(group) > 1) for s, c in zip(group, counts, strict=True)]
    for turn in turns:
        if turn.budget > turn.session.model["context"]:
            turn.confirm_undispatched(worker)
    return turns


def _count_pending(
    worker: DockerWorker,
    pending: list[Session],
    controls: Controls,
    started: dict[str, int],
    drain: bool,
    cancelled: set[str],
) -> tuple[list[Turn], bool, set[str]]:
    """Respect holds between count groups without dropping admitted sessions."""
    counted: list[Turn] = []
    for group in count_groups(pending):
        if counted and controls.path is not None:
            stop_new, cancelled = controls.poll()
            drain |= stop_new
        # Local judge checkpoints can observe a hold during the refill,
        # before the first count frame has been sent.
        if drain or cancelled:
            # Started sessions still need counts to record terminal stops.
            group = [
                s
                for s in group
                if s.identifier in started
                or (not drain and s.identifier not in cancelled)
            ]
            if not group:
                continue
        counted.extend(_count_turns(worker, group))
    return counted, drain, cancelled


def _results(
    frame: Doc, live: dict[str, Turn], abort: dict[str, str]
) -> list[tuple[Turn, Doc]]:
    fields(frame, "done active cancelled")
    require(
        frame["cancelled"] == list(abort) and isinstance(frame["done"], list),
        "cancellation acknowledgement mismatch",
    )
    # An empty decode tick normally echoes the live IDs in insertion order.
    # Check every ID. Reordered replies still use the general set check.
    if not abort and not frame["done"] and frame["active"] == list(live):
        return []
    expected = set(live) - abort.keys()
    results = []
    for result in frame["done"]:
        fields(result, "id reply")
        key = result["id"]
        require(key in expected, "unknown or duplicate completion")
        expected.remove(key)
        turn = live[key]
        reply = result["reply"]
        require(
            reply["finish"] in ("stop", "length")
            and reply["request_id"] == key
            and all(reply[k] == v for k, v in turn.count.items()),
            "unmatched engine reply",
        )
        results.append((turn, reply))
    active = frame["active"]
    require(
        isinstance(active, list)
        and len(active) == len(expected)
        and set(active) == expected,
        "lost or unexpected live request",
    )
    return results


def _first_job_limit(abort: dict[str, str]) -> int:
    # A large cancellation list can exceed the usual header allowance.
    # Reserve it once, even if several near-limit jobs must wait.
    if not abort:
        return PAGE_LIMIT
    return PAGE_LIMIT - len(encode({"op": "tick", "add": [], "cancel": list(abort)}))


def _live_stops(
    live: dict[str, Turn],
    cancelled: set[str],
    started: dict[str, int],
    shortest_ms: int,
    reason: Callable[[Session], str | None],
) -> dict[str, str]:
    # Admission order is monotonic and holds across turns. If the oldest
    # session is below the shortest timeout, none can have expired.
    # An empty built-in set cannot cancel any live session. A custom
    # control may implement membership independently of its stored items.
    abort: dict[str, str] = {}
    if type(cancelled) is not set or cancelled:
        abort = {
            key: "cancelled"
            for key, t in live.items()
            if t.session.identifier in cancelled
        }
    if live:
        oldest = next(iter(started.values()))
        if (time.monotonic_ns() - oldest) // 1_000_000 >= shortest_ms:
            # Rebuild in live order, including mixed timeouts and cancellations.
            return {key: why for key, t in live.items() if (why := reason(t.session))}
    return abort


def run(
    worker: DockerWorker,
    model: Doc,
    sessions: Iterable[Session | LocalSlot],
    controls: Controls,
    admit: Callable[[Session], None],
    commit: Callable[[Session], None],
    limits: Doc,
    *,
    reserve_continuations: bool = False,
) -> Doc:
    pending = iter(sessions)
    checked_lengths = getattr(worker, "_check_input_tokens", False) is True
    live: dict[str, Turn] = {}
    # A bounded lookahead can bypass a prompt that needs more token credits.
    ready: list[Turn] = []
    # Subtract integer timestamps before flooring to the wire millisecond.
    started: dict[str, int] = {}
    width = effective_batch_size(model, limits)
    window = count_window(width)
    shortest_ms = 1000 * limits["seconds"]
    # Live turns retain their full reservation through the worker's reply,
    # including a cancellation. Empty decode steps leave the total unchanged.
    budget = 0
    blocked = False
    continuations: list[Session] = []
    exhausted = False
    stats = {
        "ticks": 0,
        "peak_requests": 0,
        "peak_reserved_tokens": 0,
        "cancelled": 0,
        "timed_out": 0,
    }

    def done(turn: Turn) -> None:
        s = turn.session
        if s.stop:
            commit(s)
            del started[s.identifier]
            stats["cancelled"] += int(s.stop == "cancelled")
            stats["timed_out"] += int(s.stop == "timeout")
        else:
            continuations.append(s)

    def elapsed(s: Session) -> int:
        return (time.monotonic_ns() - started[s.identifier]) // 1_000_000

    def reason(s: Session) -> str | None:
        if s.identifier in cancelled:
            return "cancelled"
        if elapsed(s) >= 1000 * s.limits["seconds"]:
            return "timeout"
        return None

    while not exhausted or live or ready or continuations:
        drain, cancelled = controls.poll()
        # All terminal peers have committed. Count new turns together.
        pending_counts = continuations
        continuations = []
        resumed = len(pending_counts)
        exhausted |= drain
        while not exhausted and len(ready) + len(live) + len(pending_counts) < window:
            item, drain, cancelled = _next_opening(pending, controls, cancelled)
            if item is None:
                exhausted = True
            else:
                pending_counts.append(item)
        counted: list[Turn] = []
        if pending_counts:
            counted, drain, cancelled = _count_pending(
                worker, pending_counts, controls, started, drain, cancelled
            )
            exhausted |= drain
        if resumed:
            # Started sessions are either live, already waiting at the head
            # of ready, or returning from the previous tick. Preserve the
            # waiters' place only when the plan opts into reservation.
            waiting = len(started) - len(live) - resumed if reserve_continuations else 0
            ready[waiting:waiting] = counted[:resumed]
        ready.extend(counted[resumed:])
        # Counting long prompts may take time. Check for an operator hold
        # again before admitting new work, even on the first tick.
        if ready and controls.path is not None:
            stop_new, cancelled = controls.poll()
            drain |= stop_new
            exhausted |= drain
        abort = _live_stops(live, cancelled, started, shortest_ms, reason)
        adds: list[Doc] = []
        size = 0
        frame_limit = _first_job_limit(abort)
        # Unstarted waiters blocked by slots or tokens cannot advance on a
        # quiet tick. Started continuations still need their deadline checks.
        quiet = (len(live) == width or blocked) and not (
            counted or drain or cancelled or abort
        )
        candidates: list[Turn]
        candidates, ready = (
            ([], ready) if quiet and len(started) == len(live) else (ready, [])
        )
        blocked = True
        # Held credits apply to this admission pass only. They are not live
        # reservations, worker requests, or reported usage.
        held = 0
        for index, turn in enumerate(candidates):
            s = turn.session
            slot = s.identifier
            if slot in started:
                if turn.budget > model["context"]:
                    turn.stop("context", max(0, elapsed(s) - s.elapsed))
                    done(turn)
                    continue
                if why := reason(s):
                    quiet = False  # A timeout frees a slot for an opening.
                    turn.confirm_undispatched(worker)
                    turn.stop(why, max(0, elapsed(s) - s.elapsed))
                    done(turn)
                    continue
            elif quiet:
                # Waiting continuations precede all openings. The remaining
                # openings can only advance after a slot or credits return.
                ready.extend(candidates[index:])
                break
            elif drain or slot in cancelled:
                continue
            elif len(started) >= width:
                ready.append(turn)
                continue
            overflow = turn.budget > model["context"]
            if not overflow and budget + held + turn.budget > model["batch_tokens"]:
                if reserve_continuations and slot in started:
                    held += turn.budget
                ready.append(turn)
                continue
            key, message_bytes = s.admission(turn.count["rendered"])
            job = {"id": key, "scope": s.scope, "messages": s.messages}
            if checked_lengths:
                # Both field names and both digests have identical wire sizes.
                job["admitted"] = digest(
                    [turn.count["rendered"], turn.count["input_tokens"]]
                )
            else:
                job["rendered"] = turn.count["rendered"]
            # Replace only the empty array. Retain the job's final newline.
            weight = len(encode({**job, "messages": []})) - 2 + message_bytes
            require(weight < PAGE_LIMIT - 4096, "session exceeds worker frame")
            if size + weight > frame_limit:
                # The next frame can admit this turn even without a completion.
                # Leave enough headroom if another job outlives this frame.
                if reserve_continuations and slot in started:
                    held += turn.budget
                blocked = False
                ready.append(turn)
                continue
            if slot not in started:
                admit(s)
                started[slot] = time.monotonic_ns()
                shortest_ms = min(shortest_ms, 1000 * s.limits["seconds"])
            if overflow:
                turn.stop("context", 0)
                done(turn)
                continue
            require(key not in live, "duplicate request")
            live[key] = turn
            adds.append(job)
            budget += turn.budget
            size += weight
            frame_limit = PAGE_LIMIT // 2
        if not live:
            blocked = False
            continue
        stats["ticks"] += 1
        stats["peak_requests"] = max(stats["peak_requests"], len(live))
        stats["peak_reserved_tokens"] = max(stats["peak_reserved_tokens"], budget)
        frame = worker.exchange({"op": "tick", "add": adds, "cancel": list(abort)})
        received = time.monotonic_ns()
        results = _results(frame, live, abort)
        blocked = blocked and not (results or abort)
        for key, why in abort.items():
            turn = live.pop(key)
            budget -= turn.budget
            # Current workers check the frozen prompt length before dispatch.
            # Older workers confirmed only its digest. Recount those individually.
            require(
                turn.key == key
                if checked_lengths
                else count_inputs(worker, [turn.session])[0] == turn.count,
                "aborted prompt count differs from admission",
            )
            # A slow peer checkpoint must not change this frame's receipt time.
            s = turn.session
            wall_ms = (received - started[s.identifier]) // 1_000_000
            turn.stop(why, max(0, wall_ms - s.elapsed))
            done(turn)
        for turn, reply in results:
            del live[reply["request_id"]]
            budget -= turn.budget
            s = turn.session
            require(
                type(reply["elapsed_ms"]) is int and reply["elapsed_ms"] >= 0,
                "invalid worker elapsed time",
            )
            # Use the same time of receipt for all peers in this frame. The
            # host deadline includes time waiting for a continuation.
            wall_ms = (received - started[s.identifier]) // 1_000_000
            s.apply(
                {**reply, "elapsed_ms": max(reply["elapsed_ms"], wall_ms - s.elapsed)}
            )
            done(turn)
    return stats
