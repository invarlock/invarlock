"""Single-owner, bounded vLLM V1 engine loop for offline session turns."""

import re
import time
import uuid
from array import array
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import islice
from threading import Lock
from typing import Any

from invarlock.workflows.contracts import Doc, continuous, digest, fields, require


def token_evidence_enabled(model: Doc) -> bool:
    settings = model["settings"]
    if "token_evidence" not in settings:
        return False
    require(
        settings["token_evidence"] == "sha256-v1" and continuous(model),
        "unsupported token evidence profile",
    )
    return True


UINT32_ARRAYS = array("I").itemsize == 4


def _integers(ids: Sequence[int]) -> bool:
    integer = int
    for token in ids:
        if type(token) is not integer:
            return False
    return bool(ids)


def _valid_ids(ids: Sequence[int], upper: int) -> bool:
    # Check exact types first. Numeric conversion alone accepts bool and subclasses.
    if not _integers(ids):
        return False
    if UINT32_ARRAYS and upper == 2**32 and type(ids) is tuple and len(ids) <= 2**18:
        # Range-check the frozen prompt in C. Bound the buffer to 1 MiB.
        # Discard the array. Only the original tuple is committed and submitted.
        try:
            array("I", ids)
        except OverflowError:
            return False
        return True
    return min(ids) >= 0 and max(ids) < upper


def _generated_tokens(choice: Any, model: Doc, admission: Doc) -> tuple[Doc, int]:
    """Commit the actual generated sequence, including any suppressed stop ID."""
    raw = choice.token_ids
    require(
        isinstance(raw, Sequence)
        and not isinstance(raw, (str, bytes, bytearray, memoryview))
        and 0 < (size := len(raw)) <= model["output"],
        "invalid generated token sequence",
    )
    # Unusual Sequence implementations must agree with their advertised size.
    ids = list(raw) if type(raw) in (list, tuple) else list(islice(raw, size + 1))
    require(len(ids) == size, "invalid generated token sequence")
    require(_valid_ids(ids, 2**31), "invalid generated token ID")
    stops = set(model["settings"]["stop_ids"])
    stop_id = ids[-1] if ids[-1] in stops else None
    reason = getattr(choice, "stop_reason", None)
    require(
        (not stops or stops.isdisjoint(ids[:-1]))
        and (
            (
                choice.finish_reason == "stop"
                and (reason is None or (type(reason) is int and reason == ids[-1]))
            )
            or (
                choice.finish_reason == "length"
                and len(ids) == model["output"]
                and stop_id is None
                and reason is None
            )
        ),
        "inconsistent token stop evidence",
    )
    return {**admission, "sha256": digest(ids), "stop_id": stop_id}, size


def check_api(engine: Any) -> None:
    require(
        all(
            callable(getattr(engine, k, None))
            for k in ("add_request", "abort_request", "step", "has_unfinished_requests")
        ),
        "vLLM request scheduling API unavailable",
    )


@dataclass(frozen=True, slots=True, init=False)
class Prompt:
    """One immutable prompt and its locally computed commitment."""

    ids: tuple[int, ...]
    rendered: str = field(init=False)

    @classmethod
    def freeze(cls, ids: Sequence[int]) -> "Prompt":
        require(type(ids) in (list, tuple), "invalid prompt token sequence")
        return cls(tuple(ids))

    def matches(self, ids: Any) -> bool:
        # Value equality alone accepts e.g. True or 1.0 in place of 1.
        if type(ids) not in (list, tuple) or len(ids) != len(self):
            return False
        actual = tuple(ids)
        return _integers(actual) and actual == self.ids

    def __init__(self, ids: tuple[int, ...] | array[int]) -> None:
        if type(ids) is array:
            # Only a built-in 32-bit unsigned array yields exact ints in
            # range by construction. Commit its snapshot, never the buffer.
            require(
                ids.typecode == "I" and ids.itemsize == 4,
                "invalid packed prompt tokens",
            )
            ids = tuple(ids)
            require(ids, "invalid prompt token ID")
        elif type(ids) is tuple:
            require(_valid_ids(ids, 2**32), "invalid prompt token ID")
        else:
            raise ValueError("expected frozen prompt tokens")
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "rendered", digest(ids))

    def __len__(self) -> int:
        return len(self.ids)


class Stepper:
    """Own exactly one backend. No other caller may add requests to it."""

    def __init__(self, engine: Any, model: Doc, sampling: Any):
        check_api(engine)
        self.engine = engine
        self.model = deepcopy(model)
        self._live_limits = model
        self.token_evidence = token_evidence_enabled(model)
        self.sampling = sampling
        self.nonce = uuid.uuid4().hex
        self.live: dict[str, Doc] = {}
        self.seen: set[str] = set()
        self._transition = Lock()
        self._drain_required = False
        self._closed = False
        # Only admission, cancellation and completion change the reservation.
        # Keep checking both limits on every decode quantum.
        self._prompt_tokens = 0

    def _release(self, key: str) -> None:
        self._prompt_tokens -= len(self.live.pop(key)["tokens"])

    def require_idle(self) -> None:
        """Reject a nested owner shutdown before it detaches this worker."""
        require(not self._transition.locked(), "reentrant engine transition")

    def _validate(self, adds: list[Doc], cancel: list[str]) -> list[Doc]:
        require(type(cancel) is list, "unknown or repeated cancellation")
        cancelled = set(cancel)
        require(
            len(cancelled) == len(cancel) and cancelled <= self.live.keys(),
            "unknown or repeated cancellation",
        )
        remaining = len(self.live) - len(cancel)
        # A lower live budget must take effect on quiet ticks too. The owner
        # cannot raise a ceiling or change token semantics after startup.
        width = min(self.model["batch_size"], self._live_limits["batch_size"])
        limit = min(self.model["batch_tokens"], self._live_limits["batch_tokens"])
        require(
            type(adds) is list and len(adds) + remaining <= width,
            "too many live requests",
        )
        reserved = self._prompt_tokens + (remaining + len(adds)) * self.model["output"]
        for key in cancel:
            reserved -= len(self.live[key]["tokens"])
        scopes = (
            {v["scope"] for k, v in self.live.items() if k not in cancelled}
            if adds
            else set()
        )
        ids = set()
        prepared = []
        for job in adds:
            fields(job, "id scope tokens")
            require(
                all(
                    isinstance(job[k], str)
                    and re.fullmatch("sha256:[a-f0-9]{64}", job[k])
                    for k in ("id", "scope")
                )
                and job["id"] not in ids
                and job["id"] not in self.seen
                and job["scope"] not in scopes,
                "duplicate or invalid session request",
            )
            scopes.add(job["scope"])
            ids.add(job["id"])
            raw = job["tokens"]
            require(
                type(raw) in (Prompt, list, tuple)
                and 0 < len(raw) <= self.model["context"] - self.model["output"],
                "request exceeds context",
            )
            reserved += len(job["tokens"])
            # Direct callers may supply raw lists. Freeze all of them before
            # committing any cancellation or sending a request to the backend.
            if type(raw) is not Prompt:
                raw = Prompt(tuple(raw))
            # A frozen prompt can still be in a caller-owned job dictionary.
            prepared.append({**job, "tokens": raw})
        require(reserved <= limit, "active token budget exceeded")
        return prepared

    def tick(self, adds: list[Doc], cancel: list[str]) -> Doc:
        # A backend callback must never observe a half-applied transition.
        require(self._transition.acquire(blocking=False), "reentrant engine transition")
        try:
            return self._tick(adds, cancel)
        finally:
            self._transition.release()

    def _tick(self, adds: list[Doc], cancel: list[str]) -> Doc:
        require(not self._closed, "engine is closed")
        require(not self._drain_required, "interrupted transition requires drain")
        adds = self._validate(adds, cancel)
        # Keep our own cancellation order across all backend callbacks.
        cancel = cancel.copy()
        self._drain_required = True
        if cancel:
            self.engine.abort_request(cancel.copy())
            for i in cancel:
                self._release(i)
        for job in adds:
            i = job["id"]
            self.seen.add(i)
            start = time.monotonic_ns()
            # Neither the caller nor the backend owns our admitted prompt.
            tokens = job["tokens"]
            self.live[i] = {**job, "start": start}
            self._prompt_tokens += len(tokens)
            prompt: Doc = {"prompt_token_ids": list(tokens.ids)}
            if self.model["settings"]["cache"]:
                prompt["cache_salt"] = digest([self.nonce, job["scope"]])
            self.engine.add_request(i, prompt, self.sampling)
        if self.token_evidence and adds:
            # This is the worker admission group, not an internal GPU kernel batch.
            cohort = digest(sorted(item["scope"] for item in self.live.values()))
            worker = digest(self.nonce)
            for ordinal, job in enumerate(adds, start=len(self.seen) - len(adds)):
                self.live[job["id"]]["admission"] = {
                    "worker": worker,
                    "ordinal": ordinal,
                    "width": len(self.live),
                    "cohort": cohort,
                }
        done: list[Doc] = []
        # Return on first completion for immediate refill, or yield control
        # after a short decode quantum for deadlines and targeted aborts.
        for _ in range(8):
            if not self.live or done:
                break
            for out in self.engine.step():
                i = out.request_id
                require(
                    i in self.live and out.finished and len(out.outputs) == 1,
                    "unknown, repeated or incomplete engine result",
                )
                item = self.live[i]
                tokens = item["tokens"]
                require(
                    tokens.matches(out.prompt_token_ids),
                    "engine changed prompt tokens",
                )
                choice = out.outputs[0]
                extra: Doc = {}
                if self.token_evidence:
                    extra["tokens"], output_tokens = _generated_tokens(
                        choice, self.model, item["admission"]
                    )
                else:
                    output_tokens = len(choice.token_ids)
                require(
                    choice.finish_reason in ("length", "stop")
                    and output_tokens <= self.model["output"]
                    and "<think>" not in choice.text
                    and "</think>" not in choice.text,
                    "invalid completion or reasoning text",
                )
                done.append(
                    {
                        "id": i,
                        "reply": {
                            **extra,
                            "request_id": i,
                            "input_tokens": len(tokens),
                            "rendered": tokens.rendered,
                            "text": choice.text,
                            "output_tokens": output_tokens,
                            "elapsed_ms": (time.monotonic_ns() - item["start"])
                            // 1_000_000,
                            "finish": choice.finish_reason,
                        },
                    }
                )
                self._release(i)
        require(
            bool(self.live) == self.engine.has_unfinished_requests(),
            "engine did not drain expected requests",
        )
        self._drain_required = False
        return {"done": done, "cancelled": cancel, "active": list(self.live)}

    def _abort_live(self) -> None:
        try:
            self.engine.abort_request(list(self.live))
        except (KeyError, ValueError):
            if not self._drain_required:
                raise
            # An interrupted add, abort or decode can leave a mix of accepted,
            # completed and unknown IDs. A strict backend can reject the entire
            # list. Try each ID once, then require the backend to confirm idle.
            for key in self.live:
                if not self.engine.has_unfinished_requests():
                    break
                try:
                    self.engine.abort_request([key])
                except (KeyError, ValueError):
                    continue

    def close(self) -> None:
        require(self._transition.acquire(blocking=False), "reentrant engine transition")
        try:
            if self._closed:
                return
            if self.live:
                self._abort_live()
            require(not self.engine.has_unfinished_requests(), "vLLM drain incomplete")
            self.live.clear()
            self._prompt_tokens = 0
            self._drain_required = False
            self._closed = True
        except BaseException:
            # A partial abort may have changed the backend. Permit cleanup
            # to retry unknown IDs, but never allow another decode or refill.
            self._drain_required = True
            raise
        finally:
            self._transition.release()
