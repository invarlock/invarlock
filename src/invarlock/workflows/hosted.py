"""Explicit, single-attempt service collection and offline observation checks."""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path

from . import hosted_wire
from .contracts import (
    SIDES,
    Doc,
    digest,
    fields,
    native_tools,
    read,
    require,
    sha256_digest,
)
from .sessions import Session, output_bytes


def receipt(model: Doc) -> Doc:
    settings = model["settings"]
    return {
        "model": digest(model),
        "service": digest(settings),
        "profile": settings["profile"],
    }


def authorize(plan: Doc, plan_id: str, role: str, path: Path) -> int:
    """Require separate permission for this exact plan and side before dispatch."""
    from .schedule import jobs, max_service_calls, session

    permit = read(path, 4096)
    fields(permit, "format plan side max_calls")
    maximum = max_service_calls(plan)
    require(
        role in SIDES
        and permit["format"] == "invarlock/workflow-service-permit-v1"
        and permit["plan"] == plan_id
        and permit["side"] == role
        and type(permit["max_calls"]) is int
        and maximum <= permit["max_calls"],
        "service permit or request limit does not cover this stage",
    )
    # Single-stage collection does not require a prior CLI preflight. Check
    # even the last opening before any paid request in this invocation.
    model = plan[role]
    for job in jobs(plan, role, {}):
        current = session(plan, role, job)
        size = hosted_wire.admission(model, current.messages, current.declarations)[
            "input_tokens"
        ]
        require(
            size + model["output"] <= model["context"], "hosted opening exceeds context"
        )
    return maximum


def check_turn(
    model: Doc, messages: list[Doc], reply: Doc, functions: list[Doc] | None = None
) -> None:
    """Replay the visible request. The signer vouches for the service observations."""
    count = hosted_wire.admission(model, messages, functions)
    require(
        reply["rendered"] == count["rendered"], "hosted request differs from history"
    )
    context = count["input_tokens"] + model["output"] > model["context"]
    require((reply["finish"] == "context") == context, "hosted admission differs")
    meta = reply["service"]
    if reply["finish"] in ("stop", "length", "tool_calls"):
        if reply["finish"] == "tool_calls":
            fields(meta, "response completion_id call")
            require(native_tools(model) and functions, "unexpected hosted tool call")
            hosted_wire.check_call(messages, meta["call"], reply["text"], model=model)
        else:
            fields(meta, "response completion_id")
        require(
            all(
                type(v) is str and re.fullmatch(r"sha256:[0-9a-f]{64}", v)
                for v in (meta["response"], meta["completion_id"])
            )
            and 0 < reply["input_tokens"] <= count["input_tokens"]
            and 0 < reply["output_tokens"] <= model["output"]
            and (reply["finish"] != "stop" or reply["text"].strip())
            and output_bytes(reply) <= model["settings"]["max_response_bytes"],
            "invalid hosted service observation",
        )
    else:
        require(
            meta is None
            and reply["input_tokens"] == (count["input_tokens"] if context else 0)
            and (not context or reply["elapsed_ms"] == 0),
            "invalid noncompletion usage",
        )


def observed_reply(model: Doc, raw: bytes, rendered: str, elapsed_ms: int) -> Doc:
    """Decode one received body without dispatching or applying any tool effect."""
    body = hosted_wire.parse_response(model, raw)
    observation = {k: body.pop(k) for k in ("response", "completion_id")}
    if "call" in body:
        observation["call"] = body.pop("call")
    return {
        **body,
        "rendered": rendered,
        "elapsed_ms": elapsed_ms,
        "service": observation,
    }


class Hosted:
    """Preflight needs no credentials. A fresh collection needs its own allowance."""

    def __init__(
        self, model: Doc, allowance: int = 0, prior: set[tuple[str, str]] | None = None
    ):
        self.model = model
        self.receipt = receipt(model)
        self.remaining = allowance
        self.seen = set(prior or ())
        self.entries: list[Doc] = []
        if allowance:
            from .hosted_transport import check_access

            check_access(model["settings"]["service"])

    def call(self, sessions: list[Session], op: str) -> list[Doc]:
        require(op == "count", "service generation requires an admitted page")
        return [
            hosted_wire.admission(self.model, s.messages, s.declarations)
            for s in sessions
        ]

    def _exchange(self, wire: bytes, timeout: float, entry: Doc) -> Doc:
        from .hosted_transport import post

        settings = self.model["settings"]
        start = time.monotonic_ns()
        try:
            raw = post(
                settings["service"],
                wire,
                timeout_seconds=timeout,
                max_response_bytes=settings["max_response_bytes"],
            )
        except Exception:
            entry["status"] = "transport_error"
            raise
        elapsed = (time.monotonic_ns() - start + 999_999) // 1_000_000
        entry["status"] = "invalid_response"
        reply = observed_reply(self.model, raw, entry["rendered"], elapsed)
        entry["status"] = "uncertain"
        return reply

    def _consume(
        self, session: Session, reply: Doc, entry: Doc, *, drain: bool = False
    ) -> None:
        identity = (
            self.model["settings"]["service"],
            reply["service"]["completion_id"],
        )
        try:
            require(identity not in self.seen, "repeated service completion")
            self.seen.add(identity)
            if drain:
                # An earlier fault has stopped this page. Validate later
                # replies without calling any more tool handlers.
                check_turn(self.model, session.messages, reply, session.declarations)
                require(
                    session.size + output_bytes(reply) <= session.limits["bytes"]
                    and session.tokens + reply["output_tokens"]
                    <= session.limits["generated"],
                    "output exceeds declared reserve",
                )
            else:
                session.apply(reply)
        except Exception:
            entry.update(status="rejected", reply=None)
            raise
        entry.update(status="observed", reply=reply)

    def _entry(self, session: Session, wire: bytes) -> Doc:
        entry: Doc = {
            "id": session.identifier,
            "turn": len(session.events) + 1,
            "rendered": sha256_digest(wire),
            "status": "uncertain",
            "reply": None,
        }
        self.entries.append(entry)
        return entry

    def interrupted(self) -> list[Doc]:
        from .storage import _reply

        return [
            {**e, "reply": _reply(e["reply"]) if e["reply"] is not None else None}
            for e in self.entries
        ]

    def run(self, sessions: list[Session]) -> None:
        """Complete one signed admission, with at most one in-flight turn per slot."""
        model = self.model
        settings = model["settings"]
        self.entries = []
        pending = sessions.copy()
        while pending:
            # Prepare the entire cohort first. No fresh cohort may start after
            # an uncertain outcome. Concurrent calls already issued must drain.
            batch: list[tuple[Session, bytes, float]] = []
            budget = 0
            for s in pending:
                wire = hosted_wire.request(model, s.messages, s.declarations)
                proxy = len(wire) + settings["input_overhead"]
                reserve = proxy + model["output"]
                if reserve > model["context"]:
                    s.apply(
                        {
                            "rendered": sha256_digest(wire),
                            "input_tokens": proxy,
                            "output_tokens": 0,
                            "finish": "context",
                            "service": None,
                            "text": "",
                            "elapsed_ms": 0,
                        }
                    )
                elif (
                    budget + reserve <= model["batch_tokens"]
                    and len(batch) < model["batch_size"]
                ):
                    remaining = s.limits["seconds"] - s.elapsed / 1000
                    require(remaining > 0, "hosted session deadline reached")
                    batch.append((s, wire, min(remaining, settings["timeout_seconds"])))
                    budget += reserve
            if batch:
                require(len(batch) <= self.remaining, "service allowance exhausted")
                self.remaining -= len(batch)
                if len(batch) == 1:
                    s, wire, timeout = batch[0]
                    entry = self._entry(s, wire)
                    reply = self._exchange(wire, timeout, entry)
                    self._consume(s, reply, entry)
                else:
                    with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                        pending_calls = []
                        for s, wire, timeout in batch:
                            entry = self._entry(s, wire)
                            future = pool.submit(
                                copy_context().run,
                                self._exchange,
                                wire,
                                timeout,
                                entry,
                            )
                            pending_calls.append((s, future, entry))
                        failure: Exception | None = None
                        for s, future, entry in pending_calls:
                            try:
                                self._consume(
                                    s, future.result(), entry, drain=failure is not None
                                )
                            except Exception as exc:
                                if failure is None:
                                    failure = exc
                        if failure is not None:
                            raise failure
            require(
                batch or any(s.stop for s in pending), "no session fits the scheduler"
            )
            pending = [s for s in pending if not s.stop]
