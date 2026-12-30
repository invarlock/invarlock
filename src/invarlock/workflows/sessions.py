"""Transcript replay. Only the rendered messages cross the inference boundary."""

import hashlib
import re
from typing import Any

from invarlock.evidence_pack_contract import sha256_digest
from invarlock.evidence_pack_json import parse_json_bytes

from . import functions
from .contracts import (
    Doc,
    continuous,
    digest,
    effective_batch_size,
    encode,
    fields,
    native_tools,
    require,
)


def parse(text: str) -> Any:
    try:
        return parse_json_bytes(text.encode(), label="model answer")
    except (ValueError, RecursionError):
        return None


def is_call(value: object, tools: Doc) -> bool:
    """A top-level call field reserves the turn for the enabled tool protocol."""
    return isinstance(value, dict) and "call" in value and any(tools.values())


def transition(state: Doc, tools: Doc, call: Doc) -> Doc:
    after = state.copy()
    key = call.get("key")
    ok = False
    observation = None
    if isinstance(key, str) and key in state:
        if (
            call.get("call") == "get"
            and set(call) == {"call", "key"}
            and key in tools["read"]
        ):
            ok = True
            observation = state[key]
        elif (
            call.get("call") == "set"
            and set(call) == {"call", "key", "value"}
            and key in tools["write"]
            and isinstance(call["value"], str)
            and len(call["value"]) <= 8192
            # JSON may decode an isolated escape that a UTF-8 state cannot retain.
            and not re.search(r"[\ud800-\udfff]", call["value"])
        ):
            ok = True
            after[key] = call["value"]
    before = digest(state)
    return {
        "ok": ok,
        "observation": observation,
        "before": before,
        "after": digest(after) if ok and call["call"] == "set" else before,
        "state": after,
    }


def opening(template: str, v: Doc, *, native: bool = False) -> list[Doc]:
    messages = []
    if template:
        messages.append({"role": "system", "content": template})
    prompt = v["prompt"]
    if native:
        require(
            "functions" in v["tools"] or not any(v["tools"].values()),
            "native tool messages require typed functions",
        )
    elif "functions" in v["tools"]:
        prompt += (
            '\nUse one JSON object {"call":"name","arguments":{...}} per tool turn, '
            "or return the final answer. Available functions "
            + encode(v["tools"]["functions"]).decode()
        )
    elif any(v["tools"].values()):
        prompt += (
            '\nReturn one JSON object {"call":"get","key":...} or {"call":"set","key":...,"value":...} per turn, or the final answer. Permissions '
            + encode(v["tools"]).decode()
        )
    messages.append({"role": "user", "content": prompt})
    return messages


def tool_messages(content: str, effect: Doc) -> list[Doc]:
    """Build only the model-visible part of a simulated exchange."""
    response = {"ok": effect["ok"], "observation": effect["observation"]}
    return [
        {"role": "assistant", "content": content},
        {"role": "user", "content": encode(response).decode()},
    ]


def output_bytes(reply: Doc) -> int:
    """Charge both visible assistant text and verbatim function arguments."""
    size = len(reply["text"].encode())
    if reply["finish"] == "tool_calls":
        size += len((reply["service"]["call"]["content"] or "").encode())
    return size


def _trace_metadata(row: Doc) -> bytes:
    """Compare text separately so it need not be JSON-escaped twice per row."""
    events = [
        {**event, "reply": {**event["reply"], "text": None}} for event in row["events"]
    ]
    return encode({**row, "events": events, "answer": None})


def _full_history(messages: list[Doc]) -> tuple[str, int | None, int]:
    raw = encode(messages)
    # The commitment includes the final newline. The embedded array does not.
    return sha256_digest(raw), None, len(raw) - 1


def _plain_messages(messages: list[Doc]) -> bool:
    return all(
        type(m) is dict
        and len(m) == 2
        and type(m.get("role")) is str
        and type(m.get("content")) is str
        for m in messages
    )


class _History:
    """Extend the canonical JSON array hash only for unchanged string messages."""

    def __init__(self, synthetic: bool) -> None:
        self.messages: list[Doc] = []
        self.partial = hashlib.sha256(b"[")
        self.wire_bytes = 2  # Array delimiters, excluding the final newline.
        self.tokens: int | None = 0 if synthetic else None

    def __deepcopy__(self, memo: dict[int, Any]) -> "_History":
        # A copied session rebuilds its own digest from its own messages.
        return _History(self.tokens is not None)

    def bind(self, messages: list[Doc]) -> tuple[str, int | None, int]:
        n = len(self.messages)
        if messages[:n] != self.messages:
            # A pending response must still bind the current history.
            return _full_history(messages)
        added = messages[n:]
        if added:
            if not _plain_messages(added):
                return _full_history(messages)
            # Keep only a shallow snapshot of immutable strings. Append the
            # interior of the new JSON array, closing a copy for each turn.
            added = [m.copy() for m in added]
            chunk = encode(added, newline=False)
            if n:
                self.partial.update(b",")
            self.partial.update(memoryview(chunk)[1:-1])
            self.wire_bytes += len(chunk) - 2 + int(bool(n))
            if self.tokens is not None:
                self.tokens += sum(2 + len(m["content"].split()) for m in added)
            self.messages.extend(added)
        current = self.partial.copy()
        current.update(b"]\n")
        return "sha256:" + current.hexdigest(), self.tokens, self.wire_bytes


class ReplayOpenings:
    """Bind immutable message contents once within a single review."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._values: dict[
            tuple[bool, tuple[tuple[str, str], ...]], tuple[str, int | None]
        ] = {}

    def bind(self, messages: list[Doc], synthetic: bool) -> tuple[str, int | None]:
        if type(messages) is not list or not _plain_messages(messages):
            return digest(messages), None
        key = synthetic, tuple((m["role"], m["content"]) for m in messages)
        if key not in self._values:
            if len(self._values) >= self.limit:
                self._values.clear()
            count = (
                sum(2 + len(m["content"].split()) for m in messages)
                if synthetic
                else None
            )
            self._values[key] = digest(messages), count
        return self._values[key]


class Session:
    def __init__(
        self,
        identifier: str,
        v: Doc,
        messages: list[Doc],
        limits: Doc,
        model: Doc,
        *,
        role: str = "",
    ):
        self.identifier = identifier
        self.scope = digest([role, identifier]) if continuous(model) else ""
        self.tools = v["tools"]
        self.state = v["initial"].copy()
        self.messages = messages
        self.limits = limits
        self.model = model
        self.events: list[Doc] = []
        self.writes: list[str] = []
        self.answer: str | None = None
        self.stop: str | None = None
        self.invalid = False
        self.tokens = 0
        self.elapsed = 0
        self.size = 0
        self._prefix: _History | None = None
        self.replay_openings: ReplayOpenings | None = None

    @property
    def declarations(self) -> list[Doc] | None:
        return self.tools.get("functions") if native_tools(self.model) else None

    def _bound_prefix(
        self, *, admitting: bool = False
    ) -> tuple[str, int | None, int] | None:
        if self._prefix is None:
            # Admission and apply both bind a fixed opening. During replay
            # only tool sessions can have another turn to reuse the prefix.
            if (
                (not admitting and not any(self.tools.values()))
                or not all(
                    type(m) is dict and type(m.get("content")) is str
                    for m in self.messages
                )
                or sum(len(m["content"]) for m in self.messages) < 1024
            ):
                return None
            self._prefix = _History(self.model["provider"] == "synthetic")
        return self._prefix.bind(self.messages)

    def _history(self) -> tuple[str, int | None]:
        if self.replay_openings is not None and not self.events:
            return self.replay_openings.bind(
                self.messages, self.model["provider"] == "synthetic"
            )
        prefix = self._bound_prefix()
        if prefix is None:
            return digest(self.messages), None
        return prefix[0], prefix[1]

    def scripted_input(self, *, preflight: bool) -> Doc:
        """Bind each count and generation to this session's current messages."""
        # Preflight reads each opening just once and needs no snapshot.
        prefix = None if preflight else self._bound_prefix(admitting=True)
        history, count, _ = prefix or _full_history(self.messages)
        if count is None:
            count = sum(2 + len(m["content"].split()) for m in self.messages)
        return {"input_tokens": count, "rendered": history}

    def admission(self, rendered: str) -> tuple[str, int]:
        """Bind the request and size its exact canonical messages together."""
        history, _, size = self._bound_prefix(admitting=True) or _full_history(
            self.messages
        )
        return self._request_id(history, rendered), size

    def request_id(self, rendered: str) -> str:
        return self._request_id(self._history()[0], rendered)

    def _request_id(self, history: str, rendered: str) -> str:
        return digest([self.scope, len(self.events), history, rendered])

    def _check_tokens(self, reply: Doc) -> None:
        """Check the worker's digest claims without re-tokenizing decoded text."""
        tokens = reply["tokens"]
        fields(tokens, "sha256 stop_id worker ordinal width cohort")
        require(
            all(
                isinstance(tokens[k], str)
                and re.fullmatch(r"sha256:[0-9a-f]{64}", tokens[k])
                for k in ("sha256", "worker", "cohort")
            ),
            "invalid token evidence digest",
        )
        stop = tokens["stop_id"]
        count = reply["output_tokens"]
        require(
            type(count) is int
            and 0 < count <= self.model["output"]
            and (reply["finish"] != "length" or count == self.model["output"]),
            "inconsistent generated token count",
        )
        require(
            stop is None
            or (
                reply["finish"] == "stop"
                and type(stop) is int
                and stop in self.model["settings"]["stop_ids"]
            ),
            "unplanned terminal token",
        )
        width, ordinal = tokens["width"], tokens["ordinal"]
        require(
            type(width) is int
            and 1 <= width <= effective_batch_size(self.model, self.limits)
            and type(ordinal) is int
            and 0 <= ordinal < 2**63
            and (width == 1) == (tokens["cohort"] == digest([self.scope])),
            "invalid worker admission evidence",
        )
        # Each other live request has a nonempty prompt. Even an incomplete
        # capture must leave room for those prompts and all output reserves.
        prompt = reply["input_tokens"]
        require(
            type(prompt) is int
            and prompt > 0
            and prompt + width - 1 + width * self.model["output"]
            <= self.model["batch_tokens"],
            "admission exceeds active token budget",
        )
        if self.events:
            prior = self.events[-1]["reply"]["tokens"]
            require(
                prior["worker"] == tokens["worker"] and prior["ordinal"] < ordinal,
                "session worker or admission order changed",
            )

    def apply(self, reply: Doc, *, witness: object = functions.GENERATE) -> None:
        """Omit the witness only during collection. Replay supplies it or None."""
        self._apply(reply, witness)
        if witness is not functions.GENERATE and witness is not None:
            require("witness" in self.events[-1], "unexpected simulator observation")

    def _apply(self, reply: Doc, witness: object) -> None:
        require(self.stop is None, "turn after terminal event")
        names = "text input_tokens output_tokens elapsed_ms finish rendered"
        service = self.model["provider"] == "hosted_chat"
        if service:
            names += " service"
        if self.scope:
            names += " request_id"
        evidence = (
            (self.model.get("settings") or {}).get("token_evidence") == "sha256-v1"
            and isinstance(reply, dict)
            and reply.get("finish") in ("stop", "length")
        )
        fields(reply, names + " tokens" if evidence else names)
        if evidence:
            self._check_tokens(reply)
        history, count = self._history()
        if self.scope:
            require(
                reply["request_id"] == self._request_id(history, reply["rendered"]),
                "session request identity differs",
            )
        content = reply["text"]
        require(
            isinstance(content, str)
            and all(
                type(reply[k]) is int and reply[k] >= 0
                for k in ("input_tokens", "output_tokens", "elapsed_ms")
            ),
            "invalid generation observation",
        )
        require(
            isinstance(reply["rendered"], str)
            and re.fullmatch(r"sha256:[0-9a-f]{64}", reply["rendered"]),
            "missing rendered input identity",
        )
        require(
            reply["finish"]
            in ("stop", "length", "infrastructure", "cancelled", "context")
            or (reply["finish"] == "tool_calls" and self.declarations is not None)
            or (
                self.scope
                and reply["finish"] == "timeout"
                and self.elapsed + reply["elapsed_ms"] >= 1000 * self.limits["seconds"]
            ),
            "invalid generation stop",
        )
        if service:
            from .hosted import check_turn

            check_turn(self.model, self.messages, reply, self.declarations)
        elif self.model["provider"] == "synthetic":
            if count is None:
                count = sum(2 + len(m["content"].split()) for m in self.messages)
            require(
                reply["rendered"] == history
                and reply["input_tokens"] == count
                and reply["output_tokens"] == len(content.split()),
                "simulated token or history mismatch",
            )
        require(
            (reply["finish"] == "context")
            == (reply["input_tokens"] + self.model["output"] > self.model["context"]),
            "context accounting mismatch",
        )
        event: Doc = {
            "turn": len(self.events),
            "history": history,
            "reply": reply,
        }
        self.events.append(event)
        self.elapsed += reply["elapsed_ms"]
        self.tokens += reply["output_tokens"]
        self.size += output_bytes(reply)
        require(
            reply["output_tokens"] <= self.model["output"]
            and self.size <= self.limits["bytes"]
            and self.tokens <= self.limits["generated"],
            "output exceeds declared reserve",
        )
        if reply["finish"] in ("infrastructure", "cancelled", "context", "timeout"):
            require(
                not content and not reply["output_tokens"],
                "failed turn retained completion",
            )
            self.stop = reply["finish"]
            return
        require(
            0 < reply["input_tokens"] <= self.model["context"] - self.model["output"],
            "silent input truncation or context overflow",
        )
        if self.elapsed > 1000 * self.limits["seconds"] or (
            (self.scope or service) and self.elapsed == 1000 * self.limits["seconds"]
        ):
            self.stop = "timeout"
            return
        if reply["finish"] == "length":
            self.stop = "length"
            return
        if reply["finish"] == "tool_calls":
            marker = reply["service"]["call"]
            call = {"call": marker["name"], "arguments": parse(content)}
        elif (
            native_tools(self.model)
            or not any(self.tools.values())
            or not is_call(call := parse(content), self.tools)
        ):
            self.answer = content
            self.stop = "answer"
            return
        if len(self.events) > self.limits["calls"]:
            self.stop = "call_limit"
            return
        if "functions" in self.tools:
            self.state, effect = functions.transition(
                self.identifier, self.state, self.tools, call, self.events, witness
            )
            self.writes.extend(effect["writes"])
        else:
            effect = transition(self.state, self.tools, call)
            self.state = effect.pop("state")
            if effect["ok"] and call["call"] == "set":
                self.writes.append(call["key"])
        event["effect"] = effect
        self.invalid |= not effect["ok"]
        if reply["finish"] == "tool_calls":
            from .hosted_wire import assistant

            observation = effect["observation"]
            if not effect["ok"] and observation is None:
                observation = {"error": "invalid_call"}
            self.messages.extend(
                [
                    assistant(marker, content),
                    {
                        "role": "tool",
                        "tool_call_id": marker["id"],
                        "content": encode(observation, newline=False).decode(),
                    },
                ]
            )
        else:
            self.messages.extend(tool_messages(content, effect))
        if len(self.events) >= self.limits["turns"]:
            self.stop = "turn_limit"
        elif self.tokens + self.model["output"] > self.limits["generated"]:
            self.stop = "token_limit"

    def record(self) -> Doc:
        require(self.stop is not None, "unterminated session")
        return {
            "id": self.identifier,
            "events": self.events,
            "state": self.state,
            "stop": self.stop,
            "answer": self.answer,
            "writes": self.writes,
            "invalid": self.invalid,
        }

    def replay(self, row: Doc) -> None:
        for event in row["events"]:
            self.apply(event["reply"], witness=event.get("witness"))
        expected = self.record()
        if self.size < 512:
            matches = encode(expected) == encode(row)
        else:
            # apply() validated UTF-8. The answer is a reply string or None.
            # Preserve canonical comparison of all other fields, including
            # numeric types and signed zero.
            matches = (
                "answer" in row
                and expected["answer"] == row["answer"]
                and all(
                    a["reply"]["text"] == b["reply"]["text"]
                    for a, b in zip(expected["events"], row["events"], strict=True)
                )
                and _trace_metadata(expected) == _trace_metadata(row)
            )
        require(matches, "session trace differs from deterministic replay")
