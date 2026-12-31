"""Case-local function permissions and deterministic, offline tool transitions."""

import re
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from typing import Any

from invarlock.core.runtime_provider.offline_profile import PlanValidator

from .contracts import Doc, digest, encode, fields, require

type Handler = Callable[[str, str, list[Doc], str, Doc], Doc]
_HANDLERS: ContextVar[dict[str, Handler]] = ContextVar("workflow_simulators")
GENERATE = object()


def _pin(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch("sha256:[0-9a-f]{64}", value))


@contextmanager
def simulator(identity: str, handler: Handler) -> Iterator[None]:
    """Bind an independently trusted, pure local simulation for this context.

    The caller authenticates the implementation. No path, code or import name is
    read from a plan or an evidence bundle. Each step must reconstruct its own
    state from the fixture and preceding calls, including on interrupted retries.
    """
    current = _HANDLERS.get({})
    require(
        _pin(identity) and callable(handler) and identity not in current,
        "invalid or duplicate simulator registration",
    )
    token = _HANDLERS.set({**current, identity: handler})
    try:
        yield
    finally:
        _HANDLERS.reset(token)


def require_simulator(v: Doc) -> None:
    spec = v["tools"].get("simulator", {})
    if spec.get("kind") == "operator-v1":
        require(
            spec["identity"] in _HANDLERS.get({}),
            "operator simulator unavailable",
        )


def _check_bounds(schema: Doc) -> None:
    for lo, hi in (
        ("minimum", "maximum"),
        ("minItems", "maxItems"),
        ("minLength", "maxLength"),
    ):
        if lo in schema and hi in schema:
            require(schema[lo] <= schema[hi], "empty function argument range")
    if "items" in schema:
        _check_bounds(schema["items"])


def _arguments(tools: Doc, call: Doc) -> bool:
    if set(call) != {"call", "arguments"} or not isinstance(call["arguments"], dict):
        return False
    # The JSON decoder admits escaped unpaired surrogates. Reject these before
    # the callback, since a canonical UTF-8 request could never retain them.
    try:
        encode(call)
    except (ValueError, RecursionError):
        return False
    # Only the closed, reference-free schema subset admitted by the plan is used.
    return any(
        f["name"] == call["call"]
        and PlanValidator(f["parameters"]).is_valid(call["arguments"])
        for f in (d["function"] for d in tools["functions"])
    )


def _table_keys(tools: Doc, initial: Doc) -> set[str]:
    # One bit per rule (at most 256). Track prior calls separately from
    # state assignments so the same state may guard different calls.
    prior: dict[str, int] = defaultdict(int)
    present: dict[str, int] = defaultdict(int)
    matching: dict[tuple[str, str], int] = defaultdict(int)
    writable = set()
    for index, rule in enumerate(tools["simulator"]["rules"]):
        call = {"call": rule["name"], "arguments": rule["arguments"]}
        require(_arguments(tools, call), "transition outside declared function")
        when = rule["when"]
        require(
            when.keys() | rule["set"].keys() <= initial.keys()
            and len(encode(rule["observation"])) <= 16384,
            "undeclared transition key or oversized observation",
        )
        identity = digest(call)
        bit = 1 << index
        conflicts = 0
        for key, value in when.items():
            # A missing key is a wildcard. Only a prior guard that names
            # this key with a different value conflicts on it.
            conflicts |= present[key] & ~matching[key, value]
            present[key] |= bit
            matching[key, value] |= bit
        require(
            not (prior[identity] & ~conflicts),
            "ambiguous function transition",
        )
        prior[identity] |= bit
        writable.update(rule["set"])
    return writable


def validate(v: Doc) -> None:
    """Check semantic constraints after closed plan schema validation."""
    tools, initial = v["tools"], v["initial"]
    names: set[str] = set()
    for item in tools["functions"]:
        fn = item["function"]
        params = fn["parameters"]
        require(
            fn["name"] not in names
            and set(params.get("required", [])) <= params["properties"].keys(),
            "duplicate function or undefined parameter",
        )
        names.add(fn["name"])
        for schema in params["properties"].values():
            _check_bounds(schema)
    require(len(encode(tools["functions"])) <= 262144, "oversized declarations")
    operator = tools["simulator"]["kind"] == "operator-v1"
    if operator:
        fields(initial, "fixture state")
        require(all(map(_pin, initial.values())), "invalid operator fixture or state")
        writable = {"state"}
    else:
        writable = _table_keys(tools, initial)
    rule = v["grade"]
    if rule["kind"] == "state":
        goal = rule["goal"]
        require(
            goal.keys() == initial.keys()
            and set(rule["required_writes"]) <= writable
            and all(goal[k] == initial[k] for k in initial.keys() - writable)
            and (not operator or _pin(goal["state"])),
            "unreachable function goal",
        )


def calls(row: Doc) -> list[Doc]:
    """Ordered requests dispatched to a typed simulator with their responses."""
    return [
        {
            "name": effect["name"],
            "arguments": effect["arguments"],
            "response": effect["observation"],
        }
        for event in row["events"]
        if (effect := event.get("effect")) and "name" in effect
    ]


def _operator(
    slot: str,
    state: Doc,
    tools: Doc,
    history: list[Doc],
    call: Doc,
    witness: object,
) -> Doc:
    spec = tools["simulator"]
    handler = _HANDLERS.get({}).get(spec["identity"])
    observed = None
    if witness is not GENERATE:
        fields(witness, "ok observation state binding")
        observed = witness
    if handler is not None:
        result = deepcopy(
            handler(
                slot,
                state["fixture"],
                deepcopy(history),
                call["call"],
                deepcopy(call["arguments"]),
            )
        )
        fields(result, "ok observation state")
    else:
        require(observed is not None, "operator simulator unavailable")
        assert isinstance(observed, dict)
        result = {k: observed[k] for k in ("ok", "observation", "state")}
    require(
        type(result["ok"]) is bool
        and _pin(result["state"])
        and (result["ok"] or result["state"] == state["state"]),
        "invalid simulator state transition",
    )
    used = len(encode(result["observation"])) + sum(
        len(encode(prior["response"])) for prior in history
    )
    require(used <= spec["observation_bytes"], "tool observation budget exceeded")
    result["binding"] = digest([slot, tools, state, history, call, result])
    if observed is not None:
        require(encode(result) == encode(observed), "simulator observation mismatch")
    return result


def transition(
    slot: str,
    state: Doc,
    tools: Doc,
    call: Doc,
    events: list[Doc],
    witness: object,
) -> tuple[Doc, Doc]:
    """Apply a single authorized call, preserving invalid attempts without effects."""
    after = state.copy()
    event = events[-1]
    effect: Doc = {
        "ok": False,
        "observation": None,
        "before": digest(state),
        "writes": [],
    }
    if _arguments(tools, call):
        spec = tools["simulator"]
        if spec["kind"] == "operator-v1":
            result = _operator(
                slot, state, tools, calls({"events": events}), call, witness
            )
            event["witness"] = result
            effect.update(ok=result["ok"], observation=result["observation"])
            if result["state"] != state["state"]:
                after["state"] = result["state"]
                effect["writes"] = ["state"]
        else:
            for rule in spec["rules"]:
                if (
                    rule["name"] == call["call"]
                    # Filter first, then check canonical bytes. Python equality
                    # alone would accept e.g. 0, 0.0 and -0.0 interchangeably.
                    and rule["arguments"] == call["arguments"]
                    and rule["when"].items() <= state.items()
                    and encode(rule["arguments"]) == encode(call["arguments"])
                ):
                    after.update(rule["set"])
                    effect.update(
                        ok=True,
                        observation=deepcopy(rule["observation"]),
                        writes=sorted(rule["set"]),
                    )
                    break
        if effect["ok"] or "witness" in event:
            effect.update(name=call["call"], arguments=call["arguments"])
    effect["after"] = digest(after) if effect["writes"] else effect["before"]
    return after, effect
