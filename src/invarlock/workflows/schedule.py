"""Derive every slot from the ordered plan and, for grading, both frozen sides."""

import hashlib
from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from decimal import Decimal
from fractions import Fraction
from itertools import repeat
from math import ceil
from pathlib import Path
from threading import Event

from invarlock.judge_measurements.statistics import hoeffding_interval

from . import assessments, ratings, software, volumes
from .analysis import forecast
from .contracts import (
    SIDES,
    Doc,
    cases,
    continuous,
    effective_batch_size,
    encode,
    native_tools,
    require,
)
from .count_groups import count_groups
from .opening_capacity import opening_capacity
from .providers import OpeningCounts, Provider, count_inputs, worker
from .sessions import Session, opening, tool_messages, transition
from .storage import compact, load_projected, requires_reservation, row_bytes


def max_service_calls(plan: Doc) -> int:
    """Bound requests for one hosted side, including a final reply after tools."""
    calls = int(plan["limits"]["calls"])
    return sum(
        1 + calls if any(v["tools"].values()) else 1 for _, _, _, v in cases(plan)
    )


def jobs(plan: Doc, role: str, records: Doc) -> list[Doc]:
    from .contracts import digest

    plan_id = ""
    result = []
    for i, w, _, v in cases(plan):
        if role in SIDES:
            result.append({"id": i, "case": v})
            continue
        for side in SIDES:
            answer = records[side][i]["answer"]
            if role == "checks" and v["grade"]["kind"] == "assessment":
                if not plan_id:
                    plan_id = digest(plan)
                result.append(
                    {
                        "id": f"{i}/{side}",
                        "rule": v["grade"],
                        "answer": answer,
                        "request": assessments.request(
                            plan_id, i, side, v, records[side][i]
                        ),
                    }
                )
            if role == "checks" and v["grade"]["kind"] in (
                "defect",
                "repair",
                "project",
            ):
                result.append(
                    {"id": f"{i}/{side}", "rule": v["grade"], "answer": answer}
                )
            if role == "judge" and (rating := w["rating"]):
                people = rating["reviewers"] or [None] * rating["repetitions"]
                if rating["adjudicator"]:
                    people = [*people, rating["adjudicator"]]
                for rep, person in enumerate(people):
                    result.append(
                        {
                            "id": f"{i}/{side}/{rep}",
                            "prompt": ratings.prompt(v, rating["rubric"], answer),
                            "reviewer": person,
                        }
                    )
    return result


def session(plan: Doc, role: str, job: Doc) -> Session:
    if role in SIDES:
        v = job["case"]
        return Session(
            job["id"],
            v,
            opening(plan["template"], v, native=native_tools(plan[role])),
            plan["limits"],
            plan[role],
            role=role,
        )
    messages = [
        {
            "role": "system",
            "content": 'Apply the rubric. Return JSON {"rating": number} between 0 and 1 or {"rating": null} to abstain.',
        },
        {"role": "user", "content": encode(job["prompt"]).decode()},
    ]
    return Session(
        job["id"],
        {"initial": {}, "tools": {}},
        messages,
        {**plan["limits"], "generated": plan[role]["output"]},
        plan[role],
        role=role,
    )


class PageDigest:
    """Hash ordered jobs while sizing one ordinary checkpoint page."""

    def __init__(self) -> None:
        self._hash = hashlib.sha256(b"[")

    def add(self, raw: bytes, *, first: bool) -> None:
        if first:
            self._hash = hashlib.sha256(b"[")
        else:
            self._hash.update(b",")
        # Canonical lines end in LF. Array members do not.
        self._hash.update(memoryview(raw)[:-1])

    def finish(self) -> str:
        current = self._hash.copy()
        current.update(b"]\n")
        return "sha256:" + current.hexdigest()


def pages(
    plan: Doc, role: str, items: list[Doc], binding: PageDigest | None = None
) -> Iterator[list[Doc]]:
    if continuous(plan.get(role)):
        # Durable units are independent of the number of live engine requests.
        for item in items:
            yield [item]
        return
    size = plan[role]["batch_size"] if role != "checks" and plan[role] else 32
    group: list[Doc] = []
    volume = 0
    maximum = min(8 * 1024**2, volumes.page_limit(plan) - 4096)
    serialize = ratings.PromptEncoder().job if role == "judge" else encode
    for item in items:
        raw = serialize(item)
        weight = len(raw) + plan["limits"]["bytes"] + 8192
        if compact(plan):
            weight = max(weight, row_bytes(plan, role, item))
        if group and volume + weight > maximum:
            del raw
            yield group
            group = []
            volume = 0
            # A worker may have run since the lookahead was sized.
            raw = encode(item) if binding is not None else b""
        if binding is not None:
            binding.add(raw, first=not group)
        del raw
        volume += weight
        group.append(item)
        # A full page needs no lookahead. In particular, a batch of one
        # should never encode the next job before a worker can run.
        if len(group) >= size:
            yield group
            group = []
            volume = 0
    if group:
        yield group


def _preflight_groups(plan: Doc, side: str) -> Iterator[list[Session]]:
    items = jobs(plan, side, {})
    if continuous(plan[side]):
        # A count frame carries no generation, admission or checkpoint state.
        yield from count_groups(session(plan, side, item) for item in items)
    else:
        for batch in pages(plan, side, items):
            yield [session(plan, side, item) for item in batch]


def _preflight_forecast(w: Doc, plan: Doc) -> Doc:
    """Check the paired interval at zero. Signed profiles keep the raw forecast."""
    design = forecast(w, plan["family"], plan["alpha"])
    if not w["rating"]:
        return design
    units = design["independent_units"]
    interval = hoeffding_interval(
        repeat(Decimal(0), units),
        lower_bound=Decimal(-1),
        upper_bound=Decimal(1),
        alpha=Decimal(str(design["alpha"])),
        comparisons=design["family"],
    )
    policy = design["policy"]
    # At zero the support and the rounded endpoints are symmetric.
    radius = Fraction(interval.upper)
    status = "insufficient_at_zero_effect"
    if units < policy["minimum_units"]:
        status = "too_few_units"
    elif radius <= Fraction(str(policy["margin"])) and 2 * radius <= Fraction(
        str(policy["maximum_width"])
    ):
        status = "within_limit"
    return {
        **design,
        "raw_precision_status": design["precision_status"],
        "zero_effect_interval": [str(interval.lower), str(interval.upper)],
        "precision_status": status,
    }


def _design(w: Doc, plan: Doc) -> Doc:
    pairs = sum(len(s["variants"]) for s in w["scenarios"])
    r = w["rating"]
    planned = r["repetitions"] + int(bool(r["adjudicator"])) if r else 0
    return {
        **_preflight_forecast(w, plan),
        "meaning": w["meaning"],
        "aggregation": w["aggregation"],
        "pairs": pairs,
        "sessions": 2 * pairs,
        "trials": 2 * pairs * planned,
        "missing_policy": "complete_pairs_required",
        "critical_scenarios": sum(s["critical"] for s in w["scenarios"]),
    }


def _probe_tool_turn(
    engine: Provider, plan: Doc, side: str, check_stopped: Callable[[], None]
) -> None:
    """Check sampled role sensitivity without using case state or handlers."""
    model = plan[side]

    def sample(key: str, value: str) -> tuple[int, str]:
        check_stopped()
        case = {
            "prompt": "Read either color label.",
            "tools": {"read": ["color", "shade"], "write": []},
            "initial": {"color": value, "shade": value},
        }
        probe = session(plan, side, {"id": "tool-probe", "case": case})
        call = {"call": "get", "key": key}
        effect = transition(probe.state, probe.tools, call)
        probe.messages.extend(
            tool_messages(encode(call, newline=False).decode(), effect)
        )
        try:
            (count,) = count_inputs(engine, [probe])
        except (ValueError, RuntimeError) as exc:
            raise ValueError(
                f"could not count synthetic tool follow-up on {side}"
            ) from exc
        require(
            count["input_tokens"] + model["output"] <= model["context"],
            f"synthetic tool follow-up exceeds context on {side}",
        )
        return count["input_tokens"], count["rendered"]

    # Use the same opening throughout. Change exactly one visible field at
    # a time and repeat each scalar count in a different order.
    cases = (("color", "red"), ("shade", "red"), ("color", "tan"))
    first = [sample(*pair) for pair in cases]
    for i in (1, 0, 2):
        require(
            sample(*cases[i]) == first[i],
            f"unstable synthetic tool follow-up on {side}",
        )
    require(
        len({rendered for _, rendered in first}) == len(first),
        f"tokenizer did not distinguish sampled calls and observations on {side}",
    )


def preflight(
    plan_path: Path,
    trust_path: Path,
    *,
    resources: Path | None = None,
    parallel: bool = False,
    probe_tool_turn: bool = False,
) -> Doc:
    """Check opening limits and optionally synthetic tool continuations on CPU."""
    require(type(parallel) is bool, "parallel must be a boolean")
    require(type(probe_tool_turn) is bool, "probe_tool_turn must be a boolean")
    plan, trust, projection = load_projected(plan_path, trust_path)
    return _preflight(
        plan,
        trust,
        projection,
        resources or plan_path.parent,
        parallel,
        probe_tool_turn=probe_tool_turn,
    )


def _preflight(
    plan: Doc,
    trust: Doc,
    projection: Doc,
    root: Path,
    parallel: bool,
    *,
    probe_tool_turn: bool = False,
) -> Doc:
    if requires_reservation(plan):
        require(
            projection["storage_warning"] is None, "insufficient volume reservation"
        )
    from .functions import require_simulator

    for _, _, _, variant in cases(plan):
        if "functions" in variant["tools"]:
            require_simulator(variant)
    probes: list[str] = []
    if probe_tool_turn:
        probes = [side for side in SIDES if plan[side]["provider"] == "vllm_offline"]
        require(bool(probes), "tool probe requires a native deployment")
        require(
            plan["limits"]["calls"]
            and any(any(v["tools"].values()) for _, _, _, v in cases(plan)),
            "tool probe requires an enabled tool workload",
        )
        for side in probes:
            # Even the shortest nonempty call consumes at least one token.
            # Session.apply reserves a full output before a continuation.
            require(
                plan["limits"]["generated"] > plan[side]["output"],
                f"no generation budget for a tool follow-up on {side}",
            )
    check_status = software.preflight(plan, root)
    if plan["judge"]:
        # Validate the image or script before deployment inference. Recheck
        # exact rendered judge prompts after answers have been frozen.
        with worker(plan["judge"], root, "judge", plan["limits"], preflight=True):
            pass
    count = tools = trials = 0
    for _, w, _, v in cases(plan):
        count += 1
        tools += int(any(v["tools"].values()))
        if r := w["rating"]:
            trials += 2 * (r["repetitions"] + int(bool(r["adjudicator"])))
    stop = Event() if parallel else None

    def check_stopped() -> None:
        if stop is not None and stop.is_set():
            raise CancelledError()

    def deployment(side: str) -> Doc:
        check_stopped()
        model = plan[side]
        service = model["settings"] if model["provider"] == "hosted_chat" else None
        max_openings = 0
        totals = []
        openings = OpeningCounts.for_side(plan, side)
        with worker(model, root, side, plan["limits"], preflight=True) as engine:
            if side in probes:
                _probe_tool_turn(engine, plan, side, check_stopped)
            for group in _preflight_groups(plan, side):
                check_stopped()
                sizes = count_inputs(engine, group)
                if service:
                    # Ordinary checkpoint pages cannot share an admission batch.
                    # Bound the width on each page with its actual reservations.
                    counts = [c["input_tokens"] for c in sizes]
                    capacity = opening_capacity(counts, model, len(group))
                    max_openings = max(
                        max_openings, capacity["max_opening_concurrency"]
                    )
                for s, c in zip(group, sizes, strict=True):
                    require(
                        c["input_tokens"] + model["output"] <= model["context"],
                        f"opening exceeds context at {s.identifier}",
                    )
                    if openings is not None:
                        openings.observe(s, c)
                    totals.append(c["input_tokens"])
        tokens = sorted(totals)
        # Fixed inputs get one reply. Validated plans leave a final turn after
        # the last allowed call, subject to the same session token cap.
        limits = plan["limits"]
        output = model["output"]
        tool_cap = min(limits["generated"], (limits["calls"] + 1) * output)
        stats: Doc = {
            "median_tokens": tokens[(len(tokens) - 1) // 2],
            "p95_tokens": tokens[ceil(0.95 * len(tokens)) - 1],
            "above_16384": sum(t > 16384 for t in tokens),
            "max_generated_tokens": (count - tools) * output + tools * tool_cap,
            "materialized_weight_bytes": sum(
                f.stat().st_size for f in (root / side).glob("*.safetensors")
            )
            if model["provider"] == "vllm_offline"
            else None,
            "input_tokens": sum(totals),
            "largest": max(totals),
            "output_reserve": model["output"],
            "context_headroom": model["context"] - model["output"] - max(totals),
            "concurrency": model["batch_size"],
            "effective_concurrency": effective_batch_size(model, plan["limits"]),
            "scheduler": "continuous-v1" if continuous(model) else "batch",
            "checkpoint_unit": "session" if continuous(model) else "batch",
            "active_token_limit": model["batch_tokens"],
            "synthetic": model["provider"] == "synthetic",
            "kv_memory_bytes": None,
        }
        if service:
            # count_inputs returned local request-body bytes plus one fixed
            # allowance per opening. Neither quantity measures service usage.
            overhead = service["input_overhead"]
            require(
                overhead < tokens[0]
                and tokens[-1] <= service["max_request_bytes"] + overhead,
                f"invalid hosted opening request size on {side}",
            )
            stats.update(
                provider=model["provider"],
                input_count_method="request_bytes_plus_overhead",
                input_overhead=overhead,
                opening_request_bytes=sum(totals) - len(totals) * overhead,
                largest_request_bytes=tokens[-1] - overhead,
                max_request_bytes=service["max_request_bytes"],
                max_response_bytes=service["max_response_bytes"],
                max_calls=max_service_calls(plan),
                context=model["context"],
                max_opening_concurrency=max_openings,
            )
        if continuous(model):
            if "continuation_priority" in plan:
                stats["continuation_priority"] = plan["continuation_priority"]
            for name in ("engine_step_tokens", "chunked_prefill", "deep_gemm_warmup"):
                if name in model["settings"]:
                    stats[name] = model["settings"][name]
            stats.update(
                opening_capacity(tokens, model, stats["effective_concurrency"])
            )
        return stats

    if stop is None:
        stats = {side: deployment(side) for side in SIDES}
    else:
        # Each thread owns its worker through cleanup. On failure, let an
        # in-flight exchange meet its existing deadline and start no more pages.
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="preflight") as pool:
            try:
                pending = {side: pool.submit(deployment, side) for side in SIDES}
                for task in as_completed(pending.values()):
                    task.result()
            finally:
                stop.set()
        stats = {side: task.result() for side, task in pending.items()}
    return {
        "format": "invarlock/workflow-preflight-v1",
        "plan": trust["plan"],
        "inventory": trust["inventory"],
        "deployments": stats,
        "software": check_status,
        "workflows": [_design(w, plan) for w in plan["workflows"]],
        "scenarios": sum(len(w["scenarios"]) for w in plan["workflows"]),
        "pairs": count,
        "sessions": 2 * count,
        "tool_variants": tools,
        "fixed_scenarios": sum(
            not any(any(v["tools"].values()) for v in s["variants"])
            for w in plan["workflows"]
            for s in w["scenarios"]
        ),
        "tool_scenarios": sum(
            any(any(v["tools"].values()) for v in s["variants"])
            for w in plan["workflows"]
            for s in w["scenarios"]
        ),
        "trials": trials,
        **projection,
        "session_deadline_seconds": plan["limits"]["seconds"],
        "later_turns": (
            f"Sampled synthetic calls and observations rendered distinctly on {', '.join(probes)}. "
            "Actual turns and remaining budgets checked at admission."
            if probes
            else "counted at admission"
        ),
        "judge_context": "checked on frozen answers" if plan["judge"] else None,
    }
