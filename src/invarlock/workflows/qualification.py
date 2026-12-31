"""Recipient-owned, offline schedule comparisons over authenticated workflow packages."""

import re
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

from invarlock.captured_contracts import require_outside
from invarlock.core.runtime_provider.offline_profile import PlanValidator
from invarlock.public_contracts import _load_object_contract

from .contracts import SIDES, Doc, cases, continuous, digest, read, require
from .evidence import _verified_with_trust
from .schedule_comparison import compare_role
from .schedule_facts import schedule_facts

type _Run = tuple[Doc, Doc, Doc]


def requirements_check(policy: Doc) -> None:
    schema = _load_object_contract("workflow_qualification.schema.json")
    error = next(PlanValidator(schema).iter_errors(policy), None)
    require(error is None, "invalid schedule requirements")
    seen: dict[str, Doc] = {}
    approved: set[str] = set()
    for run in policy["runs"]:
        name, kind, against = run["name"], run["kind"], run["against"]
        require(
            re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,63}", name)
            and name not in seen
            and run["trust"]["plan"] not in approved
            and run["limits"].keys() == policy["roles"].keys(),
            "repeated or incomplete schedule declaration",
        )
        ref = kind == "reference"
        if ref:
            require(not seen and against is None, "reference must be first")
        else:
            expected = "reference" if kind == "batch" else "batch"
            require(
                against in seen and seen[against]["kind"] == expected,
                "wrong control for schedule",
            )
        for role, limits in run["limits"].items():
            cap = limits["cap"]
            split = limits["worker_sessions"]
            require(
                (
                    cap == 1
                    and limits["minimum_peak"] == 1
                    and limits["minimum_cohort_changes"] == 0
                )
                if ref
                else (2 <= limits["minimum_peak"] <= cap),
                "insufficient admission requirement",
            )
            require(
                (len(split) > 1) == (kind == "restart"),
                "restart needs explicit worker partitions",
            )
            if not ref:
                other = seen[against]["limits"][role]
                require(
                    kind == "batch" or cap == other["cap"],
                    "control changes concurrency",
                )
                require(
                    sum(split) == sum(other["worker_sessions"]),
                    "different expected number of sessions",
                )
        seen[name] = run
        approved.add(run["trust"]["plan"])


def _design(plan: Doc) -> str:
    # Ignore precisely the requested physical differences. Keep all policy,
    # prompt, reference, tool, judge, checkpoint, environment and budget pins.
    def ordered(items: list[Doc]) -> list[Doc]:
        return sorted(items, key=lambda item: item["id"])

    normalized = {k: v for k, v in plan.items() if k not in ("run_id", *SIDES)}
    for side in SIDES:
        normalized[side] = {k: v for k, v in plan[side].items() if k != "batch_size"}
    normalized["workflows"] = [
        {
            **w,
            "scenarios": [
                {**s, "variants": ordered(s["variants"])}
                for s in ordered(w["scenarios"])
            ],
        }
        for w in ordered(plan["workflows"])
    ]
    return digest(normalized)


def _runtime(run: _Run, role: str, required: Doc, cap: int) -> Doc:
    profile, plan, _ = run
    model = plan[role]
    facts = profile["providers"][role]
    require(
        model["provider"] == "vllm_offline"
        and continuous(model)
        and model["settings"].get("token_evidence") == "sha256-v1"
        and model["batch_size"] == cap
        and all(facts[k] == required[k] for k in ("torch", "cuda", "memory")),
        "unapproved schedule runtime or missing token evidence",
    )
    return {k: v for k, v in facts.items() if k != "model"}


def _observations(run: _Run, role: str, minimum: Doc, limits: Doc) -> Doc:
    facts = schedule_facts(run, role)
    rows = run[2][role]
    max_prompt = max(
        (r["events"][0]["reply"]["input_tokens"] for r in rows.values() if r["events"]),
        default=0,
    )
    multi = sum(len(r["events"]) > 1 for r in rows.values())
    checks = {
        "complete": not facts["incomplete"],
        "sessions": len(rows) >= minimum["minimum_sessions"],
        "multiturn": multi >= minimum["minimum_multiturn"],
        "opening": max_prompt >= minimum["minimum_prompt_tokens"],
        "peak": facts["peak"] >= limits["minimum_peak"],
        "worker_sessions": facts["worker_sessions"] == limits["worker_sessions"],
    }
    return {
        **facts,
        "sessions": len(rows),
        "multiturn": multi,
        "max_prompt_tokens": max_prompt,
        "cap": limits["cap"],
        "unmet": [key for key, ok in checks.items() if not ok],
    }


def _result(changed: bool, unmet: bool) -> str:
    if changed:
        return "changed"
    return "insufficient_evidence" if unmet else "qualified"


def qualify_schedules(requirements: Path, runs: Mapping[str, Path]) -> Doc:
    """Check fresh named controls against a separate, predeclared recipient policy.

    A valid evidence set can reveal drift or lack the requested coverage. This
    decision applies to the named deployment roles and recorded workload only.
    """
    policy = read(requirements, 256 * 1024)
    requirements_check(policy)
    specs = {item["name"]: item for item in policy["runs"]}
    require(runs.keys() == specs.keys(), "missing or unexpected schedule")
    for root in runs.values():
        require_outside(requirements, root)
    reports: Doc = {}
    roles: Doc = {k: {"runs": {}, "comparisons": {}} for k in policy["roles"]}
    identities: set[str] = set()
    workers: set[str] = set()
    design = None
    orders: dict[str, str] = {}

    # At most two cached, verified packages regardless of the number of controls.
    # Re-reading an evicted control also checks its exact review against this pass.
    @lru_cache(maxsize=2)
    def load(name: str) -> _Run:
        profile, store = _verified_with_trust(runs[name], specs[name]["trust"])
        if name in reports:
            require(
                reports[name]["review"] == profile["review"],
                "control changed during verification",
            )
        return profile, store.plan, store.records

    try:
        for name, spec in specs.items():
            run = load(name)
            profile, plan, _ = run
            identity = _design(plan)
            if design is None:
                design = identity
            require(
                identity == design and plan["run_id"] not in identities,
                "mismatched workload, deployment or reused run identity",
            )
            identities.add(plan["run_id"])
            reports[name] = {
                k: profile[k]
                for k in (
                    "review",
                    "plan",
                    "inventory",
                    "policy_result",
                    "owner_decision",
                )
            }
            orders[name] = digest([key for key, *_ in cases(plan)])
            against = spec["against"]
            if against is not None:
                require(
                    (orders[name] != orders[against]) == (spec["kind"] == "reorder"),
                    "declared schedule does not match planned case order",
                )
            for role, required in policy["roles"].items():
                dst = roles[role]
                limit = spec["limits"][role]
                runtime = _runtime(run, role, required, limit["cap"])
                require(dst.setdefault("runtime", runtime) == runtime, "runtime drift")
                obs = _observations(run, role, required, limit)
                require(
                    workers.isdisjoint(obs["worker_ids"]),
                    "reused worker identity across controls",
                )
                workers.update(obs["worker_ids"])
                dst["runs"][name] = obs
                if against is None:
                    continue
                comparison = compare_role(load(against), run, role)
                if (
                    spec["kind"] == "reorder"
                    and obs["order"] == dst["runs"][against]["order"]
                ):
                    obs["unmet"].append("observed_order")
                if comparison["changed_cohorts"] < limit["minimum_cohort_changes"]:
                    obs["unmet"].append("cohort_changes")
                dst["comparisons"][name] = {
                    "against": against,
                    "kind": spec["kind"],
                    **comparison,
                }
    finally:
        load.cache_clear()
    for dst in roles.values():
        changes = dst["comparisons"].values()
        dst["result"] = _result(
            any(c["changed"] for c in changes),
            any(c["incomplete"] for c in changes)
            or any(r["unmet"] for r in dst["runs"].values()),
        )
    statuses = {d["result"] for d in roles.values()}
    return {
        "format": "invarlock/workflow-qualification-result-v1",
        "verified": True,
        "requirements": digest(policy),
        "design": design,
        "result": _result("changed" in statuses, "insufficient_evidence" in statuses),
        "roles": roles,
        "reviews": reports,
        "owner_decision": None,
    }
