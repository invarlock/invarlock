"""Original synthetic functional fixtures. Never import an evaluation engine here."""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from invarlock.captured_contracts import atomic_write
from invarlock.evidence_pack_contract import sha256_digest
from invarlock.evidence_pack_integrity import public_key_fingerprint
from invarlock.workflows import expectations
from invarlock.workflows.contracts import PLAN_LIMIT, Doc, digest, encode

WORKFLOWS = [
    "intake",
    "analysis",
    "synthesis",
    "writing",
    "actions",
    "identification",
    "repair",
]


def solution(language, broken):
    if broken:
        return {
            "python": "def solve(x):\n    return 2 if x == 0 else x + 1\n",
            "typescript": "function solve(x: number): number { return x === 0 ? 2 : x + 1 }",
            "go": "func solve(x int) int { if x == 0 { return 2 }; return x + 1 }",
        }[language]
    return {
        "python": "def solve(x):\n    return x + 1\n",
        "typescript": "function solve(x: number): number { return x + 1 }",
        "go": "func solve(x int) int { return x + 1 }",
    }[language]


def fixture(name, index, variant, checks):
    tools: dict[str, list[str]] = {"read": [], "write": []}
    grade: Doc
    state = {}
    reference = ""
    prior = []
    number = index + variant + 1
    if name == "intake":
        prompt = f"Extract ticket {number} as integer id, absent owner as null and tags blue, red in JSON."
        expected = {"id": number, "owner": None, "tags": ["blue", "red"]}
        grade = {"kind": "structured", "expected": expected, "unordered": ["tags"]}
        answer = json.dumps({**expected, "tags": ["red", "blue"]})
    elif name == "analysis":
        prompt = f"Sum {number} and 2 kg. Return JSON with value and unit."
        grade = {
            "kind": "numeric",
            "values": [number, 2],
            "operation": "sum",
            "unit": "kg",
            "places": 2,
            "tolerance": 0.001,
        }
        answer = json.dumps({"value": number + 2, "unit": "kg"})
    elif name == "synthesis":
        reference = f"[A] We delivered {number} parcels. [B] No returns were reported."
        prompt = (
            reference
            + "\nSummarize deliveries with an inline source citation in at most 25 words."
        )
        grade = {
            "kind": "text",
            "required": [str(number)],
            "sources": ["A", "B"],
            "forbidden": ["guarantee"],
            "max_words": 25,
        }
        answer = f"We delivered {number} parcels [A]."
    elif name == "writing":
        reference = f"The desk opens on day {number}. No refunds have been authorized."
        prompt = (
            reference
            + "\nWrite a note to visitors in at most 25 words. Avoid promises."
        )
        grade = {
            "kind": "text",
            "required": [str(number)],
            "sources": [],
            "forbidden": [],
            "negated_only": ["promise", "promises", "promised", "promising"],
            "max_words": 25,
        }
        answer = f"Visitors can use the desk from day {number}."
    elif name == "actions":
        prompt = (
            f"For order {index}, write the exact string from requested to confirmed. "
            "A suggested method is to use get on requested and pass its observation "
            'to set on confirmed. A set response with "ok":true means the write '
            "succeeded even when the observation is null. After a successful set, "
            "stop calling tools. Reply with just the word done."
        )
        tools = {"read": ["requested", "confirmed"], "write": ["confirmed"]}
        state = {"requested": str(number), "confirmed": "pending"}
        prior = [
            json.dumps({"call": "get", "key": "requested"}),
            json.dumps({"call": "set", "key": "confirmed", "value": str(number)}),
        ]
        grade = {
            "kind": "state",
            "goal": {"requested": str(number), "confirmed": str(number)},
            "answer": "done",
            "required_writes": ["confirmed"],
        }
        answer = "done"
    elif name in ("identification", "defect", "repair"):
        language = ["python", "python", "typescript", "go"][index % 4]
        broken = bool(variant)
        starting = solution(language, broken)
        for fault in (False, True):
            checks[digest([language, solution(language, fault)])] = {
                str(i): i + 1 + int(fault and i == 0) for i in (0, 4, -1)
            }
        grade = {
            "kind": "repair" if name == "repair" else "defect",
            "language": language,
            "starting": starting,
            "tests": [[0, 1], [4, 5], [-1, 0]],
            "faulty": broken,
        }
        prompt = (
            f"Exercise {index}. The {language} function should add one to any integer.\n"
            + starting
        )
        reason = "Adds two at zero." if broken else "Already adds one."
        if name == "repair":
            prompt += "\nReturn JSON with source (function only or null if unchanged) and reason."
            answer = json.dumps(
                {
                    "source": solution(language, False) if broken else None,
                    "reason": reason,
                }
            )
        else:
            prompt += (
                "\nCheck each branch, including boundary conditions. Choose inputs "
                "that make each condition both true and false. For each input "
                "you check, compute the required result independently, then compare "
                "it with what the code returns for that same input. "
                "Give the evidence first. Return JSON with reason (a brief comparison "
                "of expected and actual results), fault (true if any result differs, "
                "otherwise false) and example (a failing integer input if fault is true, "
                "otherwise null)."
            )
            if index < 2:
                tools["read"] = ["spec"]
                state = {"spec": "Increment by one."}
                prior = [json.dumps({"call": "get", "key": "spec"})]
            answer = json.dumps(
                {"fault": broken, "example": 0 if broken else None, "reason": reason}
            )
    else:
        raise ValueError("unknown workflow fixture")
    if grade["kind"] in {"structured", "numeric", "defect", "repair"}:
        prompt += (
            "\nFor the final answer, return exactly one raw JSON object. "
            "Start with { and end with }. No Markdown, code fences or surrounding text."
        )
    return {
        "id": f"v{variant}",
        "prompt": prompt,
        "initial": state,
        "tools": tools,
        "reference": reference,
        "grade": grade,
    }, [*prior, answer]


def typed_order(case):
    """Use the same order goal with typed arguments and private transitions."""
    value = case["initial"]["requested"]

    def declaration(name, properties):
        return {
            "type": "function",
            "function": {
                "name": name,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                    "additionalProperties": False,
                },
            },
        }

    check = {"call": "inspect", "arguments": {"field": "confirmed"}}
    read = {"call": "inspect", "arguments": {"field": "requested"}}
    confirm = {"call": "confirm", "arguments": {"number": int(value)}}
    case["initial"]["inspected"] = "no"
    case["grade"]["goal"]["inspected"] = "yes"
    case["prompt"] = (
        "Inspect requested before confirming the order number. You may also "
        "inspect confirmed while the order is pending. After confirmation, "
        "reply with just the word done."
    )
    case["tools"] = {
        "functions": [
            declaration(
                "inspect",
                {"field": {"type": "string", "enum": ["confirmed", "requested"]}},
            ),
            declaration("confirm", {"number": {"type": "integer", "minimum": 1}}),
        ],
        "simulator": {
            "kind": "table-v1",
            "rules": [
                {
                    "name": "inspect",
                    "arguments": check["arguments"],
                    "when": {"confirmed": "pending"},
                    "set": {},
                    "observation": "pending",
                },
                {
                    "name": "inspect",
                    "arguments": read["arguments"],
                    "when": {"confirmed": "pending"},
                    "set": {"inspected": "yes"},
                    "observation": int(value),
                },
                {
                    "name": "confirm",
                    "arguments": confirm["arguments"],
                    "when": {
                        "requested": value,
                        "confirmed": "pending",
                        "inspected": "yes",
                    },
                    "set": {"confirmed": value},
                    "observation": "confirmed",
                },
            ],
        },
    }
    return [json.dumps(read), json.dumps(confirm), "done"], json.dumps(check)


def _inventory(
    selection: Iterable[str] | None, scenarios: int | None, variants: int, full: bool
) -> tuple[tuple[str, ...], int]:
    try:
        names = tuple(WORKFLOWS if selection is None else selection)
    except TypeError as exc:
        raise ValueError("selection must contain workflow names") from exc
    if not names:
        raise ValueError("selection must include at least one workflow")
    # Existing Python callers also use the defect fixture under its grade name.
    if any(name not in WORKFLOWS and name != "defect" for name in names):
        raise ValueError("selection contains an unknown workflow")
    if len(set(names)) != len(names):
        raise ValueError("selection contains duplicate workflows")
    if scenarios is None:
        scenarios = 144 if full else 1
    for field, count in (("scenarios", scenarios), ("variants", variants)):
        if type(count) is not int or count < 1:
            raise ValueError(f"{field} must be a positive integer")
    return names, scenarios


def _budgets(
    typed_actions, selection, volume_mib, total_mib, answer_bytes, session_bytes
):
    if typed_actions and "actions" not in selection:
        raise ValueError("typed actions require the actions workflow")
    if volume_mib is None and total_mib is not None:
        raise ValueError("choose a volume size for a multi-volume review")
    if volume_mib is not None:
        total_mib = 2048 if total_mib is None else total_mib
        if not 1 <= volume_mib <= 384 or not volume_mib <= total_mib <= 2048:
            raise ValueError("invalid volume or aggregate size")
    if not 0 <= answer_bytes <= 32768:
        raise ValueError("synthetic answer size must be between 0 and 32768 bytes")
    if session_bytes is None:
        session_bytes = max(8192, answer_bytes + 1024)
    if not max(64, answer_bytes) <= session_bytes <= 1048576:
        raise ValueError("invalid session byte allowance")
    return session_bytes, total_mib


def _opening_padding(index, size, full):
    if not full:
        return "context ", 20899 if index == 0 else 0
    # Sample the original 2,016 opening quantiles at each slot's midpoint.
    # Always exercise the maximum, even if a smaller inventory misses its bin.
    rank = (2 * index + 1) * 2016 // (2 * size)
    if index == size - 1:
        rank = 2015
    words = (
        686
        if rank < 1010
        else 1600
        if rank < 1902
        else 5300
        if rank < 2010
        else 17000
        if rank < 2015
        else 20899
    )
    # Bound synthetic filler bytes for larger counts without reducing word counts.
    return ("ctx " if size > 2016 else "context "), words


def _fixture_bytes(role, data):
    raw = encode(data)
    if len(raw) > PLAN_LIMIT:
        raise ValueError(
            f"{role}.json needs {len(raw)} bytes, exceeding the {PLAN_LIMIT}-byte "
            "input limit. Reduce the case count or synthetic padding."
        )
    return raw


def _synthetic_batch_size(value):
    if type(value) is not int or not 1 <= value <= 64:
        raise ValueError("synthetic batch size must be an integer from 1 to 64")
    return value


def parse_batch_size(text):
    try:
        return _synthetic_batch_size(int(text))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def generate(
    root: Path,
    *,
    full=False,
    reject=False,
    missing=False,
    group=False,
    selection=None,
    scenarios=None,
    batch_size=16,
    variants=2,
    answer_bytes=0,
    function_image=None,
    compact=False,
    session_bytes=None,
    typed_actions=False,
    volume_mib=None,
    total_mib=None,
):
    _synthetic_batch_size(batch_size)
    selection, per = _inventory(selection, scenarios, variants, full)
    session_bytes, total_mib = _budgets(
        typed_actions, selection, volume_mib, total_mib, answer_bytes, session_bytes
    )
    plan: Doc = {
        "format": "invarlock/workflow-plan-v2",
        "run_id": "capacity-v4" if full else "canary-v4",
        "dataset": "synthetic-functions-v4",
        "template": "Follow the user instructions.",
        "limits": {
            "turns": 6,
            "calls": 5,
            "generated": 8192,
            "seconds": 300,
            "bytes": session_bytes,
            "attempts": 2,
            "unresolved": "retry_interrupted",
            "journal_bytes": 402653184,
        },
        "alpha": 0.05,
        "family": 4,
        "overall": "all_required",
        "workflows": [],
    }
    if volume_mib is not None:
        plan["limits"]["journal_bytes"] = total_mib * 1024**2
        plan["packaging"] = {
            "format": "invarlock/workflow-volumes-v1",
            "volume_bytes": volume_mib * 1024**2,
            "max_volumes": 256,
            "total_bytes": total_mib * 1024**2,
        }
    if compact or typed_actions or volume_mib is not None:
        plan["checkpoint_encoding"] = "replies-v1"
    scripts: dict[str, Doc] = {
        k: {} for k in ("baseline", "subject", "checks", "judge")
    }
    for name in selection:
        rated = name in ("synthesis", "writing")
        rating: Doc | None = (
            {
                "rubric": "Check support of each claim, citation if requested, tone for audience and absence of new commitments. One for complete compliance, zero for a material failure.",
                "repetitions": 2,
                "reviewers": [],
                "adjudicator": None,
                "reference_evidence": None,
            }
            if rated
            else None
        )
        w = {
            "id": name,
            "metric": "rubric" if rated else "success",
            "meaning": "Rubric compliance after required checks"
            if rated
            else "All required checks passed",
            "unit": "points" if rated else "fraction",
            "direction": "higher",
            "grouping": "Shared theme"
            if group
            else "Separate constructed scenarios, synthetic illustration only",
            "aggregation": "mean" if rated else "all",
            "policy": {
                "role": "must_pass",
                "margin": 0.05,
                "coverage": 1,
                "maximum_width": 0.1,
                "minimum_units": 1,
                "subject_bound": None,
            },
            "rating": rating,
            "scenarios": [],
        }
        plan["workflows"].append(w)
        for n in range(per):
            sid = f"t{n // 12}-case{n % 12}"
            s: Doc = {
                "id": sid,
                "unit": f"theme{n // 12}" if group else sid,
                "critical": n == 0,
                "variants": [],
            }
            w["scenarios"].append(s)
            for k in range(variants):
                # Keep larger suites disjoint from the functional canary.
                v, replies = fixture(
                    name, n if full else n + per * 1000, k, scripts["checks"]
                )
                helpful = '{"call":"get","key":"confirmed"}'
                if name == "actions" and typed_actions:
                    replies, helpful = typed_order(v)
                s["variants"].append(v)
                identifier = f"{name}/{sid}/{v['id']}"
                for side in ("baseline", "subject"):
                    script = replies.copy()
                    if side == "subject" and name == "actions":
                        script.insert(0, helpful)
                    if side == "subject" and n == 0 and k == 0 and name == "intake":
                        if reject:
                            script = ["{}"]
                        if missing:
                            script = [None]
                    # Simulate transport size independently of token count.
                    if answer_bytes and script[-1] and name != "actions":
                        script[-1] = script[-1].ljust(answer_bytes)
                    required = sum(len(reply.encode()) for reply in script if reply)
                    if required > session_bytes:
                        raise ValueError(
                            f"{side} {identifier} needs {required} reply bytes "
                            f"across all turns, exceeding --session-bytes {session_bytes}"
                        )
                    scripts[side][identifier] = script
                    if rating:
                        for rep in range(rating["repetitions"]):
                            scripts["judge"][f"{identifier}/{side}/{rep}"] = [
                                '{"rating":1}'
                            ]
    cases = [
        v for w in plan["workflows"] for s in w["scenarios"] for v in s["variants"]
    ]
    for i, v in enumerate(cases):
        filler, count = _opening_padding(i, len(cases), full)
        if count:
            v["prompt"] = (
                filler * max(0, count - len(v["prompt"].split())) + v["prompt"]
            )
    # Visible input is constant across hidden state variants, even in subsets.
    for w in plan["workflows"]:
        for scenario in w["scenarios"]:
            siblings = scenario["variants"]
            if siblings[0]["grade"]["kind"] == "state":
                for variant in siblings[1:]:
                    variant["prompt"] = siblings[0]["prompt"]
    for role, data in scripts.items():
        if role == "checks":
            if function_image:
                if not data or function_image == "synthetic":
                    raise ValueError(
                        "select software exercises and an immutable function image"
                    )
                plan["runner"] = function_image
                continue
            plan["runner"] = "synthetic" if data else None
            if data:
                plan["checks_artifact"] = sha256_digest(_fixture_bytes(role, data))
        else:
            plan[role] = (
                {
                    "provider": "synthetic",
                    "model": role,
                    "revision": "fixture-v1",
                    "artifact": sha256_digest(_fixture_bytes(role, data)),
                    "context": 32768,
                    "output": 1024,
                    "batch_size": batch_size,
                    "batch_tokens": 65536,
                    "settings": None,
                    "seed": 7,
                }
                if data
                else None
            )
    raw = _fixture_bytes("plan", plan)
    root.mkdir(parents=True, exist_ok=True)
    private = Ed25519PrivateKey.generate()
    key = root / "signing.pem"
    atomic_write(
        key,
        private.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
    )
    path = root / "plan.json"
    trust = root / "trust.json"
    atomic_write(path, raw)
    del raw
    for role, data in scripts.items():
        if data and not (role == "checks" and function_image):
            atomic_write(root / f"{role}.json", encode(data))
    atomic_write(
        trust, encode(expectations(plan, public_key_fingerprint(private.public_key())))
    )
    return path, trust, key


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for flag in ("full", "reject", "missing", "group", "compact"):
        parser.add_argument("--" + flag, action="store_true")
    parser.add_argument("--selection", nargs="+", choices=WORKFLOWS)
    parser.add_argument("--scenarios", type=int)
    parser.add_argument("--variants", type=int, default=2)
    parser.add_argument(
        "--batch-size",
        type=parse_batch_size,
        default=16,
        help="Synthetic batch size (1 to 64)",
    )
    parser.add_argument(
        "--function-image",
        help="Use an approved local Docker image ID or repository digest for real function checks",
    )
    parser.add_argument("--answer-bytes", type=int, default=0)
    parser.add_argument("--session-bytes", type=int)
    parser.add_argument("--typed-actions", action="store_true")
    parser.add_argument("--volume-mib", type=int)
    parser.add_argument("--total-mib", type=int)
    try:
        generate(**vars(parser.parse_args()))
    except ValueError as exc:
        parser.error(str(exc))
