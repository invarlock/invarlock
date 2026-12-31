"""Versioned plan and external expectations for disjoint session comparisons."""

import re
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from jsonschema.protocols import Validator

from invarlock.captured_contracts import (
    authenticate_manifest,
    json_object,
    manifest_signature,
    read_file,
)
from invarlock.evidence_pack_contract import canonical_json_bytes as encode
from invarlock.evidence_pack_contract import sha256_digest
from invarlock.evidence_pack_integrity import public_key_fingerprint
from invarlock.public_contracts import _load_object_contract

from .plan_schema import plan_validator

type Doc = dict[str, Any]
type Case = tuple[str, Doc, Doc, Doc]
SIDES = ("baseline", "subject")
PLAN_V2 = "invarlock/workflow-plan-v2"
MIB = 1024**2
FUNCTION_BYTES = 64 * 1024
CALL_METADATA_BYTES = 768
PLAN_LIMIT = 64 * MIB
PAGE_LIMIT = 16 * MIB
TOTAL_LIMIT = 384 * MIB
ROLES = (*SIDES, "checks", "judge")


def continuous(model: Doc | None) -> bool:
    return bool(
        model and (model.get("settings") or {}).get("scheduler") == "continuous-v1"
    )


def native_tools(model: Doc) -> bool:
    return model.get("provider") == "hosted_chat" and (
        (model.get("settings") or {}).get("profile") == "openrouter-tools-v1"
    )


def call_metadata_bytes(model: Doc) -> int:
    """Preserve the original per-call reservation and page grouping when omitted."""
    return int(model["settings"].get("max_call_metadata_bytes", CALL_METADATA_BYTES))


def wide_ticks(model: Doc) -> bool:
    """Wide continuous workers use bounded Base64 text on the private pipe."""
    return continuous(model) and model["batch_size"] > 64


def count_window(width: int) -> int:
    """Maximum live and waiting turns in the continuous scheduler."""
    return 2 * width


def effective_batch_size(model: Doc, limits: Doc) -> int:
    width = int(model["batch_size"])
    if not continuous(model):
        return width
    # All requests may finish together. Reserve the existing framing and
    # per-reply allowances, including any stop and token commitments.
    size = int(limits["bytes"])
    text_bytes = 4 * ((size + 2) // 3) if wide_ticks(model) else 6 * size
    return min(width, (PAGE_LIMIT - 65536) // (text_bytes + 2048))


def require(condition: object, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def function_payload(source: str, *, replay: bool = False) -> bytes:
    """Bound the actual wire bytes. Older images read one extra byte in full."""
    data = source.encode()
    limit = FUNCTION_BYTES + 1 if replay else FUNCTION_BYTES
    require(len(data) <= limit, f"function source exceeds {limit} UTF-8 bytes")
    return data


def fields(value: Any, names: str) -> None:
    require(
        isinstance(value, dict) and set(value) == set(names.split()),
        "unsupported workflow fields",
    )


def digest(value: object) -> str:
    return sha256_digest(encode(value))


def read(path: Path, limit: int = PLAN_LIMIT) -> Doc:
    return json_object(read_file(path, limit), path.name, canonical=False)


def _signing_body(value: Doc, key: Ed25519PrivateKey) -> Doc:
    return {
        **value,
        "signing_key_fingerprint": public_key_fingerprint(key.public_key()),
    }


def signed(value: Doc, key: Ed25519PrivateKey) -> Doc:
    body = _signing_body(value, key)
    return {"body": body, "signature": manifest_signature(encode(body), key)}


def signed_bytes(value: Doc, key: Ed25519PrivateKey) -> bytes:
    """Frame the exact body we signed without serializing its rows twice."""
    payload = encode(_signing_body(value, key))
    signature = manifest_signature(payload, key)
    # Both values are canonical objects. Only the outer envelope retains
    # its LF. The two fixed fields are already in canonical order.
    return b"".join(
        (
            b'{"body":',
            memoryview(payload)[:-1],
            b',"signature":',
            encode(signature, newline=False),
            b"}\n",
        )
    )


class CheckpointWire(NamedTuple):
    raw: bytes
    name: str


def authenticate(value: Doc | CheckpointWire, signer: str) -> Doc:
    raw = None
    if isinstance(value, CheckpointWire):
        raw = value.raw
        require(type(raw) is bytes, "immutable checkpoint bytes required")
        value = json_object(raw, value.name)
    fields(value, "body signature")
    body = value["body"]
    require(
        isinstance(body, dict) and body.get("signing_key_fingerprint") == signer,
        "unexpected workflow signer",
    )
    signature = encode(value["signature"])
    if raw is None:
        payload = encode(body)
    else:
        # json_object has already checked every byte against canonical JSON.
        # With exactly these two ordered fields the signed body is the interior
        # between the fixed prefix and the canonical signature. Restore its LF.
        prefix = b'{"body":'
        suffix = b',"signature":' + signature[:-1] + b"}\n"
        require(
            raw.startswith(prefix) and raw.endswith(suffix),
            "noncanonical checkpoint envelope",
        )
        payload = b"".join((memoryview(raw)[len(prefix) : -len(suffix)], b"\n"))
    require(
        authenticate_manifest(body, payload, signature) == signer,
        "invalid signature",
    )
    assert isinstance(body, dict)
    return body


def cases(plan: Doc) -> Iterator[Case]:
    for w in plan["workflows"]:
        for s in w["scenarios"]:
            for v in s["variants"]:
                yield "/".join((w["id"], s["id"], v["id"])), w, s, v


def inventory(plan: Doc) -> str:
    return digest(
        [{"id": i, "unit": s["unit"], "case": digest(v)} for i, _, s, v in cases(plan)]
    )


def expectations(plan: Doc, signer: str) -> Doc:
    """Freeze independently reviewed inputs before any side starts."""
    return _expectations(plan, signer, digest(plan))


def _expectations(plan: Doc, signer: str, plan_digest: str) -> Doc:
    return {
        "format": "invarlock/workflow-trust-v1",
        "plan": plan_digest,
        "inventory": inventory(plan),
        "signer": signer,
    }


@cache
def _schema() -> Validator:
    return plan_validator(_load_object_contract("workflow_plan.schema.json"))


@cache
def _hosted_schema() -> Validator:
    return _schema().evolve(schema={"$ref": "#/$defs/hosted_model"})


def validate_hosted_model(model: Doc) -> None:
    """Check a detached service configuration before constructing any request."""
    require(_hosted_schema().is_valid(model), "invalid hosted chat model")
    _validate_model(model)


def _validate_model(model: Doc) -> None:
    """Apply cross-field constraints after the provider's closed schema."""
    require(
        model["output"] < model["context"] <= model["batch_tokens"],
        "invalid model context or admission budget",
    )
    if model["provider"] == "hosted_chat":
        require(
            model["artifact"] == digest(model["settings"]),
            "hosted service settings digest mismatch",
        )
        if native_tools(model):
            require(
                call_metadata_bytes(model) <= model["settings"]["max_response_bytes"],
                "call metadata reserve exceeds hosted response limit",
            )
    elif model["provider"] == "vllm_offline":
        from invarlock.core.runtime_provider.offline_profile import validate_model

        validate_model(model)


def validate_machine_member(member: Doc) -> None:
    """Apply the plan's exact member contract to a detached masked assignment."""
    validator = _schema().evolve(schema={"$ref": "#/$defs/machine_member"})
    require(validator.is_valid(member), "invalid machine panel member")


def validate_machine_panel(plan: Doc, collector: str) -> None:
    """Check the external grader roster against every workflow and signing role."""
    if "machine_panel" not in plan:
        return
    panel = plan["machine_panel"]
    require(
        plan["format"] == PLAN_V2
        and plan.get("checkpoint_encoding") == "replies-v1"
        and plan["judge"] is None
        and _schema().evolve(schema={"$ref": "#/$defs/machine_panel"}).is_valid(panel),
        "machine panel requires compact v2 without a local judge",
    )
    scheduled: set[str] = set()
    for workflow in plan["workflows"]:
        if rating := workflow["rating"]:
            require(rating["reviewers"], "machine panel requires assigned reviewers")
            scheduled.update(rating["reviewers"])
            if rating["adjudicator"]:
                scheduled.add(rating["adjudicator"])
    signers = {member["signer"] for member in panel["members"]}
    require(
        len(signers) == len(panel["members"]) and signers == scheduled,
        "machine panel must bind each scheduled signer exactly once",
    )
    # Signing an assessment in an unrated workflow still conflicts with rating
    # a different workflow in this review.
    require(
        collector not in signers
        and all(
            v["grade"]["assessor"] not in signers
            for _, _, _, v in cases(plan)
            if v["grade"]["kind"] == "assessment"
        ),
        "machine panel signer cannot be the collector or an assessor",
    )


def _unique(records: list[Doc]) -> None:
    require(
        len(records) == len({r["id"] for r in records}),
        "duplicate workflow, scenario or variant identity",
    )


def validate(plan: Doc, trust: Doc) -> None:
    _validated_size(plan, trust)


def _function_rule(rule: Doc, runner: str | None, *, replay: bool) -> None:
    if runner != "synthetic":
        function_payload(rule["starting"], replay=replay)
    require(
        len({pair[0] for pair in rule["tests"]}) == len(rule["tests"]),
        "duplicate protected test input",
    )


def _validated_size(
    plan: Doc, trust: Doc, *, exported: Path | None = None, rescore: bool = False
) -> int:
    """Check canonical size. Only review and rescore reuse prior observations."""
    return _checked_plan(plan, trust, exported=exported, rescore=rescore)[0]


def _checked_plan(
    plan: Doc,
    trust: Doc,
    *,
    exported: Path | None = None,
    rescore: bool = False,
    retain: bool = False,
) -> tuple[int, bytes | None]:
    error = next(_schema().iter_errors(plan), None)
    if error:
        raise ValueError(
            f"invalid workflow plan at {error.json_path} ({error.validator})"
        )
    fields(trust, "format plan inventory signer")
    require(
        isinstance(trust["signer"], str)
        and re.fullmatch("sha256:[a-f0-9]{64}", trust["signer"]),
        "invalid signer pin",
    )
    canonical = encode(plan)
    size = len(canonical)
    require(size <= PLAN_LIMIT, "canonical workflow plan too large")
    plan_digest = sha256_digest(canonical)
    wire = canonical if retain else None
    if exported is None:
        del canonical
    require(
        plan["limits"]["calls"] < plan["limits"]["turns"],
        "leave room for a terminal answer",
    )
    require(
        trust == _expectations(plan, trust["signer"], plan_digest),
        "plan or approved inventory mismatch",
    )
    if "packaging" in plan:
        require(
            plan.get("checkpoint_encoding") == "replies-v1",
            "volumes require bounded replies",
        )
    if "continuation_priority" in plan:
        require(
            any(continuous(plan[side]) for side in SIDES),
            "continuation priority requires a continuous deployment",
        )
    validate_machine_panel(plan, trust["signer"])
    _unique(plan["workflows"])
    count = trials = claims = 0
    needs_runner = needs_judge = False
    for w in plan["workflows"]:
        _unique(w["scenarios"])
        rating = w["rating"]
        criteria = bool(rating and rating.get("method") == "all-required-v1")
        if criteria:
            require(
                plan["format"] == PLAN_V2
                and plan.get("checkpoint_encoding") == "replies-v1"
                and w["direction"] == "higher"
                and rating["reviewers"],
                "criterion review requires a compact v2 higher-is-better machine panel"
                if "machine_panel" in plan
                else "criterion review requires a compact v2 higher-is-better human panel",
            )
        if rating:
            claims += 2
            require(w["aggregation"] == "mean", "ratings require scenario means")
            if rating["reviewers"]:
                require(
                    len(rating["reviewers"]) == rating["repetitions"]
                    and rating["adjudicator"] not in rating["reviewers"],
                    "reviewer schedule mismatch",
                )
                if plan["format"] == PLAN_V2:
                    require(
                        trust["signer"]
                        not in [*rating["reviewers"], rating["adjudicator"]],
                        "reviewers and adjudicator cannot use the collector key",
                    )
            else:
                require(rating["adjudicator"] is None, "unassigned adjudicator")
                needs_judge = True
        else:
            require(
                w["aggregation"] == "all" and w["direction"] == "higher",
                "binary outcomes require all variants and higher direction",
            )
            require(
                w["policy"]["subject_bound"] is None,
                "binary policy supports paired effects only",
            )
        for s in w["scenarios"]:
            _unique(s["variants"])
            for v in s["variants"]:
                require(
                    ("criteria" in v) == criteria,
                    "criterion schedule differs from the workflow method",
                )
                if criteria:
                    _unique(v["criteria"])
                count += 1
                trials += (
                    2 * (rating["repetitions"] + int(bool(rating["adjudicator"])))
                    if rating
                    else 0
                )
                rule = v["grade"]
                if rule.get("arithmetic") == "decimal-v1":
                    from .grading import validate_decimals

                    validate_decimals(rule)
                needs_runner |= rule["kind"] in ("defect", "repair", "project")
                if rule["kind"] in ("project", "assessment"):
                    require(
                        plan.get("checkpoint_encoding") == "replies-v1"
                        and w["direction"] == "higher",
                        "extended checks require compact higher-is-better workflows",
                    )
                if rule["kind"] == "project":
                    from . import projects

                    projects.validate(rule)
                    require(
                        not rating or bool(rating["reviewers"]),
                        "project review requires independent reviewers",
                    )
                    if rating:
                        require(
                            trust["signer"]
                            not in [*rating["reviewers"], rating["adjudicator"]],
                            "project review cannot use the collector key",
                        )
                if rule["kind"] == "assessment":
                    require(
                        rule["assessor"] != trust["signer"],
                        "assessment requires an independent signer",
                    )
                    if "suite" in rule:
                        from . import protected

                        protected.validate(rule["suite"])
                        require(
                            not rating
                            or (
                                rating["reviewers"]
                                and trust["signer"]
                                not in [*rating["reviewers"], rating["adjudicator"]]
                            ),
                            "protected projects require independent reviewers",
                        )
                    if rating:
                        require(
                            rule["assessor"]
                            not in [*rating["reviewers"], rating["adjudicator"]],
                            "reviewer cannot sign the assessment",
                        )
                tools = v["tools"]
                if plan["format"] == PLAN_V2 and rule["kind"] in (
                    "state",
                    "structured",
                ):
                    from .sessions import is_call, parse

                    terminal = (
                        rule["expected"]
                        if rule["kind"] == "structured"
                        else parse(rule["answer"])
                    )
                    require(
                        not is_call(terminal, tools),
                        "expected final answer uses a reserved tool call field",
                    )
                if "functions" in tools:
                    from . import functions

                    require(
                        plan.get("checkpoint_encoding") == "replies-v1",
                        "typed functions require bounded replies",
                    )
                    functions.validate(v)
                else:
                    require(
                        not any(tools.values())
                        or not any(native_tools(plan[s]) for s in SIDES),
                        "native tool messages require typed functions",
                    )
                    require(
                        set(tools["read"] + tools["write"]) <= v["initial"].keys(),
                        "tool key outside starting state",
                    )
                if rule["kind"] in ("defect", "repair"):
                    _function_rule(
                        rule, plan["runner"], replay=exported is not None or rescore
                    )
                if rule["kind"] == "structured":
                    require(
                        all(
                            isinstance(rule["expected"].get(k), list)
                            for k in rule["unordered"]
                        ),
                        "unordered field must be a list",
                    )
                if rule["kind"] == "state" and "functions" not in tools:
                    require(
                        set(rule["required_writes"]) <= set(tools["write"])
                        and rule["goal"].keys() == v["initial"].keys()
                        and all(
                            k in tools["write"] or rule["goal"][k] == initial
                            for k, initial in v["initial"].items()
                        ),
                        "unreachable required action",
                    )
                if rule["kind"] == "text":
                    require(
                        rule.get("min_words", 1) <= rule["max_words"]
                        and not set(rule.get("negated_only", ())).intersection(
                            term.casefold() for term in rule["forbidden"]
                        ),
                        "inconsistent text constraints",
                    )
                    require(
                        set(rule["sources"])
                        <= set(re.findall(r"\[([^\[\]]+)\]", v["reference"])),
                        "citation outside reference",
                    )
    require(
        count <= 10000 and trials <= 200000 and plan["family"] >= claims,
        "capacity or interval family exceeded",
    )
    require(
        needs_runner == (plan["runner"] is not None)
        and needs_judge == (plan["judge"] is not None),
        "worker roles differ from plan",
    )
    require(
        "checks_artifact" not in plan or plan["runner"] == "synthetic",
        "unexpected synthetic fixture identity",
    )
    for side in (*SIDES, "judge"):
        model = plan[side]
        if model is None:
            continue
        _validate_model(model)
        require(
            model["output"] <= plan["limits"]["generated"],
            "output reserve exceeds session limit",
        )
    if exported is not None:
        require(
            read_file(exported, PLAN_LIMIT) == canonical,
            "noncanonical exported plan",
        )
    return size, wire


def load_for_export(plan_path: Path, trust_path: Path) -> tuple[Doc, Doc, bytes]:
    """Keep only this read's authenticated canonical bytes for publication."""
    plan, trust = read(plan_path), read(trust_path, 64 * 1024)
    _, wire = _checked_plan(plan, trust, retain=True)
    assert wire is not None
    return plan, trust, wire


def load_with_size(plan_path: Path, trust_path: Path) -> tuple[Doc, Doc, int]:
    """Use the length of the exact bytes authenticated during this read."""
    plan, trust = read(plan_path), read(trust_path, 64 * 1024)
    return plan, trust, _validated_size(plan, trust)


def load(plan_path: Path, trust_path: Path) -> tuple[Doc, Doc]:
    plan, trust, _ = load_with_size(plan_path, trust_path)
    return plan, trust
