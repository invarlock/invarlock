"""Bind a separately operated checker to a frozen answer and its actual history.

This boundary authenticates observations. It never imports a checker from
evidence and never promotes a referral to a passing grade.
"""

from pathlib import Path

from invarlock.captured_contracts import atomic_write
from invarlock.evidence_pack_integrity import public_key_fingerprint
from invarlock.evidence_pack_publication import _load_private_key

from .contracts import (
    SIDES,
    Doc,
    authenticate,
    digest,
    encode,
    fields,
    load,
    read,
    require,
    signed,
)

_FORMAT = "invarlock/workflow-assessment-v1"
_LIMIT = 8192
_OUTCOMES = {
    "passed": 1,
    "failed": 0,
    "manual": None,
    "execute": None,
    "infrastructure": None,
    "checked": None,
}


def request(plan_id: str, slot: str, side: str, case: Doc, row: Doc) -> Doc:
    rule = case["grade"]
    return {
        "plan": plan_id,
        "slot": slot,
        "side": side,
        "case": digest(case),
        "assessor": rule["assessor"],
        "material": rule["material"],
        "method": rule["method"],
        "answer": digest(row["answer"]),
        "session": digest({k: v for k, v in row.items() if k != "shard"}),
    }


def assessment_requests(
    plan_path: Path, trust_path: Path, journal: Path, *, include_inputs: bool = False
) -> list[Doc]:
    """Read both authenticated sides. Detailed inputs are private to the operator."""
    from .collection import Store, locked_journal
    from .schedule import jobs

    plan, trust = load(plan_path, trust_path)
    with locked_journal(journal):
        store = Store(plan, trust, journal, journal=True)
        for side in SIDES:
            store.stage(side, for_collection=True)
        result = []
        for job in jobs(plan, "checks", store.records):
            if "request" in job:
                item = job["request"]
                if include_inputs:
                    row = store.records[item["side"]][item["slot"]]
                    item = {
                        "request": item,
                        "record": {k: v for k, v in row.items() if k != "shard"},
                    }
                result.append(item)
        return result


def verify_assessment_input(
    export: Doc, plan_id: str, slot: str, side: str, case: Doc
) -> Doc:
    """Check a transferred record against the independently approved case and scope.

    The final collector authenticates the session itself. This check detects mismatched
    exports before using a local checker, without treating the export as an approval.
    """
    fields(export, "request record")
    row = export["record"]
    require(
        side in SIDES
        and case["grade"]["kind"] == "assessment"
        and isinstance(row, dict)
        and row.get("id") == slot
        and "answer" in row
        and "shard" not in row
        and encode(request(plan_id, slot, side, case, row))
        == encode(export["request"]),
        "unexpected assessment input",
    )
    assert isinstance(row, dict)
    return row


def export_requests(plan: Path, trust: Path, journal: Path, output: Path) -> Doc:
    from invarlock.captured_contracts import require_outside
    from invarlock.filesystem.staged_directory import staged_directory

    require_outside(output, journal)
    items = assessment_requests(plan, trust, journal, include_inputs=True)
    require(items, "no external assessments planned")
    with staged_directory(output, prefix=".assessment-", create_parents=True) as stage:
        for item in items:
            token = digest(item["request"])[7:]
            atomic_write(stage.path / (token + ".json"), encode(item))
        stage.publish()
    return {"requests": len(items), "plan": items[0]["request"]["plan"]}


def evaluate(rule: Doc, answer: str, doc: Doc) -> tuple[int | None, str]:
    body = doc["body"]
    route = body["outcome"]
    if "suite" in rule:
        if route == "checked":
            from . import protected

            fields(body["details"], "runs")
            return protected.replay(rule["suite"], answer, body["details"]["runs"])
        require(
            route in ("manual", "execute", "infrastructure"), "protected checks missing"
        )
    else:
        require(route != "checked", "unexpected project observations")
    return _OUTCOMES[route], route


def reservation(rule: Doc) -> int:
    return _LIMIT + 1024


def _path(root: Path, item: Doc) -> Path:
    base = root / "assessments"
    require(not base.is_symlink(), "invalid assessment directory")
    return base / (digest(item)[7:] + ".json")


def attest(item: Doc, key_path: Path, outcome: str, details: Doc, root: Path) -> None:
    """Issue a scoped observation. Only retain non-sensitive facts in details."""
    key = _load_private_key(key_path)
    require(
        public_key_fingerprint(key.public_key()) == item["assessor"],
        "wrong assessment key",
    )
    doc = signed(
        {
            "format": _FORMAT,
            "binding": digest(item),
            "outcome": outcome,
            "details": details,
        },
        key,
    )
    verify_observation(item, doc)
    target = _path(root, item)
    target.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    atomic_write(target, encode(doc))


def observation(item: Doc, root: Path) -> Doc:
    doc = read(_path(root, item), _LIMIT)
    verify_observation(item, doc)
    return doc


def verify_observation(item: Doc, doc: Doc) -> tuple[int | None, str]:
    require(len(encode(doc)) <= _LIMIT, "oversized assessment")
    body = authenticate(doc, item["assessor"])
    fields(body, "format binding outcome details signing_key_fingerprint")
    route = body["outcome"]
    require(
        body["format"] == _FORMAT
        and body["binding"] == digest(item)
        and isinstance(body["details"], dict)
        and isinstance(route, str)
        and route in _OUTCOMES,
        "invalid or substituted assessment",
    )
    return _OUTCOMES[route], route
