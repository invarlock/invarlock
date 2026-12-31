"""Offline composition for disjoint workflows. No runtime dispatch during verification."""

import os
from pathlib import Path

from invarlock.captured_contracts import (
    _identity,
    _read_at,
    atomic_write,
    json_object,
    read_file,
    require_outside,
    secure_directory,
)
from invarlock.evidence_pack_publication import _load_private_key
from invarlock.filesystem.staged_directory import staged_directory

from . import volumes
from .collection import Store, locked_journal
from .contracts import (
    PAGE_LIMIT,
    ROLES,
    TOTAL_LIMIT,
    Doc,
    _validated_size,
    authenticate,
    digest,
    encode,
    fields,
    load_for_export,
    read,
    require,
    sha256_digest,
    signed,
)
from .policy import analyze


class _PublicationSyncError(OSError):
    """The evidence directory was renamed but its durability is unconfirmed."""


def _evaluate(
    plan: Doc,
    trust: Doc,
    root: Path,
    *,
    journal: bool = False,
    locations: dict[str, str] | None = None,
) -> tuple[Doc, Store]:
    store = Store(plan, trust, root, journal=journal, locations=locations)
    for role in ROLES:
        store.stage(role)
    if journal:
        expected = store.admissions | {item["name"] for item in store.inventory}
        require(
            expected == {p.name for p in root.iterdir()}, "unexpected journal entry"
        )
    if "packaging" in plan:
        layout = volumes.partition(plan, store.inventory)
        placement = volumes.locations(layout)
        for group in store.records.values():
            for row in group.values():
                name = row["shard"]
                row["shard"] = placement[name] + "/" + name
    result = analyze(plan, store.records)
    if "packaging" in plan:
        result["volumes"] = volumes.summary(layout)
    result.update(
        plan=trust["plan"],
        inventory=trust["inventory"],
        signer=trust["signer"],
        providers=store.provenance,
        attempts=store.attempts,
        deployments={k: plan[k] for k in ("baseline", "subject", "judge", "runner")},
    )
    return result, store


def publish(
    plan_path: Path, trust_path: Path, key_path: Path, journal: Path, output: Path
) -> Doc:
    return _publish(plan_path, trust_path, key_path, journal, output, approved=None)


def _publish(
    plan_path: Path,
    trust_path: Path,
    key_path: Path,
    journal: Path,
    output: Path,
    *,
    approved: tuple[str, str] | None,
) -> Doc:
    require_outside(output, journal)
    with locked_journal(journal):
        return _export(plan_path, trust_path, key_path, journal, output, approved)


def _stage_page(directory: int, name: str, content: bytes) -> None:
    """Create one page inside a private stage. Only the whole tree is published."""
    require(name not in ("", ".", "..") and "/" not in name, "invalid page name")
    fd = os.open(
        name,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
        0o600,
        dir_fd=directory,
    )
    try:
        if os.write(fd, content) != len(content):
            raise OSError("short write to staged page")
        os.fchmod(fd, 0o600)
        os.fsync(fd)
        written = os.fstat(fd)
        named = os.stat(name, dir_fd=directory, follow_symlinks=False)
        require(
            written.st_size == len(content) and _identity(written) == _identity(named),
            "staged workflow page changed",
        )
    finally:
        os.close(fd)


def _export(
    plan_path: Path,
    trust_path: Path,
    key_path: Path,
    journal: Path,
    output: Path,
    approved: tuple[str, str] | None,
) -> Doc:
    plan, trust, raw = load_for_export(plan_path, trust_path)
    # A combined invocation must finish with its original expectations even
    # if someone replaces the complete journal and its trust file together.
    require(
        approved is None or approved == (trust["plan"], trust["signer"]),
        "workflow expectations changed after preflight",
    )
    key = _load_private_key(key_path)
    with staged_directory(output, prefix=".workflow-", create_parents=True) as stage:
        atomic_write(stage.path / "plan.json", raw)
        plan_size = len(raw)
        del raw
        result, store = _evaluate(plan, trust, journal, journal=True)
        layout = volumes.partition(plan, store.inventory) if "packaging" in plan else []
        index = encode(
            signed(
                {
                    "format": volumes.FORMAT
                    if layout
                    else "invarlock/workflow-review-v1",
                    "plan": trust["plan"],
                    "inventory": trust["inventory"],
                    **({"volumes": layout} if layout else {"shards": store.inventory}),
                    "profile": digest(result),
                },
                key,
            )
        )
        require(
            plan_size + len(index) + store.bytes <= volumes.capacity(plan)
            and len(index) <= PAGE_LIMIT,
            "package exceeds capacity",
        )
        # Pin each destination once. The stage owns all partial writes and
        # stays private until independent replay of the complete signed tree.
        with secure_directory(journal) as parent:
            for volume in layout or [{"name": "", "shards": store.inventory}]:
                directory = stage.path / volume["name"]
                if layout:
                    directory.mkdir(mode=0o700)
                with secure_directory(directory) as target:
                    for item in volume["shards"]:
                        content = _read_at(parent, item["name"], PAGE_LIMIT)[0]
                        require(
                            sha256_digest(content) == item["sha256"],
                            "journal changed during export",
                        )
                        _stage_page(target, item["name"], content)
                    os.fsync(target)
        atomic_write(stage.path / "workflow.json", index)
        # Release the journal-side records before replaying the staged package.
        del store, result, plan, index
        verified = verify(stage.path, trust_path)
        # Include the index writer's final temporary-directory removal.
        os.fsync(stage.descriptor)
        stage.publish()
        try:
            os.fsync(stage.parent_descriptor)
        except OSError as exc:
            raise _PublicationSyncError(
                exc.errno,
                "Workflow directory sync failed after publication. "
                "Destination retained. Verify before retrying.",
            ) from exc
    return verified


def _verified(evidence: Path, trust_path: Path) -> tuple[Doc, Store]:
    require_outside(trust_path, evidence)
    try:
        trust = read(trust_path, 64 * 1024)
    except ValueError as exc:
        # Reader diagnostics can contain the recipient's private filename.
        raise ValueError("invalid workflow trust file") from exc
    return _verified_with_trust(evidence, trust)


def _verified_with_trust(evidence: Path, trust: Doc) -> tuple[Doc, Store]:
    """Authenticate using a bounded recipient input, never an embedded trust file."""
    require(
        evidence.is_dir() and not evidence.is_symlink(), "invalid evidence directory"
    )
    path = evidence / "plan.json"
    plan = read(path)
    plan_size = _validated_size(plan, trust, exported=path)
    index = authenticate(
        json_object(
            read_file(evidence / "workflow.json", PAGE_LIMIT), "workflow index"
        ),
        trust["signer"],
    )
    multi = "packaging" in plan
    fields(
        index,
        "format plan inventory volumes profile signing_key_fingerprint"
        if multi
        else "format plan inventory shards profile signing_key_fingerprint",
    )
    require(
        index["format"] == (volumes.FORMAT if multi else "invarlock/workflow-review-v1")
        and index["plan"] == trust["plan"]
        and index["inventory"] == trust["inventory"],
        "workflow expectation mismatch",
    )
    if multi:
        locations = volumes.inspect(evidence, plan, index["volumes"])
        result, store = _evaluate(plan, trust, evidence, locations=locations)
        require(
            encode(index["volumes"]) == encode(volumes.partition(plan, store.inventory))
            and index["profile"] == digest(result),
            "volume or workflow result mismatch",
        )
        total = store.bytes + plan_size + (evidence / "workflow.json").stat().st_size
        require(total <= volumes.capacity(plan), "oversized review")
        return {
            **result,
            "verified": True,
            "review": digest(index),
            "bytes": total,
        }, store
    result, store = _evaluate(plan, trust, evidence)
    require(
        encode(index["shards"]) == encode(store.inventory)
        and index["profile"] == digest(result),
        "shard or workflow result mismatch",
    )
    expected = {"workflow.json", "plan.json", *(i["name"] for i in store.inventory)}
    total = 0
    for entry in evidence.iterdir():
        require(
            entry.name in expected and not entry.is_symlink(),
            "unexpected evidence component",
        )
        expected.remove(entry.name)
        total += entry.stat().st_size
    require(not expected and total <= TOTAL_LIMIT, "incomplete or oversized package")
    return {**result, "verified": True, "review": digest(index), "bytes": total}, store


def verify_records(
    evidence: Path, trust: Path, *, include_checkpoint_times: bool = False
) -> tuple[Doc, Doc, Doc]:
    """Optionally attach signed page clocks to records after verifying the profile."""
    require(
        type(include_checkpoint_times) is bool,
        "include_checkpoint_times must be a boolean",
    )
    profile, store = _verified(evidence, trust)
    if include_checkpoint_times:
        for group in store.records.values():
            for row in group.values():
                start, end = store.checkpoint_times[Path(row["shard"]).name]
                row["checkpoint_times"] = {"started_ns": start, "ended_ns": end}
    return profile, store.plan, store.records


def _independent(result: Doc, signer: str) -> bool:
    return signer != result["signer"] and all(
        member["signer"] != signer
        for member in result.get("machine_panel", {}).get("members", ())
    )


def _receipt(result: Doc, identity: str) -> Doc:
    require(
        isinstance(identity, str)
        and identity.isprintable()
        and 0 < len(identity) <= 128,
        "invalid verifier identity",
    )
    return {
        "format": "invarlock/workflow-receipt-v1",
        "verifier": identity,
        "review": result["review"],
        "plan": result["plan"],
        "inventory": result["inventory"],
        "collector": result["signer"],
        "policy_result": result["policy_result"],
        "profile": digest(result),
    }


def verify(
    evidence: Path,
    trust_path: Path,
    *,
    receipt: Path | None = None,
    verifier_signing_key: Path | None = None,
    verifier_identity: str | None = None,
) -> Doc:
    result, payload = _verify_and_sign(
        evidence,
        trust_path,
        receipt=receipt,
        verifier_signing_key=verifier_signing_key,
        verifier_identity=verifier_identity,
    )
    if receipt is not None:
        assert payload is not None
        atomic_write(receipt, payload)
    return result


def _verify_and_sign(
    evidence: Path,
    trust_path: Path,
    *,
    receipt: Path | None,
    verifier_signing_key: Path | None,
    verifier_identity: str | None,
) -> tuple[Doc, bytes | None]:
    """Complete verification and optional signing before any output is written."""
    from invarlock.evidence_pack_integrity import public_key_fingerprint

    result, _ = _verified(evidence, trust_path)
    if any(v is not None for v in (receipt, verifier_signing_key, verifier_identity)):
        if receipt is None or verifier_signing_key is None or verifier_identity is None:
            raise ValueError(
                "receipt, verifier key and identity must be supplied together"
            )
        require_outside(receipt, evidence)
        require_outside(verifier_signing_key, evidence)
        key = _load_private_key(verifier_signing_key)
        require(
            _independent(result, public_key_fingerprint(key.public_key())),
            "use a separate verifier key",
        )
        return result, encode(signed(_receipt(result, verifier_identity), key))
    return result, None


def verify_receipt(
    evidence: Path,
    trust_path: Path,
    receipt: Path,
    verifier_fingerprint: str,
    verifier_identity: str,
) -> Doc:
    require_outside(receipt, evidence)
    result = verify(evidence, trust_path)
    body = authenticate(
        json_object(read_file(receipt, PAGE_LIMIT), "workflow receipt"),
        verifier_fingerprint,
    )
    require(
        _independent(result, verifier_fingerprint)
        and body
        == {
            **_receipt(result, verifier_identity),
            "signing_key_fingerprint": verifier_fingerprint,
        },
        "receipt mismatch",
    )
    return result


def _rescore(
    evidence: Path, trust: Path, revised: Path, rescorer_fingerprint: str | None
) -> Doc:
    from copy import deepcopy

    from .contracts import cases, expectations, inventory

    require_outside(revised, evidence)
    original, store = _verified(evidence, trust)
    require(
        all(not w["unresolved"] for w in original["workflows"]),
        "cannot rescore incomplete evidence",
    )
    proposal = read(revised)
    _validated_size(proposal, expectations(proposal, original["signer"]), rescore=True)
    allowed = deepcopy(store.plan)
    for old, new in zip(allowed["workflows"], proposal["workflows"], strict=True):
        old["policy"] = new["policy"]
    for (_, _, _, old_case), (_, _, _, new_case) in zip(
        cases(allowed), cases(proposal), strict=True
    ):
        kind = old_case["grade"]["kind"]
        if kind == new_case["grade"]["kind"] and kind in (
            "structured",
            "numeric",
            "text",
            "state",
        ):
            old_case["grade"] = new_case["grade"]
    require(
        encode(allowed) == encode(proposal) and digest(proposal) != original["plan"],
        "only changed deterministic rules or thresholds can be rescored",
    )
    result: Doc = {
        "format": "invarlock/workflow-rescore-v1",
        "original_review": original["review"],
        "original_plan": original["plan"],
        "revised_plan": digest(proposal),
        "profile": analyze(proposal, store.records),
        "signing_key_fingerprint": original["signer"],
    }
    if rescorer_fingerprint is not None:
        require(
            _independent(original, rescorer_fingerprint),
            "recipient rescore requires a separate signer",
        )
        result.update(
            format="invarlock/workflow-recipient-rescore-v1",
            signing_key_fingerprint=rescorer_fingerprint,
            collector=original["signer"],
            revised_inventory=inventory(proposal),
        )
    return result


def rescore(
    evidence: Path,
    trust: Path,
    revised: Path,
    key_path: Path,
    output: Path,
    *,
    rescorer_fingerprint: str | None = None,
) -> Doc:
    require_outside(output, evidence)
    require_outside(key_path, evidence)
    result = _rescore(evidence, trust, revised, rescorer_fingerprint)
    document = signed(result, _load_private_key(key_path))
    authenticate(document, result["signing_key_fingerprint"])
    require(len(encode(document)) <= TOTAL_LIMIT, "oversized rescore")
    atomic_write(output, encode(document))
    return result


def verify_rescore(
    evidence: Path,
    trust: Path,
    revised: Path,
    output: Path,
    *,
    rescorer_fingerprint: str | None = None,
) -> Doc:
    require_outside(output, evidence)
    expected = _rescore(evidence, trust, revised, rescorer_fingerprint)
    observed = authenticate(
        json_object(read_file(output, TOTAL_LIMIT), "workflow rescore"),
        expected["signing_key_fingerprint"],
    )
    require(encode(observed) == encode(expected), "linked policy or records differ")
    return expected
