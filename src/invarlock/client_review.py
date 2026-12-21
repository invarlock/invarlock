"""Build attributed client handoffs without modifying or approving evidence."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

from invarlock import __version__
from invarlock.captured_contracts import read_file
from invarlock.client_review_files import copy_evidence, require_unchanged
from invarlock.evidence_pack_json import parse_json_bytes
from invarlock.filesystem.hashing import file_hash, file_inventory
from invarlock.filesystem.paths import pinned_directory
from invarlock.filesystem.staged_directory import staged_directory
from invarlock.report_data import bind_report
from invarlock.report_presentation import (
    AuthoredReview,
    ReportView,
    render_html,
    render_markdown,
)
from invarlock.report_publication import validate_report_destinations

if TYPE_CHECKING:
    from invarlock.client_review_presentation import ReceiptState

SHARING_NOTICE = (
    "handoff.zip contains the original evidence, even when reports show only case IDs. "
    "Share it only with authorized recipients."
)
CONTEXT_FORMAT_V2 = "invarlock/client-review-context-v2"
_PACKAGE_FORMAT = "invarlock/client-review-package-v1"
CONTEXT_LIMIT = 64 * 1024
RECEIPT_LIMIT = 8 * 1024**2
_PAGES = (
    ("Release decision", "brief.html"),
    ("Changed answers", "changes.html"),
    ("Policy check", "policy.html"),
    ("Verification", "verification.html"),
    ("Full review", "review.html"),
    ("Technical appendix", "technical-report.html"),
)
_RESERVED = {name for _, name in _PAGES} | {
    "brief.md",
    "review.md",
    "review-context.json",
    "technical-report.md",
    "verification.md",
    "verification.receipt.json",
    "verification-snapshot.json",
    "original-file-hashes.json",
    "package-manifest.json",
    "readme.txt",
    "handoff.zip",
    "evidence",
}


class ClientReviewError(ValueError):
    """The handoff could not be prepared without weakening its boundaries."""


def _valid_text(value: object, limit: int) -> bool:
    return (
        isinstance(value, str)
        and bool(value.strip())
        and len(value) <= limit
        and all(ord(c) >= 32 or c in "\n\t" for c in value)
    )


def _validate_rows(value: dict[str, Any]) -> None:
    for key, row_limit, text_limit in (
        ("context", 32, 4000),
        ("basis", 32, 4000),
        ("summary", 4, 600),
    ):
        rows = value.get(key, [])
        if not isinstance(rows, list) or len(rows) > row_limit:
            raise ClientReviewError(
                f"review context {key} must contain at most {row_limit} labeled rows"
            )
        for row in rows:
            if (
                not isinstance(row, list)
                or len(row) != 2
                or not all(_valid_text(cell, text_limit) for cell in row)
            ):
                raise ClientReviewError(
                    f"review context {key} rows require two nonempty strings of at most {text_limit} characters"
                )


def load_review_context(path: Path) -> tuple[dict[str, Any], bytes]:
    """Require explicit owner scope and state, independent of any free text."""
    raw = read_file(path, CONTEXT_LIMIT)
    value = parse_json_bytes(raw, label="review context")
    if not isinstance(value, dict) or value.get("format") != CONTEXT_FORMAT_V2:
        raise ClientReviewError(
            f"unsupported review context format. Use {CONTEXT_FORMAT_V2}."
        )
    required = {
        "format",
        "title",
        "review_date",
        "byline",
        "context",
        "next_action",
        "intended_use",
        "excluded_uses",
        "decision_conditions",
        "decision_state",
    }
    optional = {
        "label",
        "recommendation",
        "decision",
        "basis",
        "summary",
        "exception_rationale",
    }
    if not required <= value.keys() or value.keys() - required - optional:
        raise ClientReviewError("review context has missing or unsupported fields")
    for key, field in value.items():
        if key in {"format", "context", "basis", "summary"}:
            continue
        if not _valid_text(field, 4000):
            raise ClientReviewError(
                f"review context {key} must be nonempty text of at most 4000 characters"
            )
    if value["decision_state"] not in {
        "pending",
        "accepted",
        "rejected",
        "conditional",
        "exception",
    }:
        raise ClientReviewError("unknown owner decision_state")
    if value["decision_state"] == "exception" and not value.get("exception_rationale"):
        raise ClientReviewError("an exception requires exception_rationale")
    _validate_rows(value)
    if not value["context"]:
        raise ClientReviewError("review context requires at least one labeled row")
    try:
        if date.fromisoformat(value["review_date"]).isoformat() != value["review_date"]:
            raise ValueError
    except ValueError as exc:
        raise ClientReviewError("review_date must be YYYY-MM-DD") from exc
    return value, raw


def _view(
    evidence: Path, *, include_scored_answers: bool = False
) -> tuple[ReportView, str, str]:
    """Reuse each family's reporting validation and its exact statement identity."""
    from invarlock.evidence_sets.contracts import is_evidence_set, is_judge_evidence

    if is_evidence_set(evidence):
        from invarlock.evidence_sets.reporting import build_evidence_set_view

        view, _, digest = build_evidence_set_view(evidence)
        return view, "evidence_set", digest

    if is_judge_evidence(evidence):
        from invarlock.judge_measurements.evidence import object_sha256
        from invarlock.judge_measurements.reporting import _snapshot
        from invarlock.judge_measurements.reporting import _view as judge_view

        publication, artifacts = _snapshot(evidence)
        view, _ = judge_view(publication, artifacts)
        return view, "judge", object_sha256(publication.envelope)

    from invarlock.captured_reporting import is_captured_manifest

    if is_captured_manifest(evidence):
        from invarlock.captured_contracts import sha
        from invarlock.captured_reporting import _load
        from invarlock.captured_reporting import _view as captured_view
        from invarlock.evidence_pack_contract import canonical_json_bytes

        manifest, values, signer, _ = _load(evidence)
        view = captured_view(manifest, values, signer)
        if include_scored_answers:
            from invarlock.report_cases import with_match_changes

            view = with_match_changes(view, values, include_scored_answers=True)
        return view, "captured", sha(canonical_json_bytes(manifest))

    from invarlock.evidence_reporting import _render_native_evidence

    view, digest = _render_native_evidence(evidence)
    return view, "runtime", digest


def _receipt(path: Path, kind: str, digest: str) -> bytes:
    raw = read_file(path, RECEIPT_LIMIT)
    value = parse_json_bytes(raw, label="historical receipt")
    if not isinstance(value, dict):
        raise ClientReviewError("historical receipt must be a JSON object")
    statement = value.get("statement", {})
    if not isinstance(statement, dict):
        raise ClientReviewError("historical receipt statement must be an object")
    if kind == "evidence_set":
        claimed = value.get("index_sha256")
    elif kind == "judge":
        result = statement.get("result", {})
        claimed = result.get("envelope_sha256") if isinstance(result, dict) else None
    else:
        claimed = statement.get("pack_manifest_digest")
    if not isinstance(claimed, str) or claimed.removeprefix(
        "sha256:"
    ) != digest.removeprefix("sha256:"):
        raise ClientReviewError(
            "historical receipt does not bind this evidence statement"
        )
    return raw


def _json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _supporting_files(files: Mapping[str, Path]) -> dict[str, bytes]:
    if len(files) > 32:
        raise ClientReviewError("at most 32 supporting files are allowed")
    names: set[str] = set()
    result: dict[str, bytes] = {}
    for name, path in files.items():
        if (
            not name
            or name in {".", ".."}
            or "/" in name
            or "\\" in name
            or any(ord(c) < 32 for c in name)
            or name.casefold() in _RESERVED | names
        ):
            raise ClientReviewError(
                "supporting file name collides or is not a safe basename"
            )
        names.add(name.casefold())
        raw = read_file(Path(path), 32 * 1024**2)
        if b"PRIVATE KEY-----" in raw:
            raise ClientReviewError(
                "private keys must not be included in public attachments"
            )
        result[name] = raw
    return result


def _authored_review(context: dict[str, Any]) -> AuthoredReview:
    return AuthoredReview(
        decision_state=context["decision_state"],
        label=context.get("label", "Authored client review"),
        byline=f"{context['byline']} · {context['review_date']}",
        context=tuple(tuple(row) for row in context["context"]),
        recommendation=context.get(
            "recommendation", "No owner recommendation supplied."
        ),
        decision=context.get("decision")
        or (
            "Pending owner decision"
            if context["decision_state"] == "pending"
            else f"Owner decision: {context['decision_state']}."
        ),
        basis=tuple(tuple(row) for row in context.get("basis", [])),
        next_action=context["next_action"],
        summary=tuple(tuple(row) for row in context.get("summary", [])),
    )


def _technical_report(
    view: ReportView,
    context: dict[str, Any],
    digest: str,
    snapshot: dict[str, Any] | None,
    snapshot_digest: str,
) -> ReportView:
    """Share the same packaged evidence references and recipient facts across pages."""
    from invarlock.report_facts import generated_facts, owner_context

    bound = bind_report(view, digest, ())
    owner_rows = owner_context(context, view)
    facts = generated_facts(view)
    assurance = bound.assurance
    if snapshot:
        from invarlock.report_verification import verification_facts

        receipt_facts = verification_facts(snapshot)
        facts = (
            tuple(
                (k, v)
                for k, v in facts
                if k not in {"Recipient verification", "Verification time"}
            )
            + receipt_facts
        )
        assurance += receipt_facts
    return replace(
        bound,
        subjects=tuple(
            ("Candidate" if key == "Subject" else key, value)
            for key, value in view.subjects
        ),
        metrics=tuple(
            replace(m, evidence_source="evidence/" + m.evidence_source)
            for m in view.metrics
        ),
        critical_facts=facts + (("Report snapshot identity", snapshot_digest),),
        owner_facts=owner_rows,
        assurance=assurance,
    )


def _write_pages(
    root: Path,
    technical: ReportView,
    context: dict[str, Any],
    kind: str,
    receipt_state: ReceiptState,
) -> None:
    from invarlock.client_review_presentation import (
        answer_page,
        brief,
        policy_page,
        verification_guide,
    )

    def write(name: str, text: str) -> None:
        (root / name).write_text(text, encoding="utf-8")

    answers = next(
        (
            m.match_changes
            for m in technical.metrics
            if m.match_changes and m.match_changes.groups
        ),
        None,
    )
    links = tuple(page for page in _PAGES if answers or page[1] != "changes.html")
    if receipt_state != "not_supplied":
        label = (
            "Authenticated receipt snapshot"
            if receipt_state == "authenticated_snapshot"
            else "Historical receipt (unverified attachment)"
        )
        links += ((label, "verification.receipt.json"),)
    technical = replace(technical, handoff_links=links)
    review = replace(
        technical, title=context["title"], review=_authored_review(context)
    )
    digest = technical.evidence_digest
    write("technical-report.html", render_html(technical))
    write("technical-report.md", render_markdown(technical))
    write(
        "review.html",
        brief(review, digest=digest, receipt_state=receipt_state, html=True, full=True),
    )
    write("review.md", render_markdown(review))
    if answers:
        write("changes.html", answer_page(review, answers))
    write("policy.html", policy_page(review))
    for suffix in ("html", "md"):
        html = suffix == "html"
        write(
            f"brief.{suffix}",
            brief(review, digest=digest, receipt_state=receipt_state, html=html),
        )
        write(
            f"verification.{suffix}",
            verification_guide(
                kind,
                version=__version__,
                decision=review.decision,
                view=review,
                html=html,
            ),
        )
    write(
        "README.txt",
        f"{SHARING_NOTICE}\n\n"
        "Start with brief.html (decision brief), then review.html and technical-report.html.\n"
        "Open policy.html for limits and checks. When present, changes.html lists changed matches.\n"
        "Follow verification.html or verification.md from this extracted directory.\n"
        + (
            "Unsigned local evidence. Request a new signed package for independent verification.\n"
            if review.unsigned
            else "Obtain approved trust inputs and your signing key separately, outside this package.\n"
        )
        + "Read verification-snapshot.json when present; otherwise the receipt is an unverified historical attachment.\n"
        "review-context.json is authored commentary; it is not signed evidence or an approval mechanism.\n"
        "original-file-hashes.json records copied originals. package-manifest.json inventories delivered files.\n"
        "These unsigned hashes detect changes relative to the inventory; they do not establish authority.\n"
        "handoff.zip contains these files except itself. Neither inventory hashes itself.\n"
        "Preserved supporting source documents may retain links to their original repository location.\n",
    )


def _render_package(
    root: Path,
    view: ReportView,
    context: dict[str, Any],
    *,
    kind: str,
    digest: str,
    snapshot: dict[str, Any] | None,
    receipt_state: ReceiptState,
    include_scored_answers: bool,
) -> str:
    """Bind presentation inputs, render the staged files and inventory their bytes."""
    from invarlock.report_provenance import identity, renderer_identity, write_archive

    verification: str = snapshot["state"] if snapshot else "not_performed"
    sources = renderer_identity()
    renderer_digest = identity(sources)
    snapshot_digest = identity(
        {
            "renderer": renderer_digest,
            "evidence": digest,
            "context": file_hash(root / "review-context.json"),
            "verification": snapshot,
            "configuration": {
                "delivery": "extracted-package",
                "format": "client-review-v2",
                "include_scored_answers": include_scored_answers,
            },
        }
    )
    technical = _technical_report(view, context, digest, snapshot, snapshot_digest)
    _write_pages(root, technical, context, kind, receipt_state)
    files = file_inventory(root)
    _json(
        root / "package-manifest.json",
        {
            "format": _PACKAGE_FORMAT,
            "generator_version": __version__,
            "generator_source_sha256": renderer_digest,
            "renderer_sources": sources,
            "snapshot_sha256": snapshot_digest,
            "reproducibility": "HTML, Markdown and ZIP are deterministic for identical source, context, evidence and verification snapshot. A new receipt check includes a new local check time. PDF bytes may differ by browser and metadata; delivery records exact file hashes.",
            "evidence_kind": kind,
            "evidence_statement_sha256": digest,
            "recipient_verification": verification,
            "historical_receipt": receipt_state,
            "inventory_scope": "All delivered files except this inventory and handoff.zip; unsigned identity record, not acceptance.",
            "files": files,
        },
    )
    write_archive(root, root / "handoff.zip", [*files, "package-manifest.json"])
    return verification


def build_client_review(
    evidence: Path,
    *,
    context_path: Path,
    output: Path,
    retained_receipt: Path | None = None,
    supporting_files: Mapping[str, Path] | None = None,
    receipt_expectations: Path | None = None,
    include_scored_answers: bool = False,
) -> dict[str, Any]:
    """Publish a fresh directory and its ZIP, retaining all source evidence bytes.

    Set include_scored_answers only for data cleared for sharing in HTML.
    Supporting files are explicit public attachments, not trusted verifier inputs.
    Without receipt_expectations, a historical receipt is an unverified attachment.
    With independent expectations, the existing family-specific contract checks
    the receipt and binds a snapshot; current authorization is not established.
    """
    evidence, output = Path(evidence).absolute(), Path(output).absolute()
    try:
        validate_report_destinations({"package": output}, evidence=evidence)
        context, raw_context = load_review_context(Path(context_path))
        if receipt_expectations is not None and retained_receipt is None:
            raise ClientReviewError("receipt expectations require a retained receipt")
        attachments = _supporting_files(supporting_files or {})
        # Finish source binding checks before publishing the completed package.
        with staged_directory(
            output, prefix=".client-review-", create_parents=True
        ) as stage:
            with pinned_directory(evidence) as source:
                root = stage.path
                source_state, originals = copy_evidence(source, root / "evidence")
                view, kind, digest = _view(
                    root / "evidence", include_scored_answers=include_scored_answers
                )
                receipt_state: ReceiptState = "not_supplied"
                original_hashes = {
                    "evidence/" + name: value for name, value in originals.items()
                }
                if retained_receipt is not None:
                    attachments["verification.receipt.json"] = _receipt(
                        Path(retained_receipt), kind, digest
                    )
                    receipt_state = "unverified_attachment"
                for name, raw in attachments.items():
                    (root / name).write_bytes(raw)
                    original_hashes[name] = file_hash(root / name)
                snapshot = None
                if receipt_expectations is not None:
                    from invarlock.report_verification import authenticate_receipt

                    snapshot = authenticate_receipt(
                        root / "verification.receipt.json",
                        root / "evidence",
                        inputs=Path(receipt_expectations),
                        kind=kind,
                        digest=digest,
                        submitted_evidence=evidence,
                    )
                    _json(root / "verification-snapshot.json", snapshot)
                    receipt_state = "authenticated_snapshot"
                (root / "review-context.json").write_bytes(raw_context)
                _json(root / "original-file-hashes.json", original_hashes)
                verification = _render_package(
                    root,
                    view,
                    context,
                    kind=kind,
                    digest=digest,
                    snapshot=snapshot,
                    receipt_state=receipt_state,
                    include_scored_answers=include_scored_answers,
                )
                # Validate copied originals after rendering; hashes do not authorize a signer.
                delivered_evidence = {
                    str(path.relative_to(root / "evidence"))
                    for path in (root / "evidence").rglob("*")
                    if path.is_file()
                }
                if delivered_evidence != set(originals) or any(
                    file_hash(root / name) != expected
                    for name, expected in original_hashes.items()
                ):
                    raise ClientReviewError("copied originals changed during packaging")
                require_unchanged(source, source_state)
            stage.publish()
            stage.require_published_binding()
        return {
            "format_version": _PACKAGE_FORMAT,
            "ok": True,
            "kind": kind,
            "output": str(output),
            "brief": str(output / "brief.html"),
            "archive": str(output / "handoff.zip"),
            "evidence_statement_sha256": digest,
            "recipient_verification": verification,
        }
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        raise ClientReviewError(str(exc)) from exc
