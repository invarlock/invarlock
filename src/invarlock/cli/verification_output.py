"""Terminal presentation of independent verification and policy decisions."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.console import Console

from invarlock.cli.evaluation_output import print_captured_metrics
from invarlock.cli.guidance import show_command, terminal_value

if TYPE_CHECKING:
    from invarlock.evidence_verification import (
        EvidenceVerification,
        EvidenceVerificationError,
    )


def _print_integrity(console: Console, payload: dict[str, Any]) -> None:
    console.print("Evidence integrity: verified", style="bold")
    verdict = payload.get("policy_verdict")
    if verdict in {"pass", "fail"}:
        console.print(f"Policy result: {verdict}")


def _print_recorded_decision(console: Console, payload: dict[str, Any]) -> None:
    console.print(f"Recorded decision: {payload['decision']}")
    print_captured_metrics(console, payload["metric_summaries"])


def print_verification(console: Console, result: EvidenceVerification) -> None:
    if result.payload.get("kind") in {"judge", "evidence_set"}:
        console.print(
            "PASS Evidence set recipient verification complete"
            if result.payload.get("kind") == "evidence_set"
            else "PASS Bounded judge recipient verification complete"
        )
        console.print(
            f"Authenticated: {result.payload['authenticated']}; replayed: {result.payload['replayed']}; accepted: {result.payload['accepted']}"
        )
        console.print(f"Policy result: {result.payload['decision']}")
        console.print(result.summary, markup=False)
        return
    console.print(
        "PASS Independent captured verification complete"
        if result.payload.get("kind") == "captured"
        else "PASS Independent verification complete"
    )
    _print_integrity(console, result.payload)
    console.print(result.summary, soft_wrap=True)
    if result.payload.get("kind") == "captured":
        _print_recorded_decision(console, result.payload)


def print_verification_error(
    console: Console,
    exc: EvidenceVerificationError,
    *,
    evidence: Path,
    captured: bool,
    missing_trust: bool,
) -> None:
    """Show established integrity even when a verified policy rejects the change."""
    from invarlock.captured_reporting import declares_unsigned

    if exc.payload.get("kind") in {"judge", "evidence_set"}:
        console.print(
            "Evidence set verification did not establish acceptance"
            if exc.payload.get("kind") == "evidence_set"
            else "Judge verification did not establish acceptance"
        )
        console.print(
            f"Authenticated: {exc.payload.get('authenticated', False)}; replayed: {exc.payload.get('replayed', False)}; accepted: {exc.payload.get('accepted', False)}"
        )
        if exc.payload.get("decision") is not None:
            console.print(f"Policy result: {exc.payload['decision']}")
        for error in exc.payload.get("errors", []):
            console.print(terminal_value(error), markup=False)
        return
    if (
        captured
        and exc.exit_code == 2
        and missing_trust
        and str(exc) == "independent captured policy path is required"
        and declares_unsigned(evidence)
    ):
        console.print(
            "FAIL Unsigned local evidence cannot be verified.", style="bold red"
        )
        console.print("Evidence integrity: not verified. No acceptance established.")
        console.print("Inspect this copy locally or request new signed evidence.")
        show_command(console, "report", evidence)
        return

    console.print(f"FAIL {terminal_value(exc)}")
    if exc.payload.get("integrity_ok") is True:
        _print_integrity(console, exc.payload)
        if exc.payload.get("kind") == "captured":
            console.print("Independent captured replay complete")
            _print_recorded_decision(console, exc.payload)
    elif "integrity_ok" in exc.payload:
        console.print(
            "Evidence integrity: not verified; no acceptance established",
            style="bold red",
        )
    if "unsigned" in str(exc).lower():
        console.print(
            "Inspect this copy locally with invarlock report. Ask for new signed evidence for verification."
        )
    elif exc.exit_code == 2 and missing_trust:
        console.print(
            "For signed evidence, use an independently approved --trust-profile or supply --policy "
            "and the expected identities.\nSee invarlock verify --help.",
            style="bold",
        )
    elif "integrity_ok" not in exc.payload:
        console.print(
            "Verification could not complete. Check the required inputs and receipt destination."
        )
    for detail in exc.details:
        console.print(terminal_value(detail))
    signed_receipt = exc.payload.get("signed_receipt")
    if isinstance(signed_receipt, str):
        console.print(
            f"Receipt {terminal_value(exc.receipt_path or signed_receipt)}",
            soft_wrap=True,
        )
