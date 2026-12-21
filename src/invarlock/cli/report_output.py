"""Terminal and JSON output for reports and review packages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.console import Console

from invarlock.cli.guidance import report_hint, terminal_value
from invarlock.report_result import (
    _REPORT_FORMAT,
    EvidenceReportError,
    EvidenceReportV2,
)


def print_handoff(
    console: Console, handoff: dict[str, Any], sharing_notice: str
) -> None:
    console.print(f"Client handoff: {terminal_value(handoff['output'])}", style="bold")
    console.print(f"Recipient verification: {handoff['recipient_verification']}")
    console.print(
        "Open brief.html for the decision and verification.html for verification status and next steps."
    )
    console.print(sharing_notice, style="bold")


def report_error_json(
    exc: EvidenceReportError,
    *,
    html: Path | None,
    markdown: Path | None,
    junit: Path | None,
    insights: Path | None,
) -> str:
    return json.dumps(
        exc.payload
        or {
            "format_version": _REPORT_FORMAT,
            "kind": None,
            "ok": False,
            "pack_manifest_digest": None,
            "requested_outputs": {
                name: str(path)
                for name, path in (
                    ("html", html),
                    ("markdown", markdown),
                    ("junit", junit),
                    ("insights", insights),
                )
                if path is not None
            },
            "written_outputs": {},
            "failed_output": None,
            "errors": [str(exc)],
        },
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def print_report_error(console: Console, exc: EvidenceReportError) -> None:
    console.print(f"FAIL {terminal_value(exc)}")
    report_hint(console, str(exc))
    for name, destination in exc.written_outputs.items():
        console.print(
            f"Written {terminal_value(name)}: {terminal_value(destination)}",
            soft_wrap=True,
        )
    if exc.failed_output is not None:
        console.print(f"Failed output: {terminal_value(exc.failed_output)}")


def print_report(console: Console, result: EvidenceReportV2, *, detailed: bool) -> None:
    if detailed or result._terminal_view is None:
        from rich.markdown import Markdown

        console.print(Markdown(result.text))
    else:
        from invarlock.cli.report_summary import print_summary

        print_summary(console, result._terminal_view)
    for name, destination in result.written_outputs.items():
        console.print(
            f"{terminal_value(name.upper())} {terminal_value(destination)}",
            soft_wrap=True,
        )
