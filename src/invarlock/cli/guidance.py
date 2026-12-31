"""Readable help and copyable next steps for interactive use."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from textwrap import fill
from typing import TYPE_CHECKING, Any

import typer
from typer.core import TyperArgument, TyperCommand, TyperGroup

if TYPE_CHECKING:
    from rich.console import Console

LOCAL_EXAMPLE = (
    "Try it offline with synthetic results in a new directory\n"
    "  invarlock evaluate --init demo\n"
    "  invarlock evaluate demo/request.yaml --unsigned\n"
    "  invarlock report demo/artifacts/evidence --html review.html"
)


def _workflow_help(
    command: TyperCommand | TyperGroup, ctx: Any, formatter: Any
) -> None:
    """Keep whole option names, choices and environment variables at small widths."""
    command.format_usage(ctx, formatter)
    width = max(32, min(116, ctx.terminal_width or formatter.width))

    def paragraph(text: str, indent: str = "") -> str:
        return fill(
            text,
            width=width,
            initial_indent=indent,
            subsequent_indent=indent,
            break_long_words=False,
            break_on_hyphens=False,
        )

    for line in (command.help or "").splitlines():
        # Preserve command lines as individual, copyable shell statements.
        formatter.write(
            "\n" + (line if line.startswith("  invarlock ") else paragraph(line))
        )
    formatter.write("\n")
    groups: dict[str, list[tuple[str, str]]] = {}
    if isinstance(command, TyperGroup):
        groups["Commands"] = [
            (name, command.commands[name].short_help or "")
            for name in command.list_commands(ctx)
        ]
    for param in command.get_params(ctx):
        record = param.get_help_record(ctx)
        if record:
            group = getattr(param, "rich_help_panel", None) or (
                "Arguments" if isinstance(param, TyperArgument) else "Options"
            )
            groups.setdefault(group, []).append(record)
    for heading, rows in groups.items():
        formatter.write("\n" + typer.style(heading, bold=True) + "\n")
        for flag, description in rows:
            label = "  " + flag
            if len(label) + 2 + len(description) <= width:
                description = "  " + description
            else:
                description = "\n" + paragraph(description, "    ")
            formatter.write(typer.style(label, fg="cyan") + description + "\n")


class WorkflowCommand(TyperCommand):
    format_help = _workflow_help


class CoreCommandGroup(TyperGroup):
    """Keep the public journey in semantic order."""

    def invoke(self, ctx: Any) -> Any:
        if os.environ.get("INVARLOCK_NATIVE_CANONICAL", "0") == "0":
            return super().invoke(ctx)
        from invarlock._evidence_pack_values import NativeEncoderError

        try:
            return super().invoke(ctx)
        except NativeEncoderError as exc:
            # A failed encoder cannot serialize its own error response.
            typer.echo(json.dumps({"verified": False, "error": str(exc)}))
            raise typer.Exit(2 if ctx.invoked_subcommand == "evaluate" else 4) from None

    def list_commands(self, ctx: object) -> list[str]:
        return ["evaluate", "verify", "report"]

    format_help = _workflow_help


def terminal_value(value: object) -> str:
    """Render untrusted dynamic text without active terminal controls."""
    from invarlock._report.formatting import terminal_text

    return terminal_text(str(value))


def show_command(console: Console, action: str, path: Path, *options: str) -> None:
    """Render a single POSIX command only for paths safe to paste verbatim."""
    value = str(path)
    if not value.isprintable() or terminal_value(value) != value:
        console.print(f"Use invarlock {action} --help for the required paths.")
        return
    if value.startswith("-"):
        value = "./" + value
    console.print(
        shlex.join(("invarlock", action, value, *options)),
        soft_wrap=True,
        markup=False,
        highlight=False,
    )


def evaluation_hint(console: Console, message: str, *, mode: str) -> None:
    if "request is unavailable" in message:
        console.print(
            "Check the request path or create an example with invarlock evaluate --init demo."
        )
    elif "exist" in message and ("destination" in message or "output" in message):
        console.print(
            "Keep the original evidence. Choose a new --output inside the request directory."
        )
    elif "signing key" in message.lower() or "--signing-key" in message:
        console.print(
            "For a signed handoff, supply the evaluator's Ed25519 key with --signing-key."
        )
        if mode in {"captured", "judge_import", "judge_collect"}:
            console.print(
                "For local review only, use --unsigned without a signing key."
            )


def report_hint(console: Console, message: str) -> None:
    if "exist" in message or "output" in message or "destination" in message:
        console.print(
            "Choose new output paths outside the evidence directory. Keep any files already written."
        )
    elif "manifest is unavailable" in message:
        console.print(
            "Use the evidence directory containing manifest.json. In the starter, run invarlock report artifacts/evidence."
        )
    else:
        console.print(
            "Check the evidence directory and its original files. See invarlock report --help."
        )
