"""Recipient-side verification of named workflow schedules."""

import json
import re
from pathlib import Path

import click
import typer

from invarlock.cli.guidance import WorkflowCommand

# Typer versions with a bundled parser expose its errors through TyperException.
_PARSE_ERRORS = (click.UsageError, getattr(typer, "TyperException", click.UsageError))


def _rejection(message: str, json_out: bool) -> typer.Exit:
    typer.echo(
        json.dumps({"verified": False, "error": message}) if json_out else message
    )
    return typer.Exit(4)


class VerifyCommand(WorkflowCommand):
    """Keep malformed schedule arguments on the verification error channel."""

    def parse_args(self, ctx: object, args: list[str]) -> list[str]:
        # Typer can supply its own Context instead of the installed Click type.
        if not isinstance(ctx, self.context_class):
            raise TypeError("Expected the command's parser context.")
        # Click consumes the argument list even if parsing fails.
        schedule = any(a.partition("=")[0] == "--workflow-run" for a in args)
        json_out = "--json" in args
        try:
            remaining = super().parse_args(ctx, args)
            # A missing option value can make Click consume the --json flag.
            if schedule and json_out and not ctx.params.get("json_out"):
                raise click.UsageError("Missing option value.")
            return remaining
        except _PARSE_ERRORS as exc:
            if not schedule or exc.exit_code != 2:
                raise
            raise _rejection(
                "Supply a requirements file and repeat --workflow-run NAME=EVIDENCE.",
                json_out,
            ) from None


def qualify(
    source: Path, entries: list[str], explicit: frozenset[str], json_out: bool
) -> None:
    """Only the requirements file supplies trust inputs for this comparison."""
    if explicit - {"evidence", "workflow_run", "json_out"}:
        raise _rejection(
            "Unsupported option for workflow schedule verification.", json_out
        )
    if not source.is_file() or source.is_symlink():
        raise _rejection("Supply a separate schedule requirements file.", json_out)
    if not 2 <= len(entries) <= 32:
        raise _rejection("Provide 2 to 32 named runs with --workflow-run.", json_out)
    runs: dict[str, Path] = {}
    for item in entries:
        name, _, path = item.partition("=")
        if (
            not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,63}", name)
            or not path.strip()
            or name in runs
        ):
            raise _rejection(
                "Each --workflow-run needs a unique NAME=EVIDENCE pair.", json_out
            )
        runs[name] = Path(path)

    from invarlock import workflows

    try:
        result = workflows.qualify_schedules(source, runs)
        status = result["result"]
        if (
            result["verified"] is not True
            or status not in {"qualified", "changed", "insufficient_evidence"}
            or not isinstance(result["roles"], dict)
            or result["owner_decision"] is not None
        ):
            raise ValueError("invalid result")
        if json_out:
            output = json.dumps(result, allow_nan=False)
        else:
            label = status.replace("_", " ")
            output = f"Evidence verified · Schedule {label} · Owner decision pending"
    except (OSError, ValueError, LookupError, TypeError, RuntimeError, ArithmeticError):
        # Input paths, worker diagnostics and answer text may be private.
        raise _rejection(
            "Could not verify schedule requirements and all named runs.", json_out
        ) from None
    typer.echo(output)
    if status != "qualified":
        raise typer.Exit(1)
