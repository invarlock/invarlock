"""Workflow-plan routes for the existing three public commands."""

import json
from pathlib import Path
from typing import Any

import typer

from invarlock._evidence_pack_values import NativeEncoderError
from invarlock.captured_contracts import atomic_write
from invarlock.cli.guidance import terminal_value
from invarlock.workflows import (
    collect,
    preflight,
    storage_requirements,
)
from invarlock.workflows.assessments import export_requests
from invarlock.workflows.collection import _collect_all
from invarlock.workflows.contracts import ROLES, SIDES, Doc, require
from invarlock.workflows.evidence import (
    _PublicationSyncError,
    _publish,
    _verify_and_sign,
)
from invarlock.workflows.report import (
    ADVISORY,
    check_destinations,
    notices,
    observation_lines,
    pending_critical,
    pending_warning,
    report,
    selection_lines,
    workflow_lines,
    write_outputs,
)

_ERRORS = (
    OSError,
    ValueError,
    KeyError,
    TypeError,
    RuntimeError,
    IndexError,
    ArithmeticError,
)


def execute(
    command: str,
    ctx: typer.Context,
    *,
    json_out: bool,
    trust: Path | None,
    source: Path | None,
    **options: Any,
) -> None:
    try:
        explicit = {
            k
            for k in ctx.params
            if getattr(ctx.get_parameter_source(k), "name", None) == "COMMANDLINE"
        }
        allowed = (
            {"json_out", "trust_profile", "evidence"}
            if command != "evaluate"
            else {
                "json_out",
                "request",
                "workflow_trust",
                "parallel_preflight",
                "probe_tool_turn",
                "check_workers",
                "workflow_stage",
                "workflow_service",
                "journal",
                "resources",
                "max_batches",
                "workflow_control",
                "signing_key",
                "output",
                "preflight",
                "fail_on_policy",
            }
        )
        if command == "report":
            allowed.update(("explain", "case_id"))
        if command == "verify":
            allowed.update(("receipt", "verifier_signing_key", "verifier_identity"))
        if command in {"verify", "report"}:
            allowed.update(("insights", "html"))
        require(not explicit - allowed, "unsupported option for workflow evidence")
        if not trust or not source:
            raise ValueError(
                "workflow plan or evidence and independent trust file required"
            )
        result: Doc
        outputs: dict[str, Path] = {}
        signed_receipt = None
        if command in {"verify", "report"}:
            outputs = {
                name: path
                for name in ("receipt", "html", "insights")
                if (path := options.get(name)) is not None
            }
            check_destinations(source, *outputs.values())
            options.pop("html", None)
            options.pop("insights", None)
            if command == "report":
                result = report(source, trust, **options)
            else:
                result, signed_receipt = _verify_and_sign(source, trust, **options)
        else:
            phase = options["phase"] or "all"
            service = options.get("service")
            if service is not None:
                require(
                    {"workflow_trust", "workflow_stage", "workflow_service"} <= explicit
                    and len(ctx.params["workflow_stage"]) == 1
                    and len(ctx.params["workflow_service"]) == 1
                    and phase in SIDES
                    and not options["preflight"],
                    "Use one --workflow-service permit with --workflow-trust and "
                    "one --workflow-stage baseline or subject without --preflight",
                )
            check_workers = options.get("check_workers")
            require(
                check_workers is None
                or (phase == "checks" and not options["preflight"]),
                "check workers require --workflow-stage checks",
            )
            probe = options.get("probe_tool_turn", False)
            require(
                not probe or (options["preflight"] and phase == "all"),
                "--probe-tool-turn requires workflow --preflight",
            )
            parallel = options.get("parallel", False)
            require(
                not parallel or (options["preflight"] and phase == "all"),
                "parallel preflight requires workflow --preflight",
            )
            require(
                phase in (*ROLES, "publish", "mask", "assess", "all", "storage"),
                "unsupported workflow stage",
            )
            control = options.get("control")
            require(
                control is None
                or (
                    phase in ("baseline", "subject", "judge")
                    and not options["preflight"]
                ),
                "control requires one collection stage",
            )
            resources = options["resources"]
            journal = options["journal"] or source.parent / "journal"
            key = options["key"]
            if phase == "assess":
                require(
                    explicit
                    <= {
                        "request",
                        "workflow_trust",
                        "workflow_stage",
                        "journal",
                        "output",
                        "json_out",
                    }
                    and options["output"] is not None,
                    "assessment export needs a fresh private output directory",
                )
                result = export_requests(source, trust, journal, options["output"])
            elif phase == "storage":
                require(
                    explicit
                    <= {"request", "workflow_trust", "workflow_stage", "json_out"},
                    "storage only needs the plan and independent trust file",
                )
                result = storage_requirements(source, trust)
            elif options["preflight"]:
                require(
                    not explicit
                    & {"workflow_stage", "max_batches", "fail_on_policy", "output"},
                    "preflight cannot collect or publish",
                )
                result = preflight(
                    source,
                    trust,
                    resources=resources,
                    parallel=parallel,
                    probe_tool_turn=probe,
                )
            else:
                if not key:
                    raise ValueError("workflow collection requires a host signing key")
                require(
                    phase in (*ROLES, "mask") or options["maximum"] is None,
                    "select one collection stage for a batch limit",
                )
                require(
                    phase in ("all", "publish")
                    or not explicit & {"fail_on_policy", "output"},
                    "publication options require a publication stage",
                )
                approved = None
                if phase == "all":
                    approved = _collect_all(
                        source,
                        trust,
                        key,
                        journal,
                        resources=resources,
                    )
                if phase in ("all", "publish"):
                    result = _publish(
                        source,
                        trust,
                        key,
                        journal,
                        options["output"] or source.parent / "evidence",
                        approved=approved,
                    )
                else:
                    result = collect(
                        source,
                        trust,
                        key,
                        journal,
                        phase,
                        resources=resources,
                        max_batches=options["maximum"],
                        control=control,
                        check_workers=1 if check_workers is None else check_workers,
                        **({"service": service} if service is not None else {}),
                    )
    except _ERRORS as exc:
        reason = (
            str(exc)
            if isinstance(exc, (ValueError, NativeEncoderError, _PublicationSyncError))
            else "invalid, missing or inaccessible workflow input or worker"
        )
        typer.echo(
            json.dumps({"verified": False, "error": reason[:256]})
            if json_out
            else terminal_value(reason[:256])
        )
        raise typer.Exit(2 if command == "evaluate" else 4) from exc
    if outputs:
        _save_review(result, source, outputs, signed_receipt, json_out)
    if json_out:
        typer.echo(json.dumps(result, allow_nan=False))
    elif "policy_result" in result:
        _print_review(result)
    else:
        typer.echo(json.dumps(result, indent=2))
    if options.get("gate") and result.get("policy_result") != "pass":
        raise typer.Exit(7)


def _headline(result: Doc) -> str:
    return (
        f"Evidence verified · Policy {result['policy_result']} · Owner decision pending"
    )


def _save_review(
    result: Doc,
    source: Path,
    outputs: dict[str, Path],
    signed_receipt: bytes | None,
    json_out: bool,
) -> None:
    """Count only confirmed writes. A post-rename failure can leave a file."""
    written: list[str] = []
    for name, path in outputs.items():
        try:
            if name == "receipt":
                assert signed_receipt is not None
                atomic_write(path, signed_receipt)
            elif name == "html":
                write_outputs(result, source, path, None)
            else:
                write_outputs(result, source, None, path)
        except _ERRORS as exc:
            message = f"Could not confirm {name} output. Inspect the destination before retrying."
            if json_out:
                typer.echo(
                    json.dumps(
                        {
                            "ok": False,
                            "verified": True,
                            "policy_result": result["policy_result"],
                            "owner_decision": result["owner_decision"],
                            "synthetic": result["synthetic"],
                            "requested_outputs": list(outputs),
                            "written_outputs": written,
                            "failed_output": name,
                            "error": message,
                        }
                    )
                )
            else:
                typer.echo(_headline(result))
                if result["synthetic"]:
                    typer.echo("Synthetic measurements")
                typer.echo("Confirmed outputs · " + (", ".join(written) or "none"))
                typer.echo(message)
            raise typer.Exit(1) from exc
        written.append(name)


def _print_review(result: Doc) -> None:
    typer.echo(_headline(result))
    for note in notices(result):
        typer.echo(note)
    selected = set(result.get("case_selection", {}).get("case_ids", ()))
    if selected:
        for line in selection_lines(result):
            typer.echo(terminal_value(line))
    explanation = result.get("explanation")
    if explanation:
        typer.echo(ADVISORY)
    for w in result["workflows"]:
        typer.echo(
            terminal_value(
                f"{w['id']}  {w['policy_result']}  {w['variant_results']['matched']} matched variants"
            )
        )
        if pending := pending_critical(w):
            typer.echo("  " + pending_warning(w, pending))
            for slot in pending:
                typer.echo(terminal_value("    " + slot))
        if selected and w["critical_failures"]:
            typer.echo(f"  Critical failures {len(w['critical_failures'])}")
            for slot in w["critical_failures"]:
                typer.echo(terminal_value("    " + slot))
        if explanation:
            for line in workflow_lines(explanation, w["id"]):
                typer.echo(terminal_value("  " + line))
            for row in w["variants"]:
                if selected and row["id"] not in selected:
                    continue
                typer.echo(terminal_value("  " + row["id"]))
                for line in observation_lines(explanation["variants"][row["id"]], row):
                    typer.echo(terminal_value("    " + line))
