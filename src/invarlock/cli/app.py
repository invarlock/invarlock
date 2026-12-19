"""The InvarLock command line."""

from __future__ import annotations

import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

import typer
from rich.console import Console
from rich.markdown import Markdown

from invarlock.cli.guidance import (
    LOCAL_EXAMPLE,
    CoreCommandGroup,
    WorkflowCommand,
    evaluation_hint,
    report_hint,
    show_command,
)
from invarlock.evaluation_comparison.capacity import DEFAULT_MAX_BOOTSTRAP_DRAWS
from invarlock.security import enforce_default_security

app = typer.Typer(
    name="invarlock",
    cls=CoreCommandGroup,
    add_completion=False,
    no_args_is_help=False,
    invoke_without_command=True,
    help=(
        "Check a model change against your release policy.\n"
        "\n" + LOCAL_EXAMPLE + "\n\nFor a signed handoff, see invarlock verify --help."
    ),
)
console = Console(markup=False, highlight=False)


def _print_judge_precision(precision: dict[str, Any] | None) -> None:
    if precision is None:
        return
    if not precision["minimum_units_met"]:
        console.print(
            f"Sample count: {precision['independent_units']} independent units; "
            f"policy requires at least {precision['minimum_units']}."
        )
    for key, label in (
        ("paired_effect", "Paired effect"),
        ("subject_score", "Subject score"),
    ):
        row = precision[key]
        if row.get("role") == "descriptive":
            continue
        status = {
            "within_limit": "meets the width limit for all scores",
            "unattainable": "cannot meet the width limit",
            "not_guaranteed": "width limit is not guaranteed",
        }[row["status"]]
        console.print(
            f"{label} precision: {status}; width <= {row['maximum_width_upper_bound']}; "
            f"policy limit {precision['maximum_interval_width']}."
        )
        needed = row["units_for_guaranteed_width"]
        if needed is None:
            console.print(
                f"No guarantee within the {precision['unit_search_limit']}-unit plan limit."
            )
        else:
            console.print(f"Independent units for guaranteed width: {needed}.")
    console.print(
        "Precision assumes complete collection and independent units; it does not predict acceptance."
    )


def _setup_result(
    action: str | None,
    *,
    details: dict[str, Any] | None = None,
    errors: list[str] | None = None,
) -> dict[str, Any]:
    from jsonschema import Draft202012Validator

    from invarlock.public_contracts import load_evaluation_setup_result_schema

    result = {
        "format_version": "invarlock/evaluation-setup-v1",
        "action": action,
        "ok": not errors,
        "details": details,
        "errors": [error[:1024] for error in (errors or [])[:16]],
    }
    Draft202012Validator(load_evaluation_setup_result_schema()).validate(result)
    return result


def _write_setup_file(path: Path, payload: bytes) -> None:
    from invarlock.captured_contracts import atomic_write

    try:
        atomic_write(path, payload)
    except FileExistsError as exc:
        raise ValueError(f"setup file already exists: {path.name}") from exc


def _publish_setup_directory(directory: Path, artifacts: dict[str, bytes]) -> None:
    from invarlock.filesystem import publish_directory_no_replace
    from invarlock.filesystem.staged_directory import staged_directory

    directory = directory.absolute()
    if directory.exists() or directory.is_symlink():
        raise ValueError("setup directory must not already exist")
    with staged_directory(
        directory, prefix=".evaluation-setup-", create_parents=True
    ) as stage:
        for relative, raw in artifacts.items():
            _write_setup_file(stage.path / relative, raw)
        stage.require_exact_files(artifacts)
        stage.publish(publish_directory_no_replace)


def _run_setup_action(
    action: str,
    *,
    directory: Path | None,
    example: str,
    case_file: Path | None,
    case_set_output: Path | None,
    json_out: bool,
) -> None:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from invarlock.captured_contracts import read_file
    from invarlock.cli.evaluation_setup import starter_artifacts
    from invarlock.evaluation_record_contracts.contracts import (
        MAX_INPUT_BYTES,
        EvaluationRecordsError,
    )
    from invarlock.evaluation_records.cases import canonical_case_set, case_set_digest
    from invarlock.evidence_pack_contract import canonical_json_bytes
    from invarlock.evidence_pack_integrity import public_key_fingerprint
    from invarlock.evidence_pack_json import parse_json_bytes

    details: dict[str, object]
    try:
        if action == "init":
            assert directory is not None
            if directory.exists():
                raise EvaluationRecordsError("init directory must not already exist")
            _publish_setup_directory(directory, starter_artifacts(example))
            details = {
                "directory": str(directory),
                "request": str(directory / "request.yaml"),
                "example": example,
            }
        elif action == "keygen":
            assert directory is not None
            if directory.exists():
                raise EvaluationRecordsError("keygen directory must not already exist")
            key = Ed25519PrivateKey.generate()
            private = key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
            public = key.public_key().public_bytes(
                serialization.Encoding.PEM,
                serialization.PublicFormat.SubjectPublicKeyInfo,
            )
            _publish_setup_directory(
                directory, {"private.pem": private, "public.pem": public}
            )
            details = {
                "private_key": str(directory / "private.pem"),
                "public_key": str(directory / "public.pem"),
                "public_key_fingerprint": public_key_fingerprint(key.public_key()),
            }
        else:
            assert case_file is not None
            document = parse_json_bytes(
                read_file(case_file, MAX_INPUT_BYTES), label="case set"
            )
            if not isinstance(document, dict):
                raise EvaluationRecordsError("planned case set must be an object")
            cases = canonical_case_set(document)
            output = None
            if case_set_output is not None:
                _write_setup_file(case_set_output, canonical_json_bytes(cases))
                output = str(case_set_output)
            details = {
                "case_count": len(cases["cases"]),
                "case_set_digest": case_set_digest(cases),
                "output": output,
            }
        setup_result = _setup_result(action, details=details)
    except (
        EvaluationRecordsError,
        OSError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
        setup_result = _setup_result(action, errors=[str(exc)])
    if json_out:
        _echo_json(canonical_json_bytes(setup_result).decode("utf-8"))
    elif setup_result["ok"]:
        assert setup_result["details"] is not None
        for key, value in setup_result["details"].items():
            console.print(f"{_terminal_text(key)}: {_terminal_text(value)}")
        if action == "init" and directory:
            if example == "native-judge":
                console.print(
                    "Read README.md in the new directory before configuring the models and judge."
                )
            else:
                console.print(
                    "Run these commands here to review the synthetic results offline."
                )
                show_command(
                    console, "evaluate", directory / "request.yaml", "--unsigned"
                )
                show_command(
                    console,
                    "report",
                    directory / "artifacts/evidence",
                    "--html",
                    str(directory / "artifacts/report.html"),
                )
    else:
        for error in setup_result["errors"]:
            console.print(f"FAIL {_terminal_text(error)}")
            if "exist" in error:
                console.print("Choose a new destination and keep the existing files.")
    if not setup_result["ok"]:
        raise typer.Exit(2)


def _emit_version() -> None:
    try:
        resolved = version("invarlock")
    except PackageNotFoundError:
        try:
            from invarlock import __version__ as resolved
        except (ImportError, ModuleNotFoundError):
            resolved = "unknown"
    console.print(f"InvarLock {_terminal_text(resolved)}")


def _version_callback(value: bool) -> None:
    if value:
        _emit_version()
        raise typer.Exit()


def _finish_policy_gate(verdict: str | None) -> None:
    if verdict == "pass":
        return
    if verdict in {"fail", "regression", "insufficient_evidence"}:
        raise typer.Exit(7)
    typer.echo(
        "Evidence was published, but its policy outcome is unavailable for gating.",
        err=True,
    )
    raise typer.Exit(2)


def _terminal_text(value: object) -> str:
    """Render untrusted dynamic text without active terminal controls."""
    from invarlock.report_presentation import terminal_text

    return terminal_text(str(value))


def _echo_json(value: str) -> None:
    """Escape terminal controls while preserving parsed JSON string values."""
    body = value.rstrip("\r\n")
    typer.echo(_terminal_text(body) + value[len(body) :])


def _print_captured_metrics(metrics: tuple[dict[str, Any], ...]) -> None:
    # Keep the recorded order within each group. Show unresolved results first.
    for metric in sorted(metrics, key=lambda item: item["decision"] == "pass"):
        name = _terminal_text(metric["name"])
        scope = _terminal_text(metric["slice"])
        decision = _terminal_text(metric["decision"])
        console.print(
            f"{name} / {scope}: {decision}\n"
            f"  {metric['usable_count']} usable pair{'s' if metric['usable_count'] != 1 else ''} · "
            f"{metric['missing_count']} missing result{'s' if metric['missing_count'] != 1 else ''}"
        )
        if metric["reasons"]:
            reasons = "; ".join(_terminal_text(v) for v in metric["reasons"])
            console.print(f"  Recorded reasons: {reasons}")


@app.callback()
def _root(
    ctx: typer.Context,
    version_requested: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the installed InvarLock version and exit.",
    ),
) -> None:
    """Apply the fail-closed process defaults shared by all commands."""

    del version_requested
    if ctx.invoked_subcommand is None:
        # Custom help is returned by Click, rather than printed by Rich.
        typer.echo(ctx.get_help(), color=ctx.color)
        raise typer.Exit(2)
    enforce_default_security()


@app.command(
    cls=WorkflowCommand,
    name="evaluate",
    short_help="Run or import a comparison and create evidence.",
    help=(
        LOCAL_EXAMPLE
        + "\n\nRun a comparison or import captured results or retained judge measurements. "
        "Check your own request first with --preflight.\n\n"
        "Signed handoff: evaluate REQUEST → verify EVIDENCE → report EVIDENCE.\n\n"
        "Unsigned local use: evaluate REQUEST --unsigned → report EVIDENCE (captured or judge)."
    ),
)
def evaluate(  # noqa: C901
    ctx: typer.Context,
    request: Path | None = typer.Argument(
        None,
        metavar="REQUEST",
        exists=False,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=False,
        help="Closed evaluation request YAML.",
    ),
    signing_key: Path | None = typer.Option(
        None,
        "--signing-key",
        envvar="INVARLOCK_SIGNING_KEY",
        help="Ed25519 evidence-signing key for a signed handoff.",
        rich_help_panel="Signing and execution authorization",
    ),
    allow_installed_scorers: bool = typer.Option(
        False,
        "--allow-installed-scorers",
        envvar="INVARLOCK_ALLOW_INSTALLED_SCORERS",
        help=(
            "Authorize loading the exact installed scorer extension bound by the "
            "request and policy. Installed scorer code executes in this process."
        ),
        rich_help_panel="Signing and execution authorization",
    ),
    json_out: bool = typer.Option(
        False,
        "--json",
        help="Emit one machine-readable result object.",
        rich_help_panel="Output and workflow",
    ),
    preflight: bool = typer.Option(
        False,
        "--preflight",
        help=(
            "Validate request, authenticated inputs, provider resources, local "
            "runtime images, key, and destination without workers or publication."
        ),
        rich_help_panel="Output and workflow",
    ),
    fail_on_policy: bool = typer.Option(
        False,
        "--fail-on-policy",
        help="Exit 7 after publication when the recorded policy does not pass.",
        rich_help_panel="Output and workflow",
    ),
    unsigned: bool = typer.Option(
        False,
        "--unsigned",
        help="Publish captured or judge evaluation as unsigned local evidence.",
        rich_help_panel="Signing and execution authorization",
    ),
    max_bootstrap_draws: int = typer.Option(
        DEFAULT_MAX_BOOTSTRAP_DRAWS,
        "--max-bootstrap-draws",
        min=0,
        help="Caller-owned work allowance for the complete captured comparison.",
        rich_help_panel="Signing and execution authorization",
    ),
    request_root: Path | None = typer.Option(
        None,
        "--request-root",
        hidden=True,
        help="Resolve request-relative inputs against this authenticated directory.",
        rich_help_panel="Output and workflow",
    ),
    baseline_run: Path | None = typer.Option(
        None,
        "--baseline-run",
        help="Captured or judge baseline run override, caller-relative and confined to request root.",
        rich_help_panel="Output and workflow",
    ),
    subject_run: Path | None = typer.Option(
        None,
        "--subject-run",
        help="Captured or judge subject run override (candidate), relative to the caller and confined to the request root.",
        rich_help_panel="Output and workflow",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help="Evidence destination override, caller-relative and confined to request root.",
        rich_help_panel="Output and workflow",
    ),
    init_directory: Path | None = typer.Option(
        None,
        "--init",
        metavar="DIRECTORY",
        help="Create a captured example or native judge starter without a request.",
        rich_help_panel="Evaluation setup",
    ),
    example: str = typer.Option(
        "review",
        "--example",
        help="Starter for --init: review (default), classification, extraction, judge (recorded ratings), or native-judge (model generation and judging).",
        rich_help_panel="Evaluation setup",
    ),
    keygen_directory: Path | None = typer.Option(
        None,
        "--keygen",
        metavar="DIRECTORY",
        help="Create generic Ed25519 private/public key material.",
        rich_help_panel="Evaluation setup",
    ),
    freeze_cases: Path | None = typer.Option(
        None,
        "--freeze-cases",
        metavar="FILE",
        help="Validate and optionally canonicalize an evaluation case set.",
        rich_help_panel="Evaluation setup",
    ),
    case_set_output: Path | None = typer.Option(
        None,
        "--case-set-output",
        metavar="FILE",
        help="No-replace output for --freeze-cases.",
        rich_help_panel="Evaluation setup",
    ),
    runtime_profile: Path | None = typer.Option(
        None,
        "--runtime-profile",
        help="Explicit runtime resource JSON; CLI overrides profile, then environment/defaults. Run mode only.",
        rich_help_panel="Runtime resources (advanced)",
    ),
    runtime_image: str | None = typer.Option(
        None,
        "--runtime-image",
        envvar="INVARLOCK_RUNTIME_IMAGE",
        help="Local OCI image reference; must be digest-bearing or paired with --runtime-image-digest.",
        rich_help_panel="Runtime resources (advanced)",
    ),
    runtime_image_digest: str | None = typer.Option(
        None,
        "--runtime-image-digest",
        envvar="INVARLOCK_RUNTIME_IMAGE_DIGEST",
        help="Pinned lowercase OCI sha256 digest for delegated run execution.",
        rich_help_panel="Runtime resources (advanced)",
    ),
    baseline_runtime_image: str | None = typer.Option(
        None,
        "--baseline-runtime-image",
        envvar="INVARLOCK_BASELINE_RUNTIME_IMAGE",
        help="Optional digest-pinned baseline image override.",
        rich_help_panel="Runtime resources (advanced)",
    ),
    baseline_runtime_image_digest: str | None = typer.Option(
        None,
        "--baseline-runtime-image-digest",
        envvar="INVARLOCK_BASELINE_RUNTIME_IMAGE_DIGEST",
        help="Pinned baseline image digest; defaults to --runtime-image-digest.",
        rich_help_panel="Runtime resources (advanced)",
    ),
    subject_runtime_image: str | None = typer.Option(
        None,
        "--subject-runtime-image",
        envvar="INVARLOCK_SUBJECT_RUNTIME_IMAGE",
        help="Optional digest-pinned subject image override.",
        rich_help_panel="Runtime resources (advanced)",
    ),
    subject_runtime_image_digest: str | None = typer.Option(
        None,
        "--subject-runtime-image-digest",
        envvar="INVARLOCK_SUBJECT_RUNTIME_IMAGE_DIGEST",
        help="Pinned subject image digest; defaults to --runtime-image-digest.",
        rich_help_panel="Runtime resources (advanced)",
    ),
    container_engine: str | None = typer.Option(
        None,
        "--container-engine",
        envvar="INVARLOCK_CONTAINER_ENGINE",
        help="Closed OCI engine selection: docker or podman.",
        rich_help_panel="Runtime resources (advanced)",
    ),
    runtime_device: str | None = typer.Option(
        None,
        "--runtime-device",
        envvar="INVARLOCK_RUNTIME_DEVICE",
        help="Default container device: cpu, cuda, or cuda:<index>.",
        rich_help_panel="Runtime resources (advanced)",
    ),
    baseline_runtime_device: str | None = typer.Option(
        None,
        "--baseline-runtime-device",
        envvar="INVARLOCK_BASELINE_RUNTIME_DEVICE",
        help="Optional baseline device override.",
        rich_help_panel="Runtime resources (advanced)",
    ),
    subject_runtime_device: str | None = typer.Option(
        None,
        "--subject-runtime-device",
        envvar="INVARLOCK_SUBJECT_RUNTIME_DEVICE",
        help="Optional subject device override.",
        rich_help_panel="Runtime resources (advanced)",
    ),
    runtime_entrypoint: str | None = typer.Option(
        None,
        "--runtime-entrypoint",
        envvar="INVARLOCK_RUNTIME_ENTRYPOINT",
        help="Worker entrypoint profile: auto, python, or nvidia.",
        rich_help_panel="Runtime resources (advanced)",
    ),
    baseline_runtime_entrypoint: str | None = typer.Option(
        None,
        "--baseline-runtime-entrypoint",
        envvar="INVARLOCK_BASELINE_RUNTIME_ENTRYPOINT",
        help="Optional baseline worker entrypoint profile override.",
        rich_help_panel="Runtime resources (advanced)",
    ),
    subject_runtime_entrypoint: str | None = typer.Option(
        None,
        "--subject-runtime-entrypoint",
        envvar="INVARLOCK_SUBJECT_RUNTIME_ENTRYPOINT",
        help="Optional subject worker entrypoint profile override.",
        rich_help_panel="Runtime resources (advanced)",
    ),
    runtime_cpus: str | None = typer.Option(
        None,
        "--runtime-cpus",
        envvar="INVARLOCK_RUNTIME_CPUS",
        help="Hard CPU limit applied independently to each OCI worker.",
        rich_help_panel="Runtime resources (advanced)",
    ),
    runtime_memory_mib: str | None = typer.Option(
        None,
        "--runtime-memory-mib",
        envvar="INVARLOCK_RUNTIME_MEMORY_MIB",
        help="Hard memory limit in MiB applied independently to each OCI worker.",
        rich_help_panel="Runtime resources (advanced)",
    ),
    runtime_user: str | None = typer.Option(
        None,
        "--runtime-user",
        envvar="INVARLOCK_RUNTIME_USER",
        help="Non-root numeric UID:GID used by both OCI workers.",
        rich_help_panel="Runtime resources (advanced)",
    ),
) -> None:
    """Produce the canonical evidence pack described by REQUEST."""

    setup_values = (init_directory, keygen_directory, freeze_cases)
    selected = [value is not None for value in setup_values]
    action = (
        "init"
        if init_directory is not None
        else "keygen"
        if keygen_directory is not None
        else "freeze_cases"
        if freeze_cases is not None
        else None
    )
    setup_option_names = {
        "baseline_run",
        "subject_run",
        "output",
        "signing_key",
        "allow_installed_scorers",
        "preflight",
        "fail_on_policy",
        "unsigned",
        "max_bootstrap_draws",
        "request_root",
        "runtime_profile",
        "runtime_image",
        "runtime_image_digest",
        "baseline_runtime_image",
        "baseline_runtime_image_digest",
        "subject_runtime_image",
        "subject_runtime_image_digest",
        "container_engine",
        "runtime_device",
        "baseline_runtime_device",
        "subject_runtime_device",
        "runtime_entrypoint",
        "baseline_runtime_entrypoint",
        "subject_runtime_entrypoint",
        "runtime_cpus",
        "runtime_memory_mib",
        "runtime_user",
    }
    explicit_setup_controls = [
        name
        for name in setup_option_names
        if getattr(ctx.get_parameter_source(name), "name", None) == "COMMANDLINE"
    ]
    setup_error: str | None = None
    if sum(selected) > 1:
        setup_error = "setup actions are mutually exclusive"
    elif action is not None:
        if request is not None:
            setup_error = "setup actions do not accept a positional request"
        elif explicit_setup_controls:
            setup_error = (
                "setup actions cannot be combined with evaluation options: "
                + ", ".join(sorted(explicit_setup_controls))
            )
        elif action == "init" and (
            case_set_output is not None
            or freeze_cases is not None
            or keygen_directory is not None
        ):
            setup_error = "--init cannot be combined with other setup actions"
        elif action == "keygen" and (
            getattr(ctx.get_parameter_source("example"), "name", None) == "COMMANDLINE"
            or case_set_output is not None
        ):
            setup_error = "--keygen accepts no setup options"
        elif (
            action == "freeze_cases"
            and getattr(ctx.get_parameter_source("example"), "name", None)
            == "COMMANDLINE"
        ):
            setup_error = "--freeze-cases cannot use --example"
    elif request is None:
        setup_error = "a request or exactly one setup action is required"
    elif (
        case_set_output is not None
        or getattr(ctx.get_parameter_source("example"), "name", None) == "COMMANDLINE"
    ):
        setup_error = "--example and --case-set-output require a setup action"
    if setup_error is not None:
        result = _setup_result(None, errors=[setup_error]) if json_out else None
        if json_out:
            from invarlock.evidence_pack_contract import canonical_json_bytes

            _echo_json(canonical_json_bytes(result).decode("utf-8"))
        else:
            console.print(f"FAIL {_terminal_text(setup_error)}")
            console.print(
                "Supply a request file or start with invarlock evaluate --init demo."
            )
        raise typer.Exit(2)
    if preflight and fail_on_policy:
        raise typer.BadParameter("--fail-on-policy cannot be used with --preflight")
    if action is not None:
        _run_setup_action(
            action,
            directory=init_directory or keygen_directory,
            example=example,
            case_file=freeze_cases,
            case_set_output=case_set_output,
            json_out=json_out,
        )
        return

    from invarlock.captured_evaluation import (
        CapturedEvaluationError,
        CapturedEvaluationPreflightResult,
        CapturedEvaluationTransactionResult,
    )
    from invarlock.cli.evaluation_workflow import (
        EvaluationOptions,
        execute_evaluation,
    )
    from invarlock.core.evaluation_request import (
        EvaluationRequestError,
        evaluation_request_mode,
    )
    from invarlock.evaluation_oci import (
        OciEvaluationError,
    )
    from invarlock.evaluation_transaction import (
        EvaluationPreflightError,
        EvaluationPreflightResult,
        EvaluationTransactionError,
        EvaluationTransactionResult,
    )
    from invarlock.evidence_pack_json import StrictJsonError
    from invarlock.judge_measurements.workflow import (
        JudgeWorkflowError,
        JudgeWorkflowResult,
    )

    evaluation_result: (
        JudgeWorkflowResult
        | CapturedEvaluationPreflightResult
        | CapturedEvaluationTransactionResult
        | EvaluationPreflightResult
        | EvaluationTransactionResult
    )
    assert request is not None
    request_mode: Literal[
        "captured", "runtime", "run", "import", "judge_import", "judge_collect"
    ] = "runtime"
    command_line = frozenset(
        name
        for name in ctx.params
        if getattr(ctx.get_parameter_source(name), "name", None) == "COMMANDLINE"
    )
    initial_mode: (
        Literal["captured", "runtime", "run", "import", "judge_import", "judge_collect"]
        | None
    ) = None
    try:
        try:
            request_mode = evaluation_request_mode(request)
            initial_mode = request_mode
        except EvaluationRequestError:
            pass
        outcome = execute_evaluation(
            EvaluationOptions(
                request=request,
                signing_key=signing_key,
                allow_installed_scorers=allow_installed_scorers,
                preflight=preflight,
                unsigned=unsigned,
                max_bootstrap_draws=max_bootstrap_draws,
                request_root=request_root,
                baseline_run=baseline_run,
                subject_run=subject_run,
                output=output,
                runtime_profile=runtime_profile,
                runtime_image=runtime_image,
                runtime_image_digest=runtime_image_digest,
                baseline_runtime_image=baseline_runtime_image,
                baseline_runtime_image_digest=baseline_runtime_image_digest,
                subject_runtime_image=subject_runtime_image,
                subject_runtime_image_digest=subject_runtime_image_digest,
                container_engine=container_engine,
                runtime_device=runtime_device,
                baseline_runtime_device=baseline_runtime_device,
                subject_runtime_device=subject_runtime_device,
                runtime_entrypoint=runtime_entrypoint,
                baseline_runtime_entrypoint=baseline_runtime_entrypoint,
                subject_runtime_entrypoint=subject_runtime_entrypoint,
                runtime_cpus=runtime_cpus,
                runtime_memory_mib=runtime_memory_mib,
                runtime_user=runtime_user,
            ),
            command_line=command_line,
            initial_mode=initial_mode,
        )
        evaluation_result = outcome.result
        request_mode = outcome.request_mode
    except JudgeWorkflowError as exc:
        if json_out:
            _echo_json(exc.as_json())
        else:
            console.print(f"FAIL {_terminal_text(exc)}", markup=False)
            evaluation_hint(console, str(exc), mode=request_mode)
        raise typer.Exit(exc.exit_code) from exc
    except (
        EvaluationPreflightError,
        EvaluationRequestError,
        EvaluationTransactionError,
        CapturedEvaluationError,
        OciEvaluationError,
        StrictJsonError,
    ) as exc:
        failure: EvaluationPreflightError | EvaluationTransactionError
        if preflight:
            failure = (
                exc
                if isinstance(exc, EvaluationPreflightError)
                else EvaluationPreflightError(str(exc))
            )
        else:
            failure = (
                exc
                if isinstance(exc, EvaluationTransactionError)
                else EvaluationTransactionError(str(exc))
            )
        if request_mode == "captured" or isinstance(exc, CapturedEvaluationError):
            failure.captured = True
            if isinstance(failure, EvaluationPreflightError):
                failure.unsigned = unsigned
        if json_out:
            _echo_json(failure.as_json())
        else:
            console.print(f"FAIL {_terminal_text(failure)}", markup=False)
            evaluation_hint(console, str(failure), mode=request_mode)
        raise typer.Exit(failure.exit_code) from exc
    if isinstance(evaluation_result, JudgeWorkflowResult):
        payload = evaluation_result.payload
        if json_out:
            _echo_json(evaluation_result.as_json())
        elif preflight:
            console.print(
                "Judge preflight complete"
                if payload["ready"]
                else "Judge preflight needs inputs"
            )
            console.print(
                f"Cases: {payload['cases']}; independent units: {payload['independent_units']}; planned trials: {payload['planned_trials']}; maximum attempts: {payload['maximum_attempts']}"
            )
            judge = payload.get("judge")
            if isinstance(judge, dict):
                console.print(
                    f"Judge: {_terminal_text(judge['requested_model'])}", markup=False
                )
            if payload.get("budgets") is not None:
                console.print(
                    f"Collection budgets: {_terminal_text(str(payload['budgets']))}",
                    markup=False,
                )
            capacity = payload.get("budget_capacity")
            if isinstance(capacity, dict):
                console.print(
                    f"Maximum admitted calls: {capacity['maximum_admitted_calls']}; "
                    f"full plan reserved: {'yes' if capacity['full_plan_reserved'] else 'no'}"
                )
            _print_judge_precision(payload.get("precision"))
            for error in payload["errors"]:
                console.print(_terminal_text(error), markup=False)
            console.print("No model calls, signing, or publication were performed.")
            if payload.get("next_action"):
                console.print(
                    f"Next: {_terminal_text(payload['next_action'])}", markup=False
                )
        else:
            console.print("Bounded judge evidence created", style="bold")
            console.print(f"Recorded policy result: {payload['decision']}")
            console.print(f"Authentication: {payload['authentication']}")
            console.print("Independent verification: not performed")
            console.print(
                f"Evidence: {_terminal_text(payload['evidence'])}", markup=False
            )
            show_command(console, "report", Path(payload["evidence"]))
        if preflight and not payload["ready"]:
            raise typer.Exit(2)
        if fail_on_policy:
            _finish_policy_gate(evaluation_result.policy_verdict)
        return
    if request_mode == "captured":
        if json_out:
            _echo_json(evaluation_result.as_json())
        elif preflight:
            assert isinstance(evaluation_result, CapturedEvaluationPreflightResult)
            console.print("Preflight complete", style="bold")
            console.print(
                f"Mode: {evaluation_result.execution_mode}; paired records: "
                f"{evaluation_result.record_count}"
            )
            console.print(
                "Requested authentication: "
                f"{evaluation_result.requested_authentication}"
            )
            console.print(
                "No execution, signing, scoring, or publication was performed"
            )
            console.print("Next: run the same evaluate command without --preflight.")
        else:
            assert isinstance(evaluation_result, CapturedEvaluationTransactionResult)
            console.print("Captured evidence created", style="bold")
            console.print(f"Recorded policy result: {evaluation_result.policy_verdict}")
            console.print(
                "Signing: Signed evidence"
                if evaluation_result.authentication == "signed"
                else "Signing: Unsigned local evidence"
            )
            console.print("Independent verification: not performed")
            _print_captured_metrics(evaluation_result.metric_summaries)
            console.print(
                f"Evidence: {_terminal_text(evaluation_result.evidence_path)}"
            )
            show_command(console, "report", Path(evaluation_result.evidence_path))
        if fail_on_policy:
            assert isinstance(evaluation_result, CapturedEvaluationTransactionResult)
            _finish_policy_gate(evaluation_result.policy_verdict)
        return
    if json_out:
        _echo_json(evaluation_result.as_json())
    elif preflight:
        console.print("Preflight complete", style="bold")
        assert isinstance(evaluation_result, EvaluationPreflightResult)
        console.print(
            f"Mode: {evaluation_result.execution_mode}; paired records: {evaluation_result.record_count}"
        )
        console.print(
            f"Evidence destination: {_terminal_text(evaluation_result.output)}",
            soft_wrap=True,
        )
        console.print(f"Validated checks: {len(evaluation_result.checks)}")
        if evaluation_result.judge is not None:
            judge = evaluation_result.judge
            console.print(
                f"Judge: {_terminal_text(judge['judge']['requested_model'])}",
                markup=False,
            )
            console.print(
                f"Independent units: {judge['independent_units']}; planned judge trials: {judge['planned_trials']}"
            )
            console.print(
                f"Collection budgets: {_terminal_text(str(judge['budgets']))}",
                markup=False,
            )
            _print_judge_precision(judge.get("precision"))
        if outcome.profile_context is not None and outcome.launch is not None:
            if outcome.profile is not None:
                console.print(
                    f"Runtime profile: {_terminal_text(outcome.profile.digest)}"
                )
            else:
                console.print("Runtime configuration: resolved")
            console.print(f"Container engine: {_terminal_text(outcome.launch.engine)}")
            for side in ("baseline", "subject"):
                resolved_side = getattr(outcome.launch, side)
                console.print(
                    f"{side.capitalize()}: {_terminal_text(resolved_side.image_ref)}; "
                    f"device {_terminal_text(resolved_side.device)}; "
                    f"entrypoint {_terminal_text(resolved_side.entrypoint)}"
                )
            limits = outcome.launch.worker_limits
            console.print(
                f"Each worker: {limits.cpus} CPUs; {limits.memory_mib} MiB; "
                f"user {_terminal_text(limits.user)}"
            )
            for field, source in outcome.profile_context.sources.items():
                console.print(f"  {_terminal_text(field)}: {_terminal_text(source)}")
        console.print("No execution or publication was performed")
        console.print("Next: run the same evaluate command without --preflight.")
    else:
        assert isinstance(evaluation_result, EvaluationTransactionResult)
        console.print("Evidence created", style="bold")
        console.print(
            f"Recorded policy result: {evaluation_result.policy_verdict or 'unavailable'}"
        )
        console.print("Recipient verification: not performed")
        console.print(
            f"Evidence: {_terminal_text(evaluation_result.evidence_path)}",
            soft_wrap=True,
        )
        show_command(console, "report", Path(evaluation_result.evidence_path))
        console.print("Next: verify with independently approved trust inputs.")
    if fail_on_policy:
        assert isinstance(evaluation_result, EvaluationTransactionResult)
        _finish_policy_gate(evaluation_result.policy_verdict)


@app.command(
    cls=WorkflowCommand,
    name="verify",
    short_help="Check evidence against your own trusted inputs.",
    help="Verify signed evidence offline with your own --trust-profile or individual trust anchors. Inspect unsigned evidence with invarlock report. Verification makes no model calls.",
)
def verify(
    ctx: typer.Context,
    evidence: Path = typer.Argument(
        ...,
        metavar="EVIDENCE",
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        resolve_path=False,
        help="Canonical evidence-pack directory.",
    ),
    trust_profile: Path | None = typer.Option(
        None,
        "--trust-profile",
        help=(
            "Closed native, captured, or judge recipient trust profile. Explicit trust-anchor "
            "options cannot be mixed with this profile."
        ),
        rich_help_panel="Recipient verification",
    ),
    policy: Path | None = typer.Option(
        None,
        "--policy",
        envvar="INVARLOCK_POLICY",
        help="Independent policy input; never taken from the submitted pack.",
        rich_help_panel="Independent trust anchors",
    ),
    expected_baseline_artifact: str | None = typer.Option(
        None,
        "--expected-baseline-artifact",
        envvar="INVARLOCK_EXPECTED_BASELINE_ARTIFACT",
        help="Independent expected baseline artifact-identity digest.",
        rich_help_panel="Independent trust anchors",
    ),
    expected_subject_artifact: str | None = typer.Option(
        None,
        "--expected-subject-artifact",
        envvar="INVARLOCK_EXPECTED_SUBJECT_ARTIFACT",
        help="Independent expected subject artifact-identity digest.",
        rich_help_panel="Independent trust anchors",
    ),
    expected_schedule: str | None = typer.Option(
        None,
        "--expected-schedule",
        envvar="INVARLOCK_EXPECTED_SCHEDULE",
        help="Independent expected canonical schedule digest.",
        rich_help_panel="Independent trust anchors",
    ),
    expected_baseline_runtime: str | None = typer.Option(
        None,
        "--expected-baseline-runtime",
        envvar="INVARLOCK_EXPECTED_BASELINE_RUNTIME",
        help="Independent expected baseline runtime digest.",
        rich_help_panel="Independent trust anchors",
    ),
    expected_subject_runtime: str | None = typer.Option(
        None,
        "--expected-subject-runtime",
        envvar="INVARLOCK_EXPECTED_SUBJECT_RUNTIME",
        help="Independent expected subject runtime digest.",
        rich_help_panel="Independent trust anchors",
    ),
    expected_signer: str | None = typer.Option(
        None,
        "--expected-signer",
        envvar="INVARLOCK_EXPECTED_SIGNER",
        help="Independent expected evidence-signing fingerprint.",
        rich_help_panel="Independent trust anchors",
    ),
    expected_baseline_run: str | None = typer.Option(
        None,
        "--expected-baseline-run",
        envvar="INVARLOCK_EXPECTED_BASELINE_RUN",
        help="Independent expected complete captured baseline run digest.",
        rich_help_panel="Independent trust anchors",
    ),
    expected_subject_run: str | None = typer.Option(
        None,
        "--expected-subject-run",
        envvar="INVARLOCK_EXPECTED_SUBJECT_RUN",
        help="Independent expected complete captured subject run digest.",
        rich_help_panel="Independent trust anchors",
    ),
    max_bootstrap_draws: int | None = typer.Option(
        DEFAULT_MAX_BOOTSTRAP_DRAWS,
        "--max-bootstrap-draws",
        help="Recipient-owned captured replay work budget.",
        rich_help_panel="Signing and execution authorization",
    ),
    expected_request_digest: str | None = typer.Option(
        None,
        "--expected-request-digest",
        envvar="INVARLOCK_EXPECTED_REQUEST_DIGEST",
        help=(
            "Independent expected normalized request digest; required when either "
            "side uses llama_cpp."
        ),
        rich_help_panel="Independent trust anchors",
    ),
    receipt: Path | None = typer.Option(
        None,
        "--receipt",
        help="Write verification results outside evidence; receipt scope depends on the evidence format.",
        rich_help_panel="Recipient verification",
    ),
    verifier_signing_key: Path | None = typer.Option(
        None,
        "--verifier-signing-key",
        envvar="INVARLOCK_VERIFIER_SIGNING_KEY",
        help="Independent Ed25519 verifier key used only for the receipt.",
        rich_help_panel="Recipient verification",
    ),
    verifier_identity: str | None = typer.Option(
        None,
        "--verifier-identity",
        envvar="INVARLOCK_VERIFIER_IDENTITY",
        help="Stable identity asserted by the independent verifier.",
        rich_help_panel="Recipient verification",
    ),
    allow_installed_scorers: bool = typer.Option(
        False,
        "--allow-installed-scorers",
        envvar="INVARLOCK_ALLOW_INSTALLED_SCORERS",
        help=(
            "Authorize loading the exact installed scorer extension bound by the "
            "evidence, policy, and request. Installed scorer code executes in this "
            "process."
        ),
        rich_help_panel="Signing and execution authorization",
    ),
    json_out: bool = typer.Option(
        False,
        "--json",
        help="Emit one machine-readable verification result.",
        rich_help_panel="Output and workflow",
    ),
) -> None:
    """Verify EVIDENCE without trusting its own policy or runtime declarations."""

    from invarlock.captured_reporting import (
        CapturedReportError,
        declares_unsigned,
        is_captured_manifest,
    )
    from invarlock.cli.verification_summary import append_job_summary
    from invarlock.cli.verification_workflow import (
        VerificationOptions,
        execute_verification,
    )
    from invarlock.evidence_sets.contracts import is_evidence_set
    from invarlock.evidence_verification import EvidenceVerificationError
    from invarlock.judge_measurements.reporting import is_judge_evidence

    captured = False
    try:
        if not evidence.is_dir() or evidence.is_symlink():
            raise EvidenceVerificationError("evidence must be a real directory")
        try:
            captured = (
                False
                if is_evidence_set(evidence) or is_judge_evidence(evidence)
                else is_captured_manifest(evidence)
            )
        except CapturedReportError as exc:
            raise EvidenceVerificationError(str(exc), exit_code=4) from exc
        command_line = frozenset(
            name
            for name in ctx.params
            if getattr(ctx.get_parameter_source(name), "name", None) == "COMMANDLINE"
        )
        result = execute_verification(
            VerificationOptions(
                evidence=evidence,
                trust_profile=trust_profile,
                policy=policy,
                expected_baseline_artifact=expected_baseline_artifact,
                expected_subject_artifact=expected_subject_artifact,
                expected_schedule=expected_schedule,
                expected_baseline_runtime=expected_baseline_runtime,
                expected_subject_runtime=expected_subject_runtime,
                expected_signer=expected_signer,
                expected_baseline_run=expected_baseline_run,
                expected_subject_run=expected_subject_run,
                max_bootstrap_draws=max_bootstrap_draws,
                expected_request_digest=expected_request_digest,
                receipt=receipt,
                verifier_signing_key=verifier_signing_key,
                verifier_identity=verifier_identity,
                allow_installed_scorers=allow_installed_scorers,
            ),
            captured=captured,
            command_line=command_line,
        )
    except EvidenceVerificationError as exc:
        append_job_summary(evidence, exc.payload, captured=captured)
        if exc.payload.get("kind") in {"judge", "evidence_set"}:
            if json_out:
                _echo_json(exc.as_json())
            else:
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
                    console.print(_terminal_text(error), markup=False)
            raise typer.Exit(exc.exit_code) from exc
        if (
            captured
            and exc.payload.get("format_version")
            == "invarlock/evidence-verification-error-v1"
        ):
            exc = EvidenceVerificationError(
                str(exc), exit_code=exc.exit_code, captured=True
            )
        if json_out:
            _echo_json(exc.as_json())
        elif (
            captured
            and exc.exit_code == 2
            and policy is None
            and trust_profile is None
            and str(exc) == "independent captured policy path is required"
            and declares_unsigned(evidence)
        ):
            console.print(
                "FAIL Unsigned local evidence cannot be verified.", style="bold red"
            )
            console.print(
                "Evidence integrity: not verified. No acceptance established."
            )
            console.print("Inspect this copy locally or request new signed evidence.")
            show_command(console, "report", evidence)
        else:
            console.print(f"FAIL {_terminal_text(exc)}")
            if exc.payload.get("integrity_ok") is True:
                console.print("Evidence integrity: verified", style="bold")
                verdict = exc.payload.get("policy_verdict")
                if verdict in {"pass", "fail"}:
                    console.print(f"Policy result: {verdict}")
                if exc.payload.get("kind") == "captured":
                    console.print("Independent captured replay complete")
                    console.print(f"Recorded decision: {exc.payload['decision']}")
                    _print_captured_metrics(exc.payload["metric_summaries"])
            elif "integrity_ok" in exc.payload:
                console.print(
                    "Evidence integrity: not verified; no acceptance established",
                    style="bold red",
                )
            if "unsigned" in str(exc).lower():
                console.print(
                    "Inspect this copy locally with invarlock report. Ask for new signed evidence for verification."
                )
            elif exc.exit_code == 2 and policy is None and trust_profile is None:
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
                console.print(_terminal_text(detail))
            signed_receipt = exc.payload.get("signed_receipt")
            if isinstance(signed_receipt, str):
                console.print(
                    f"Receipt {_terminal_text(exc.receipt_path or signed_receipt)}",
                    soft_wrap=True,
                )
        raise typer.Exit(exc.exit_code) from exc
    append_job_summary(evidence, result.payload, captured=captured)
    if result.payload.get("kind") in {"judge", "evidence_set"}:
        if json_out:
            _echo_json(result.as_json())
        else:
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
    if json_out:
        _echo_json(result.as_json())
    else:
        console.print(
            "PASS Independent captured verification complete"
            if result.payload.get("kind") == "captured"
            else "PASS Independent verification complete"
        )
        console.print("Evidence integrity: verified", style="bold")
        if result.payload.get("policy_verdict") in {"pass", "fail"}:
            console.print(f"Policy result: {result.payload['policy_verdict']}")
        console.print(result.summary, soft_wrap=True)
        if result.payload.get("kind") == "captured":
            console.print(f"Recorded decision: {result.payload['decision']}")
            _print_captured_metrics(result.payload["metric_summaries"])


@app.command(
    cls=WorkflowCommand,
    name="report",
    short_help="Read the result or prepare a review package.",
    help="Read the recorded policy result and checks. Use --explain for full details or --html to share a report.",
)
def report(
    evidence: Path = typer.Argument(
        ...,
        metavar="EVIDENCE",
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        resolve_path=False,
        help="Canonical evidence-pack directory.",
    ),
    html: Path | None = typer.Option(
        None,
        "--html",
        help="Write a self-contained HTML report outside the evidence pack.",
        rich_help_panel="Output and workflow",
    ),
    markdown: Path | None = typer.Option(
        None,
        "--markdown",
        help="Write the report as Markdown outside evidence.",
        rich_help_panel="Output and workflow",
    ),
    insights: Path | None = typer.Option(
        None,
        "--insights",
        help="Save local findings, all retained case outcomes and retest IDs as JSON outside evidence.",
        rich_help_panel="Output and workflow",
    ),
    junit: Path | None = typer.Option(
        None,
        "--junit",
        help="Write recorded policy checks as JUnit XML outside evidence.",
        rich_help_panel="Output and workflow",
    ),
    explain: bool = typer.Option(
        False,
        "--explain",
        help="Show the full comparison, checks and evidence bindings.",
        rich_help_panel="Output and workflow",
    ),
    case_id: list[str] | None = typer.Option(
        None,
        "--case-id",
        help=(
            "Show a retained case from any evidence family. Select up to 50 unique IDs."
        ),
        rich_help_panel="Output and workflow",
    ),
    review_context: Path | None = typer.Option(
        None,
        "--review-context",
        help="Client-authored context JSON; use with --package.",
        rich_help_panel="Client handoff",
    ),
    package: Path | None = typer.Option(
        None,
        "--package",
        help="Create a fresh client handoff directory and ZIP.",
        rich_help_panel="Client handoff",
    ),
    receipt_expectations: Path | None = typer.Option(
        None,
        "--receipt-expectations",
        help="Independent receipt expectations JSON; authenticates a retained receipt in package mode.",
        rich_help_panel="Client handoff",
    ),
    include_scored_answers: bool = typer.Option(
        False,
        "--include-scored-answers",
        help="Include short expected and scored answers in the package's changed answers page. Only use for text cleared for sharing.",
        rich_help_panel="Client handoff",
    ),
    retained_receipt: Path | None = typer.Option(
        None,
        "--retained-receipt",
        help="Attach a historical receipt without authenticating it; package mode only.",
        rich_help_panel="Client handoff",
    ),
    json_out: bool = typer.Option(
        False,
        "--json",
        help="Emit one machine-readable rendering result object.",
        rich_help_panel="Output and workflow",
    ),
) -> None:
    """Render EVIDENCE without changing any evidence-pack byte."""

    if include_scored_answers or any(
        value is not None
        for value in (review_context, package, retained_receipt, receipt_expectations)
    ):
        from invarlock.client_review import (
            SHARING_NOTICE,
            ClientReviewError,
            build_client_review,
        )

        try:
            if review_context is None or package is None:
                raise ClientReviewError(
                    "--review-context and --package must be supplied together"
                )
            if (
                any(value is not None for value in (html, markdown, junit, insights))
                or explain
                or case_id
            ):
                raise ClientReviewError(
                    "--package cannot be combined with individual report outputs, --explain or --case-id"
                )
            handoff = build_client_review(
                evidence,
                context_path=review_context,
                output=package,
                retained_receipt=retained_receipt,
                receipt_expectations=receipt_expectations,
                include_scored_answers=include_scored_answers,
            )
        except ClientReviewError as exc:
            if json_out:
                _echo_json(
                    json.dumps(
                        {
                            "format_version": "invarlock/client-review-package-v1",
                            "ok": False,
                            "errors": [str(exc)],
                        }
                    )
                )
            else:
                console.print(f"FAIL {_terminal_text(exc)}")
                report_hint(console, str(exc))
            raise typer.Exit(2) from exc
        if json_out:
            _echo_json(json.dumps(handoff))
        else:
            console.print(
                f"Client handoff: {_terminal_text(handoff['output'])}", style="bold"
            )
            console.print(
                f"Recipient verification: {handoff['recipient_verification']}"
            )
            console.print(
                "Open brief.html for the decision and verification.html for verification status and next steps."
            )
            console.print(SHARING_NOTICE, style="bold")
        return

    from invarlock.evidence_reporting import (
        EvidenceReportError,
        render_evidence,
    )

    try:
        destinations = {
            name: value
            for name, value in (
                ("markdown_path", markdown),
                ("junit_path", junit),
                ("insights_path", insights),
            )
            if value is not None
        }
        result = render_evidence(
            evidence,
            html_path=html,
            explain=explain,
            case_ids=tuple(case_id or ()),
            **destinations,
        )
    except EvidenceReportError as exc:
        if json_out:
            _echo_json(
                json.dumps(
                    exc.payload
                    or {
                        "format_version": "invarlock/evidence-report-v2",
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
            )
        else:
            console.print(f"FAIL {_terminal_text(exc)}")
            report_hint(console, str(exc))
            for name, destination in exc.written_outputs.items():
                console.print(
                    f"Written {_terminal_text(name)}: {_terminal_text(destination)}",
                    soft_wrap=True,
                )
            if exc.failed_output is not None:
                console.print(f"Failed output: {_terminal_text(exc.failed_output)}")
        raise typer.Exit(exc.exit_code) from exc
    if json_out:
        _echo_json(result.as_json())
    else:
        if explain or case_id or result._terminal_view is None:
            console.print(Markdown(result.text))
        else:
            from invarlock.cli.report_summary import print_summary

            print_summary(console, result._terminal_view)
        for name, destination in result.written_outputs.items():
            console.print(
                f"{_terminal_text(name.upper())} {_terminal_text(destination)}",
                soft_wrap=True,
            )


def main() -> None:
    """Run the installed command-line entry point."""

    app()


if __name__ == "__main__":  # pragma: no cover
    main()


__all__ = ["app", "main"]
