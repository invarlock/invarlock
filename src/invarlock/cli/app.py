"""The InvarLock command line."""

from __future__ import annotations

import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer
from typer.core import TyperOption

from invarlock.cli.guidance import (
    LOCAL_EXAMPLE,
    CoreCommandGroup,
    WorkflowCommand,
    evaluation_hint,
    report_hint,
    terminal_value,
)
from invarlock.cli.schedule_qualification import VerifyCommand
from invarlock.evaluation_comparison.defaults import DEFAULT_MAX_BOOTSTRAP_DRAWS
from invarlock.security import enforce_default_security

if TYPE_CHECKING:
    from rich.console import Console

    from invarlock.cli.evaluation_workflow import EvaluationOptions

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


def _console() -> Console:
    """Load Rich only for commands that render to the terminal."""
    from rich.console import Console

    return Console(markup=False, highlight=False)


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


def _echo_setup_json(result: dict[str, Any]) -> None:
    from invarlock.evidence_pack_contract import canonical_json_bytes

    _echo_json(canonical_json_bytes(result).decode("utf-8"))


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


def _create_setup_directory(
    action: str, directory: Path, example: str | None
) -> dict[str, object]:
    if directory.exists():
        raise ValueError(f"{action} directory must not already exist")
    if action == "init":
        from invarlock.cli.evaluation_setup import starter_artifacts

        if example is None:
            example = "review"
        _publish_setup_directory(directory, starter_artifacts(example))
        return {
            "directory": str(directory),
            "request": str(directory / "request.yaml"),
            "example": example,
        }

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from invarlock.evidence_pack_integrity import public_key_fingerprint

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
    _publish_setup_directory(directory, {"private.pem": private, "public.pem": public})
    return {
        "private_key": str(directory / "private.pem"),
        "public_key": str(directory / "public.pem"),
        "public_key_fingerprint": public_key_fingerprint(key.public_key()),
    }


def _freeze_cases(case_file: Path, case_set_output: Path | None) -> dict[str, object]:
    from invarlock.captured_contracts import read_file
    from invarlock.evaluation_record_contracts.contracts import (
        MAX_INPUT_BYTES,
        EvaluationRecordsError,
    )
    from invarlock.evaluation_records.cases import _canonical_case_set_bytes
    from invarlock.evidence_pack_contract import sha256_digest
    from invarlock.evidence_pack_json import parse_json_bytes

    document = parse_json_bytes(read_file(case_file, MAX_INPUT_BYTES), label="case set")
    if not isinstance(document, dict):
        raise EvaluationRecordsError("planned case set must be an object")
    case_bytes = _canonical_case_set_bytes(document)
    output = None
    if case_set_output is not None:
        _write_setup_file(case_set_output, case_bytes)
        output = str(case_set_output)
    return {
        "case_count": len(document["cases"]),
        "case_set_digest": sha256_digest(case_bytes),
        "output": output,
    }


def _run_setup_action(
    action: str,
    *,
    directory: Path | None,
    example: str | None,
    case_file: Path | None,
    case_set_output: Path | None,
    json_out: bool,
) -> None:
    try:
        if action in {"init", "keygen"}:
            assert directory is not None
            details = _create_setup_directory(action, directory, example)
        else:
            assert case_file is not None
            details = _freeze_cases(case_file, case_set_output)
        setup_result = _setup_result(action, details=details)
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        setup_result = _setup_result(action, errors=[str(exc)])
    if json_out:
        _echo_setup_json(setup_result)
    else:
        from invarlock.cli.evaluation_output import print_setup_result

        print_setup_result(_console(), setup_result)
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
    _console().print(f"InvarLock {terminal_value(resolved)}")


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


def _command_line_options(ctx: typer.Context) -> frozenset[str]:
    """Distinguish explicit options from defaults and environment settings."""
    return frozenset(
        name
        for name in ctx.params
        if getattr(ctx.get_parameter_source(name), "name", None) == "COMMANDLINE"
    )


def _echo_json(value: str) -> None:
    """Escape terminal controls while preserving parsed JSON string values."""
    body = value.rstrip("\r\n")
    typer.echo(terminal_value(body) + value[len(body) :])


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
    if os.environ.get("INVARLOCK_NATIVE_CANONICAL", "0") != "0":
        # Check the requested encoder before opening any evidence or starting work.
        from invarlock._evidence_pack_values import _native_encoder

        _native_encoder()


class EvaluateCommand(WorkflowCommand):
    """Reject ambiguous service authorization before dispatch."""

    def parse_args(self, ctx: object, args: list[str]) -> list[str]:
        # Typer can supply its own Context instead of the installed Click type.
        if not isinstance(ctx, self.context_class):
            raise TypeError("Expected the command's parser context.")
        # Let Typer handle help and syntax first. Its parser consumes args,
        # collapses repeated scalars and can take a flag as a path value.
        raw = args[: args.index("--")] if "--" in args else args.copy()
        remaining = super().parse_args(ctx, args)
        if not ctx.params.get("workflow_service") and not any(
            arg.partition("=")[0] == "--workflow-service" for arg in raw
        ):
            return remaining

        options = {
            name: param
            for param in self.params
            if isinstance(param, TyperOption)
            for name in param.opts
        }
        seen: set[str] = set()
        for i, arg in enumerate(raw):
            name, attached, value = arg.partition("=")
            if name not in options:
                continue
            if not attached and i + 1 < len(raw):
                value = raw[i + 1]
            if name in seen:
                problem = f"Supply {name} only once with --workflow-service."
            elif not options[name].is_flag and (
                not value.strip() or (not attached and value.startswith("-"))
            ):
                problem = f"Supply a value for {name} with --workflow-service."
            else:
                seen.add(name)
                continue
            typer.echo(
                json.dumps({"verified": False, "error": problem})
                if ctx.params.get("json_out") or "--json" in raw
                else problem
            )
            raise typer.Exit(2)
        return remaining


@app.command(
    cls=EvaluateCommand,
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
def evaluate(
    ctx: typer.Context,
    request: Path | None = typer.Argument(
        None,
        metavar="REQUEST",
        exists=False,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=False,
        help="Evaluation request YAML or workflow plan JSON with --workflow-trust.",
    ),
    workflow_trust: Path | None = typer.Option(
        None,
        "--workflow-trust",
        help="Preapproved workflow plan, inventory and signer.",
        rich_help_panel="Output and workflow",
    ),
    parallel_preflight: bool = typer.Option(
        False,
        "--parallel-preflight",
        help="With workflow --preflight, check the two deployments concurrently on CPU.",
        rich_help_panel="Output and workflow",
    ),
    probe_tool_turn: bool = typer.Option(
        False,
        "--probe-tool-turn",
        help="With workflow --preflight, test whether each native tokenizer distinguishes sampled synthetic calls and observations.",
        rich_help_panel="Output and workflow",
    ),
    check_workers: int | None = typer.Option(
        None,
        "--check-workers",
        min=1,
        max=16,
        help="With --workflow-stage checks, bound concurrent isolated CPU checks per batch (default 1).",
        rich_help_panel="Output and workflow",
    ),
    workflow_stage: list[str] | None = typer.Option(
        None,
        "--workflow-stage",
        help="Estimate storage, collect baseline, subject, checks or judge, export frozen inputs with assess, mask reviewer tasks, or publish.",
        rich_help_panel="Output and workflow",
    ),
    workflow_service: list[Path] | None = typer.Option(
        None,
        "--workflow-service",
        metavar="FILE",
        help="Hosted call permit for one explicit --workflow-stage baseline or subject. Requires --workflow-trust and separate network authorization.",
        rich_help_panel="Signing and execution authorization",
    ),
    journal: Path | None = typer.Option(
        None,
        "--journal",
        help="Persistent workflow checkpoints.",
        rich_help_panel="Output and workflow",
    ),
    resources: Path | None = typer.Option(
        None,
        "--resources",
        help="Local workflow worker inputs.",
        rich_help_panel="Output and workflow",
    ),
    workflow_control: Path | None = typer.Option(
        None,
        "--workflow-control",
        help="Operator drain and cancellation file for a continuous workflow stage.",
        rich_help_panel="Output and workflow",
    ),
    max_batches: int | None = typer.Option(
        None,
        "--max-batches",
        min=1,
        help=(
            "Limit new batches in one workflow stage. Continuous stages count "
            "new session or trial slots."
        ),
        rich_help_panel="Output and workflow",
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
            "Validate the request and its inputs before publication. Workflow plans "
            "may start CPU workers to check local artifacts and tokenize inputs. "
            "Use --workflow-stage storage to estimate sizes without workers."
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
    example: str | None = typer.Option(
        None,
        "--example",
        help=(
            "Choose an --init starter. Defaults to review. "
            "Also accepts classification, extraction, judge "
            "(recorded ratings) and native-judge (model generation and judging)."
        ),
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

    if (
        parallel_preflight
        or probe_tool_turn
        or workflow_stage
        or workflow_service
        or any(
            v is not None
            for v in (
                workflow_trust,
                check_workers,
                journal,
                resources,
                max_batches,
                workflow_control,
            )
        )
    ):
        from invarlock.cli.session_review import execute

        execute(
            "evaluate",
            ctx,
            json_out=json_out,
            trust=workflow_trust,
            source=request,
            # Non-service commands retain the previous last-option behavior.
            phase=workflow_stage[-1] if workflow_stage else None,
            journal=journal,
            resources=resources,
            maximum=max_batches,
            control=workflow_control,
            parallel=parallel_preflight,
            probe_tool_turn=probe_tool_turn,
            check_workers=check_workers,
            key=signing_key,
            output=output,
            preflight=preflight,
            gate=fail_on_policy,
            **({"service": workflow_service[0]} if workflow_service else {}),
        )
        return

    from invarlock.cli.evaluation_workflow import (
        EvaluationOptions,
        select_setup_action,
    )

    command_line = _command_line_options(ctx)
    try:
        action = select_setup_action(
            request=request,
            init_directory=init_directory,
            keygen_directory=keygen_directory,
            freeze_cases=freeze_cases,
            case_set_output=case_set_output,
            command_line=command_line,
        )
    except ValueError as exc:
        if json_out:
            _echo_setup_json(_setup_result(None, errors=[str(exc)]))
        else:
            console = _console()
            console.print(f"FAIL {terminal_value(exc)}")
            console.print(
                "Supply a request file or start with invarlock evaluate --init demo."
            )
        raise typer.Exit(2) from exc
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

    assert request is not None
    _run_evaluation(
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
        json_out=json_out,
        fail_on_policy=fail_on_policy,
    )


def _run_evaluation(
    options: EvaluationOptions,
    *,
    command_line: frozenset[str],
    json_out: bool,
    fail_on_policy: bool,
) -> None:
    """Preserve the original request family for error messages and exit handling."""
    from invarlock.captured_evaluation import (
        CapturedEvaluationError,
        CapturedEvaluationTransactionResult,
    )
    from invarlock.cli.evaluation_workflow import execute_evaluation, probe_request_mode
    from invarlock.core.evaluation_request import EvaluationRequestError
    from invarlock.evaluation_oci import OciEvaluationError
    from invarlock.evaluation_transaction import (
        EvaluationPreflightError,
        EvaluationTransactionError,
        EvaluationTransactionResult,
    )
    from invarlock.evidence_pack_json import StrictJsonError
    from invarlock.judge_measurements.workflow import (
        JudgeWorkflowError,
        JudgeWorkflowResult,
    )

    initial_mode = None
    try:
        initial_mode = probe_request_mode(options.request)
        outcome = execute_evaluation(
            options, command_line=command_line, initial_mode=initial_mode
        )
    except (
        JudgeWorkflowError,
        EvaluationPreflightError,
        EvaluationRequestError,
        EvaluationTransactionError,
        CapturedEvaluationError,
        OciEvaluationError,
        StrictJsonError,
    ) as exc:
        failure: (
            JudgeWorkflowError | EvaluationPreflightError | EvaluationTransactionError
        )
        if isinstance(exc, JudgeWorkflowError):
            failure = exc
        else:
            error_type = (
                EvaluationPreflightError
                if options.preflight
                else EvaluationTransactionError
            )
            failure = exc if isinstance(exc, error_type) else error_type(str(exc))
            if initial_mode == "captured" or isinstance(exc, CapturedEvaluationError):
                failure.captured = True
                if isinstance(failure, EvaluationPreflightError):
                    failure.unsigned = options.unsigned
        if json_out:
            _echo_json(failure.as_json())
        else:
            console = _console()
            console.print(f"FAIL {terminal_value(failure)}", markup=False)
            evaluation_hint(console, str(failure), mode=initial_mode or "runtime")
        raise typer.Exit(failure.exit_code) from exc

    result = outcome.result
    if json_out:
        _echo_json(result.as_json())
    else:
        from invarlock.cli.evaluation_output import print_evaluation

        print_evaluation(_console(), outcome, preflight=options.preflight)
    if (
        options.preflight
        and isinstance(result, JudgeWorkflowResult)
        and not result.payload["ready"]
    ):
        raise typer.Exit(2)
    if fail_on_policy:
        assert isinstance(
            result,
            (
                JudgeWorkflowResult,
                CapturedEvaluationTransactionResult,
                EvaluationTransactionResult,
            ),
        )
        _finish_policy_gate(result.policy_verdict)


def _workflow_review(evidence: Path, trust: Path | None) -> bool:
    """Keep incomplete workflow reviews on their own verification error path."""
    try:
        (evidence / "workflow.json").lstat()
    except OSError:
        if trust is None:
            return False
    else:
        return True

    # This bounded hint only selects the handler. Verification rereads the
    # recipient's file and checks the complete plan, index and all shards.
    from invarlock.captured_contracts import json_object, read_file, require_outside

    try:
        require_outside(trust, evidence)
        raw = read_file(trust, 64 * 1024)
        profile = json_object(raw, "trust profile", canonical=False)
    except (OSError, ValueError, RuntimeError):
        return False
    return bool(profile.get("format") == "invarlock/workflow-trust-v1")


@app.command(
    cls=VerifyCommand,
    name="verify",
    short_help="Check evidence against your own trusted inputs.",
    help="Verify signed evidence offline with your own --trust-profile or individual trust anchors. To compare schedules, pass a requirements file and repeat --workflow-run. Inspect unsigned evidence with invarlock report. Verification makes no model calls.",
)
def verify(
    ctx: typer.Context,
    evidence: Path = typer.Argument(
        ...,
        metavar="EVIDENCE",
        exists=True,
        file_okay=True,
        dir_okay=True,
        readable=True,
        resolve_path=False,
        help="Evidence directory or a recipient requirements file for --workflow-run.",
    ),
    workflow_run: list[str] | None = typer.Option(
        None,
        "--workflow-run",
        metavar="NAME=EVIDENCE",
        help="Compare signed workflow runs against independent schedule requirements. Repeat for each named run.",
        rich_help_panel="Recipient verification",
    ),
    trust_profile: Path | None = typer.Option(
        None,
        "--trust-profile",
        help=(
            "Native, captured, judge or workflow recipient trust profile. Explicit "
            "trust-anchor options cannot be mixed with this profile. For workflow "
            "reviews, check policy_result even when verification exits zero."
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
            "Pin the normalized request digest when either side uses "
            "llama_cpp or vllm_offline."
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
    html: Path | None = typer.Option(
        None,
        "--html",
        help="For workflow evidence, render an offline report from this verification.",
        rich_help_panel="Recipient verification",
    ),
    insights: Path | None = typer.Option(
        None,
        "--insights",
        help="For workflow evidence, save the verified workflow profile as JSON.",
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

    if workflow_run or evidence.is_file():
        from invarlock.cli.schedule_qualification import qualify

        qualify(evidence, workflow_run or [], _command_line_options(ctx), json_out)
        return

    if (
        html is not None
        or insights is not None
        or _workflow_review(evidence, trust_profile)
    ):
        from invarlock.cli.session_review import execute

        execute(
            "verify",
            ctx,
            json_out=json_out,
            trust=trust_profile,
            source=evidence,
            receipt=receipt,
            verifier_signing_key=verifier_signing_key,
            verifier_identity=verifier_identity,
            html=html,
            insights=insights,
        )
        return

    from invarlock.captured_reporting import (
        CapturedReportError,
        is_captured_manifest,
    )
    from invarlock.cli.verification_summary import append_job_summary
    from invarlock.cli.verification_workflow import (
        VerificationOptions,
        execute_verification,
    )
    from invarlock.evidence_sets.contracts import is_evidence_set, is_judge_evidence
    from invarlock.evidence_verification import EvidenceVerificationError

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
        command_line = _command_line_options(ctx)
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
        if (
            captured
            and exc.payload.get("kind") not in {"judge", "evidence_set"}
            and exc.payload.get("format_version")
            == "invarlock/evidence-verification-error-v1"
        ):
            exc = EvidenceVerificationError(
                str(exc), exit_code=exc.exit_code, captured=True
            )
        if json_out:
            _echo_json(exc.as_json())
        else:
            from invarlock.cli.verification_output import print_verification_error

            print_verification_error(
                _console(),
                exc,
                evidence=evidence,
                captured=captured,
                missing_trust=policy is None and trust_profile is None,
            )
        raise typer.Exit(exc.exit_code) from exc
    append_job_summary(evidence, result.payload, captured=captured)
    if json_out:
        _echo_json(result.as_json())
    else:
        from invarlock.cli.verification_output import print_verification

        print_verification(_console(), result)


@app.command(
    cls=WorkflowCommand,
    name="report",
    short_help="Read the result or prepare a review package.",
    help="Read the recorded policy result and checks. Use --explain for full details or --html to share a report.",
)
def report(
    ctx: typer.Context,
    trust_profile: Path | None = typer.Option(
        None,
        "--trust-profile",
        help="Independent trust inputs for a workflow review.",
        rich_help_panel="Output and workflow",
    ),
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
        help="Show the comparison and evidence bindings. Workflow reviews add per-variant findings and paired usage.",
        rich_help_panel="Output and workflow",
    ),
    case_id: list[str] | None = typer.Option(
        None,
        "--case-id",
        help=(
            "Show a retained case from any evidence family. Select up to 50 unique IDs. "
            "For workflows use the exact workflow/scenario/variant ID."
        ),
        rich_help_panel="Output and workflow",
    ),
    compare_with: Path | None = typer.Option(
        None,
        "--compare-with",
        metavar="EARLIER_EVIDENCE",
        help="Check for repeated observations or follow exact matches across two signed evidence packs.",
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

    if trust_profile is not None or _workflow_review(evidence, None):
        from invarlock.cli.session_review import execute

        execute(
            "report",
            ctx,
            json_out=json_out,
            trust=trust_profile,
            source=evidence,
            html=html,
            insights=insights,
            explain=explain,
            case_ids=tuple(case_id or ()),
        )
        return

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
                or compare_with is not None
            ):
                raise ClientReviewError(
                    "--package cannot be combined with individual report outputs, --explain, --case-id or --compare-with"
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
                console = _console()
                console.print(f"FAIL {terminal_value(exc)}")
                report_hint(console, str(exc))
            raise typer.Exit(2) from exc
        if json_out:
            _echo_json(json.dumps(handoff))
        else:
            from invarlock.cli.report_output import print_handoff

            print_handoff(_console(), handoff, SHARING_NOTICE)
        return

    from invarlock.evidence_reporting import (
        EvidenceReportError,
        render_evidence,
    )

    try:
        result = render_evidence(
            evidence,
            html_path=html,
            explain=explain,
            case_ids=tuple(case_id or ()),
            compare_with=compare_with,
            markdown_path=markdown,
            junit_path=junit,
            insights_path=insights,
        )
    except EvidenceReportError as exc:
        if json_out:
            from invarlock.cli.report_output import report_error_json

            _echo_json(
                report_error_json(
                    exc, html=html, markdown=markdown, junit=junit, insights=insights
                )
            )
        else:
            from invarlock.cli.report_output import print_report_error

            print_report_error(_console(), exc)
        raise typer.Exit(exc.exit_code) from exc
    if json_out:
        _echo_json(result.as_json())
    else:
        from invarlock.cli.report_output import print_report

        print_report(_console(), result, detailed=explain or bool(case_id))


def main() -> None:
    """Run the installed command-line entry point."""

    app()


if __name__ == "__main__":  # pragma: no cover
    main()


__all__ = ["app", "main"]
