"""Mode selection and execution for the public ``evaluate`` command."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

if TYPE_CHECKING:  # pragma: no cover - imports exist only for static analysis
    from invarlock.captured_evaluation import (
        CapturedEvaluationPreflightResult,
        CapturedEvaluationTransactionResult,
    )
    from invarlock.cli.runtime_profile import RuntimeProfile
    from invarlock.evaluation_oci import OciEvaluationLaunch
    from invarlock.evaluation_runtime import (
        CallerRuntimeResources,
        ResolvedRuntimeConfig,
        RuntimeResourceRole,
    )
    from invarlock.evaluation_transaction import (
        EvaluationPreflightResult,
        EvaluationTransactionResult,
    )
    from invarlock.judge_measurements.workflow import JudgeWorkflowResult

type RequestMode = Literal[
    "captured", "runtime", "run", "import", "judge_import", "judge_collect"
]
type EvaluationResult = (
    JudgeWorkflowResult
    | CapturedEvaluationPreflightResult
    | CapturedEvaluationTransactionResult
    | EvaluationPreflightResult
    | EvaluationTransactionResult
)


RUNTIME_ONLY_OPTIONS = frozenset(
    {
        "allow_installed_scorers",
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
)
RUN_ONLY_OPTIONS = RUNTIME_ONLY_OPTIONS - {"allow_installed_scorers"}


@dataclass(frozen=True)
class EvaluationOptions:
    """Resolved command values needed after setup-action handling."""

    request: Path
    signing_key: Path | None
    allow_installed_scorers: bool
    preflight: bool
    unsigned: bool
    max_bootstrap_draws: int
    request_root: Path | None
    baseline_run: Path | None
    subject_run: Path | None
    output: Path | None
    runtime_profile: Path | None
    runtime_image: str | None
    runtime_image_digest: str | None
    baseline_runtime_image: str | None
    baseline_runtime_image_digest: str | None
    subject_runtime_image: str | None
    subject_runtime_image_digest: str | None
    container_engine: str | None
    runtime_device: str | None
    baseline_runtime_device: str | None
    subject_runtime_device: str | None
    runtime_entrypoint: str | None
    baseline_runtime_entrypoint: str | None
    subject_runtime_entrypoint: str | None
    runtime_cpus: str | None
    runtime_memory_mib: str | None
    runtime_user: str | None

    def runtime_strings(self) -> dict[str, str]:
        """Return explicit-string candidates using their CLI parameter names."""

        return {
            name: value
            for name in RUNTIME_ONLY_OPTIONS
            if isinstance(value := getattr(self, name), str)
        }


@dataclass(frozen=True)
class EvaluationOutcome:
    """Result plus the runtime context needed by the terminal renderer."""

    result: EvaluationResult
    request_mode: RequestMode
    profile: RuntimeProfile | None = None
    profile_context: ResolvedRuntimeConfig | None = None
    launch: OciEvaluationLaunch | None = None


def select_setup_action(
    *,
    request: Path | None,
    init_directory: Path | None,
    keygen_directory: Path | None,
    freeze_cases: Path | None,
    case_set_output: Path | None,
    command_line: frozenset[str],
) -> str | None:
    """Check the complete command before allowing any setup writes."""
    selected = [
        action
        for action, value in (
            ("init", init_directory),
            ("keygen", keygen_directory),
            ("freeze_cases", freeze_cases),
        )
        if value is not None
    ]
    if len(selected) > 1:
        raise ValueError("setup actions are mutually exclusive")
    if not selected:
        if request is None:
            raise ValueError("a request or exactly one setup action is required")
        if case_set_output is not None or "example" in command_line:
            raise ValueError("--example and --case-set-output require a setup action")
        return None
    if request is not None:
        raise ValueError("setup actions do not accept a positional request")

    # New execution flags must not silently reach a setup action. Defaults and
    # environment settings do not count as explicit command-line options.
    controls = command_line - {
        "init_directory",
        "keygen_directory",
        "freeze_cases",
        "example",
        "case_set_output",
        "json_out",
    }
    if controls:
        raise ValueError(
            "setup actions cannot be combined with evaluation options: "
            + ", ".join(sorted(controls))
        )
    action = selected[0]
    if action == "init" and case_set_output is not None:
        raise ValueError("--init cannot be combined with other setup actions")
    if action == "keygen" and (
        "example" in command_line or case_set_output is not None
    ):
        raise ValueError("--keygen accepts no setup options")
    if action == "freeze_cases" and "example" in command_line:
        raise ValueError("--freeze-cases cannot use --example")
    return action


def _direct_judge_runtime_resources(
    profile: ResolvedRuntimeConfig, environment: Mapping[str, str]
) -> tuple[CallerRuntimeResources, dict[str, str]]:
    """Bind one strict container for native baseline, subject, and local judge."""

    from invarlock import runtime_security_helpers
    from invarlock.cli.runtime_profile import RuntimeProfileError
    from invarlock.evaluation_runtime import (
        CallerRuntimeResources,
        caller_runtime_resources_from_environment,
    )

    enabled_runtime_opt_ins = sorted(
        name
        for name in (
            "INVARLOCK_ALLOW_NETWORK",
            "INVARLOCK_ALLOW_REMOTE_CODE",
            "INVARLOCK_ALLOW_THIRD_PARTY_PLUGINS",
        )
        if environment.get(name, "").strip().lower() in {"1", "true", "yes", "on"}
    )
    if (
        not runtime_security_helpers.strict_container_boundary_present()
        or enabled_runtime_opt_ins
    ):
        detail = (
            "; enabled runtime opt-ins: " + ", ".join(enabled_runtime_opt_ins)
            if enabled_runtime_opt_ins
            else ""
        )
        raise RuntimeProfileError(
            "direct local judge run requires the current strict offline container "
            "before model authentication" + detail
        )
    configured_oci_controls = sorted(
        key
        for key in (
            "runtime.engine",
            "runtime.cpus",
            "runtime.memory_mib",
            "runtime.user",
            "baseline.entrypoint",
            "subject.entrypoint",
        )
        if profile.sources.get(key) != "default"
    )
    if configured_oci_controls:
        raise RuntimeProfileError(
            "direct local judge run executes inside the current strict container; "
            "OCI-only controls are not valid: " + ", ".join(configured_oci_controls)
        )
    try:
        inherited = caller_runtime_resources_from_environment(environment)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeProfileError(
            f"direct local judge runtime resources are invalid: {exc}"
        ) from exc
    declared_digest = inherited.container_image_digest
    declared_image = environment.get("INVARLOCK_RUNTIME_IMAGE", "").strip()
    selected_images = {
        profile.baseline.image_ref,
        profile.subject.image_ref,
    }
    if selected_images - {declared_image, ""}:
        raise RuntimeProfileError(
            "direct local judge runtime image references must equal the current "
            "container's INVARLOCK_RUNTIME_IMAGE"
        )
    direct_devices: dict[RuntimeResourceRole, str] = {
        "baseline": profile.baseline.device,
        "subject": profile.subject.device,
        "judge": inherited.side_devices.get("judge", inherited.default_device),
    }
    invalid_devices = sorted(
        f"{role}={device}"
        for role, device in direct_devices.items()
        if device not in {"cpu", "cuda"}
    )
    if invalid_devices:
        raise RuntimeProfileError(
            "direct local judge devices must be cpu or cuda: "
            + ", ".join(invalid_devices)
        )
    runtime_digests = {
        "baseline": profile.baseline.image_digest,
        "subject": profile.subject.image_digest,
    }
    if set(runtime_digests.values()) != {declared_digest}:
        raise RuntimeProfileError(
            "direct local judge run requires baseline, subject, and judge to use "
            "the current container's INVARLOCK_RUNTIME_IMAGE_DIGEST"
        )
    try:
        resources = CallerRuntimeResources(
            container_image_digest=declared_digest,
            default_device=inherited.default_device,
            side_devices=direct_devices,
            provider_bindings=inherited.provider_bindings,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeProfileError(
            f"direct local judge runtime resources are invalid: {exc}"
        ) from exc
    return resources, runtime_digests


def execute_evaluation(
    options: EvaluationOptions,
    *,
    command_line: frozenset[str],
    initial_mode: RequestMode | None,
    environment: Mapping[str, str] | None = None,
) -> EvaluationOutcome:
    """Load the request, enforce mode-specific options, and execute or preflight."""

    from invarlock.captured_evaluation import CapturedEvaluationError
    from invarlock.cli.runtime_profile import (
        RuntimeProfileError,
        load_runtime_profile,
        resolve_runtime_profile,
    )
    from invarlock.core.evaluation_request import (
        CapturedEvaluationRequest,
        EvaluationRequest,
        EvaluationRequestError,
        load_evaluation_request,
    )
    from invarlock.core.registry import CoreRegistry
    from invarlock.core.scorer_extension import ScorerExtensionRegistry
    from invarlock.evaluation_oci import (
        OciRuntimeExecutor,
        launch_from_resolved_config,
        preflight_oci_launch,
    )
    from invarlock.evaluation_transaction import (
        evaluate_request_file,
        preflight_evaluation_request,
    )

    request_path = options.request
    if not request_path.is_file():
        raise EvaluationRequestError(
            f"evaluation request is unavailable: {request_path}"
        )
    overrides = {
        name: value
        for name in ("baseline_run", "subject_run", "output")
        if (value := getattr(options, name)) is not None
    }

    from invarlock.core.evaluation_request import evaluation_request_mode
    from invarlock.judge_measurements.workflow import (
        JudgeWorkflowError,
        evaluate_judge_request,
        load_judge_request,
        preflight_judge_request,
    )

    detected_mode = initial_mode
    if detected_mode is None:
        try:
            detected_mode = evaluation_request_mode(request_path)
        except EvaluationRequestError:
            pass
    if detected_mode in {"judge_import", "judge_collect"}:
        if (RUNTIME_ONLY_OPTIONS | {"max_bootstrap_draws"}) & command_line:
            raise JudgeWorkflowError(
                "runtime and bootstrap options do not apply to bounded judge requests"
            )
        judge_request = load_judge_request(
            request_path,
            request_root=options.request_root,
            provider_resolver=lambda name: CoreRegistry().get_runtime_provider(name),
            **overrides,
        )
        if judge_request.mode != detected_mode:
            raise JudgeWorkflowError(
                "judge request execution mode changed while loading"
            )
        effective_key = options.signing_key
        if options.unsigned and "signing_key" not in command_line:
            effective_key = None
        judge_result = (
            preflight_judge_request(judge_request)
            if options.preflight
            else evaluate_judge_request(
                judge_request, signing_key=effective_key, unsigned=options.unsigned
            )
        )
        return EvaluationOutcome(result=judge_result, request_mode=judge_request.mode)

    loaded_request: object | None = None
    if initial_mode is None:
        loaded_request = load_evaluation_request(
            request_path,
            request_root=options.request_root,
            provider_resolver=lambda name: CoreRegistry().get_runtime_provider(name),
            **overrides,
        )
        request_mode: RequestMode = (
            "captured"
            if isinstance(loaded_request, CapturedEvaluationRequest)
            else "runtime"
        )
    else:
        request_mode = initial_mode

    if request_mode == "captured":
        if loaded_request is None:
            loaded_request = load_evaluation_request(
                request_path,
                request_root=options.request_root,
                provider_resolver=lambda name: CoreRegistry().get_runtime_provider(
                    name
                ),
                **overrides,
            )
        if not isinstance(loaded_request, CapturedEvaluationRequest):
            raise CapturedEvaluationError(
                "captured evaluation request did not load as captured evidence"
            )
        if RUNTIME_ONLY_OPTIONS & command_line:
            raise CapturedEvaluationError(
                "runtime options are not valid for captured evaluation"
            )
        if loaded_request.metric == "judge" and "max_bootstrap_draws" in command_line:
            raise JudgeWorkflowError("bootstrap options do not apply to judge scoring")
        effective_signing_key = options.signing_key
        if options.unsigned and "signing_key" not in command_line:
            effective_signing_key = None
        captured_result: (
            CapturedEvaluationPreflightResult
            | CapturedEvaluationTransactionResult
            | JudgeWorkflowResult
        )
        if options.preflight:
            captured_result = preflight_evaluation_request(
                loaded_request,
                signing_key_path=effective_signing_key,
                unsigned=options.unsigned,
                max_bootstrap_draws=options.max_bootstrap_draws,
            )
        else:
            captured_result = evaluate_request_file(
                loaded_request,
                signing_key_path=effective_signing_key,
                unsigned=options.unsigned,
                max_bootstrap_draws=options.max_bootstrap_draws,
            )
        return EvaluationOutcome(result=captured_result, request_mode="captured")

    if "max_bootstrap_draws" in command_line:
        raise EvaluationRequestError(
            "--max-bootstrap-draws applies only to captured evaluation"
        )
    if options.unsigned:
        raise EvaluationRequestError("--unsigned applies only to captured evaluation")

    scorer_registry = ScorerExtensionRegistry(
        allow_installed=options.allow_installed_scorers
    )
    registry = CoreRegistry()
    if loaded_request is None:
        loaded_runtime_request = load_evaluation_request(
            request_path,
            provider_resolver=registry.get_runtime_provider,
            request_root=options.request_root,
            **overrides,
        )
    else:
        loaded_runtime_request = cast(EvaluationRequest, loaded_request)
    if isinstance(loaded_runtime_request, CapturedEvaluationRequest):
        raise EvaluationRequestError(
            "captured evaluation requests must use the captured evaluation path"
        )
    loaded_mode = loaded_runtime_request.execution.mode
    if initial_mode in {"run", "import"} and initial_mode != loaded_mode:
        raise EvaluationRequestError(
            "evaluation request execution mode changed while loading"
        )
    request_mode = loaded_mode
    invalid_run_options = RUN_ONLY_OPTIONS & command_line
    if loaded_mode != "run" and invalid_run_options:
        rendered = ", ".join(
            f"--{name.replace('_', '-')}" for name in sorted(invalid_run_options)
        )
        raise RuntimeProfileError(
            f"{rendered} applies only to run requests; import evidence already binds its runtime"
        )

    profile = None
    profile_context = None
    environment_snapshot = dict(os.environ if environment is None else environment)
    if options.runtime_profile is not None:
        profile = load_runtime_profile(options.runtime_profile)
    if loaded_mode == "run":
        explicit = {
            name: value
            for name, value in options.runtime_strings().items()
            if name in command_line
        }
        profile_context = resolve_runtime_profile(
            profile,
            explicit=explicit,
            environment=environment_snapshot,
        )

    launch = None
    runtime_executor = None
    resource_resolver = None
    runtime_digests = None
    if loaded_mode == "run":
        assert profile_context is not None
        judge = loaded_runtime_request.comparison.judge
        direct_runtime_judge = (
            loaded_runtime_request.comparison.metric == "judge"
            and judge is not None
            and judge.model is not None
        )
        if direct_runtime_judge:
            resource_resolver, runtime_digests = _direct_judge_runtime_resources(
                profile_context, environment_snapshot
            )
        else:
            launch = launch_from_resolved_config(profile_context)
            runtime_executor = OciRuntimeExecutor(
                launch, environment=environment_snapshot
            )
            runtime_digests = preflight_oci_launch(launch)
    runtime_result: (
        EvaluationPreflightResult | EvaluationTransactionResult | JudgeWorkflowResult
    )
    if options.preflight:
        runtime_result = preflight_evaluation_request(
            loaded_runtime_request,
            signing_key_path=options.signing_key,
            scorer_registry=scorer_registry,
            runtime_image_digests=runtime_digests,
            resource_resolver=resource_resolver or runtime_executor,
            registry=registry,
        )
    else:
        runtime_result = evaluate_request_file(
            loaded_runtime_request,
            signing_key_path=options.signing_key,
            runtime_executor=runtime_executor,
            resource_resolver=resource_resolver,
            runtime_image_digests=runtime_digests,
            scorer_registry=scorer_registry,
            registry=registry,
        )
    return EvaluationOutcome(
        result=runtime_result,
        request_mode=request_mode,
        profile=profile,
        profile_context=profile_context,
        launch=launch,
    )
