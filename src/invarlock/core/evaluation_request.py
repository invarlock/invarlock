"""Strict contract loader for one baseline-versus-subject evaluation."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, TypeAliasType, cast

import jsonschema

from invarlock.core.runtime_provider import (
    INVARLOCK_RUNTIME_PROVIDER_ABI,
    ModelRuntimeSpec,
    RuntimeProvider,
    RuntimeTask,
    require_runtime_task,
)
from invarlock.core.scorer_extension import (
    ScorerExtensionBinding,
    ScorerExtensionError,
    decode_scorer_binding,
)
from invarlock.evidence_pack_json import StrictJsonError, read_regular_file_bytes
from invarlock.public_contracts import (
    CAPTURED_EVALUATION_REQUEST_FORMAT_VERSION,
    load_evaluation_request_schema,
)
from invarlock.public_contracts import (
    EVALUATION_REQUEST_FORMAT_VERSION as EVALUATION_REQUEST_FORMAT,
)

from ._request_document import (
    MAX_EVALUATION_REQUEST_DEPTH,
    MAX_EVALUATION_REQUEST_NODES,
    EvaluationRequestError,
    _load_yaml,
    _reject_include_directives,
    _validate_schema,
)
from ._request_document import _StrictRequestYamlLoader as _StrictRequestYamlLoader
from ._request_paths import (
    _reference_parts,
    _resolve_existing_reference,
    _resolve_output_reference,
)
from .schedule_preparation import LocalDatasetRequest

MAX_EVALUATION_REQUEST_BYTES = 1024 * 1024

type JSONScalar = str | int | float | bool | None
ProviderResolver = TypeAliasType(  # noqa: UP040
    "ProviderResolver", Callable[[str], RuntimeProvider]
)


@dataclass(frozen=True)
class RuntimeRequest:
    provider: str
    settings: Mapping[str, JSONScalar]


@dataclass(frozen=True)
class ArtifactRequest:
    path: Path | None
    model_id: str
    locator: str | None


@dataclass(frozen=True)
class ComparisonSideRequest:
    artifact: ArtifactRequest
    runtime: RuntimeRequest


@dataclass(frozen=True)
class JudgeRequest:
    workspace: Path
    signer_identity: str
    model: ComparisonSideRequest | None = None


@dataclass(frozen=True)
class ComparisonRequest:
    baseline: ComparisonSideRequest
    subject: ComparisonSideRequest
    dataset: Path | LocalDatasetRequest
    policy: Path
    task: RuntimeTask
    metric: Literal["exact_match", "normalized_nll_per_utf8_byte", "judge"] | None
    scorer_extension: ScorerExtensionBinding | None = None
    judge: JudgeRequest | None = None

    @property
    def collection_metric(
        self,
    ) -> Literal["exact_match", "normalized_nll_per_utf8_byte"]:
        """Provider-owned facts to collect before verifier replay."""

        if self.scorer_extension is not None or self.metric == "judge":
            return "exact_match"
        if self.metric is None:  # pragma: no cover - loader enforces exclusivity
            raise EvaluationRequestError("comparison metric selection is invalid")
        return self.metric


@dataclass(frozen=True)
class ImportSideRequest:
    identity: Path
    receipt: Path
    observation: Path
    run_report: Path
    runtime_manifest: Path
    runtime_config: Path


@dataclass(frozen=True)
class ExecutionRequest:
    mode: Literal["run", "import"]
    records: Path | None
    schedule: Path | None
    baseline: ImportSideRequest | None
    subject: ImportSideRequest | None


@dataclass(frozen=True)
class OutputRequest:
    evidence: Path


@dataclass(frozen=True)
class ObservationRequest:
    """One root-confined observation payload attached by the host transaction."""

    observation_id: str
    kind: str
    scope: Literal["baseline", "subject", "comparison"]
    path: Path


@dataclass(frozen=True)
class EvaluationRequest:
    format_version: str
    root: Path
    comparison: ComparisonRequest
    execution: ExecutionRequest
    output: OutputRequest
    observations: tuple[ObservationRequest, ...] = ()


@dataclass(frozen=True)
class CapturedSourceRequest:
    path: Path
    adapter: str
    source: Mapping[str, str] | None = None
    run_id: str | None = None
    artifact_digest: str | None = None
    score_provenance: Mapping[str, Mapping[str, str | None]] | None = None
    expected_run_digest: str | None = None
    input_projection: Mapping[str, str] | None = None
    service_identity: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class CapturedJudgeRequest:
    workspace: Path
    signer_identity: str
    measurements: Path | None = None
    model: ComparisonSideRequest | None = None


@dataclass(frozen=True)
class CapturedEvaluationRequest:
    format_version: str
    root: Path
    baseline: CapturedSourceRequest
    subject: CapturedSourceRequest
    policy: Path
    evidence: Path
    execution_mode: Literal["captured"] = "captured"
    metric: Literal["exact_match", "normalized_nll_per_utf8_byte", "judge"] | None = (
        None
    )
    judge: CapturedJudgeRequest | None = None


def _default_provider_resolver(provider_name: str) -> RuntimeProvider:
    if provider_name != "hf_transformers":
        raise EvaluationRequestError(
            f"runtime provider {provider_name!r} is not installed or authorized"
        )
    from invarlock.runtime_providers.hf_transformers import HFTransformersProvider

    return HFTransformersProvider()


def _build_judge_request(
    value: dict[str, Any],
    *,
    root: Path,
    evidence_reference: str,
    model: ComparisonSideRequest | None = None,
) -> JudgeRequest:
    label = "comparison.judge.workspace"
    reference = cast(str, value["workspace"])
    parts = _reference_parts(reference, label=label)
    workspace = root.joinpath(*parts)
    if os.path.lexists(workspace):
        workspace = _resolve_existing_reference(
            root, reference, label=label, expected="artifact"
        )
        if not workspace.is_dir():
            raise EvaluationRequestError(f"{label} must reference a directory")
    else:
        workspace = _resolve_output_reference(root, reference, label=label)
    evidence = root.joinpath(
        *_reference_parts(evidence_reference, label="output.evidence")
    )
    if workspace.is_relative_to(evidence) or evidence.is_relative_to(workspace):
        raise EvaluationRequestError(
            "judge workspace and output.evidence must not overlap"
        )
    return JudgeRequest(
        workspace=workspace, signer_identity=value["signer_identity"], model=model
    )


def _resolve_provider(
    provider_name: str,
    *,
    resolver: ProviderResolver,
) -> RuntimeProvider:
    try:
        provider = resolver(provider_name)
    except EvaluationRequestError:
        raise
    except (KeyError, LookupError, ModuleNotFoundError) as exc:
        raise EvaluationRequestError(
            f"runtime provider {provider_name!r} is not installed or authorized"
        ) from exc
    except Exception as exc:
        raise EvaluationRequestError(
            f"runtime provider {provider_name!r} could not be resolved: {exc}"
        ) from exc
    if provider.name != provider_name:
        raise EvaluationRequestError(
            f"runtime provider identity mismatch: requested {provider_name!r}, "
            f"resolved {provider.name!r}"
        )
    if provider.abi_version != INVARLOCK_RUNTIME_PROVIDER_ABI:
        raise EvaluationRequestError(
            f"runtime provider {provider_name!r} uses unsupported ABI "
            f"{provider.abi_version!r}"
        )
    return provider


def _build_runtime(
    runtime: dict[str, Any],
    artifact: dict[str, Any],
    *,
    side_name: str,
    provider_cache: dict[str, RuntimeProvider],
    provider_resolver: ProviderResolver,
) -> RuntimeRequest:
    provider_name = cast(str, runtime["provider"])
    settings = MappingProxyType(
        cast(dict[str, JSONScalar], dict(cast(dict[str, Any], runtime["settings"])))
    )
    provider = provider_cache.get(provider_name)
    if provider is None:
        provider = _resolve_provider(provider_name, resolver=provider_resolver)
        provider_cache[provider_name] = provider
    try:
        spec = ModelRuntimeSpec(
            provider_name=provider_name,
            model_id=cast(str, artifact["model_id"]),
            settings=settings,
        )
        provider.validate_config(spec)
    except (TypeError, ValueError) as exc:
        raise EvaluationRequestError(
            f"comparison.{side_name}.runtime is invalid: {exc}"
        ) from exc
    return RuntimeRequest(provider=provider_name, settings=spec.settings)


def _build_side(
    value: dict[str, Any],
    *,
    side_name: str,
    execution_mode: Literal["run", "import"],
    root: Path,
    provider_cache: dict[str, RuntimeProvider],
    provider_resolver: ProviderResolver,
) -> ComparisonSideRequest:
    artifact = cast(dict[str, Any], value["artifact"])
    runtime = cast(dict[str, Any], value["runtime"])
    artifact_path = cast(str | None, artifact.get("path"))
    locator = cast(str | None, artifact.get("locator"))
    if execution_mode == "run":
        if artifact_path is None:
            raise EvaluationRequestError(
                f"comparison.{side_name}.artifact.path is required in run mode"
            )
        resolved_artifact_path = _resolve_existing_reference(
            root,
            artifact_path,
            label=f"comparison.{side_name}.artifact.path",
            expected="artifact",
        )
    else:
        if locator is None:
            raise EvaluationRequestError(
                f"comparison.{side_name}.artifact.locator is required in import mode"
            )
        resolved_artifact_path = None
    return ComparisonSideRequest(
        artifact=ArtifactRequest(
            path=resolved_artifact_path,
            model_id=cast(str, artifact["model_id"]),
            locator=locator,
        ),
        runtime=_build_runtime(
            runtime,
            artifact,
            side_name=side_name,
            provider_cache=provider_cache,
            provider_resolver=provider_resolver,
        ),
    )


def _judge_model_payload(model: ComparisonSideRequest, *, root: Path) -> dict[str, Any]:
    """Validate a programmatic local model binding through the authored schema."""
    if (
        not isinstance(model, ComparisonSideRequest)
        or not isinstance(model.artifact, ArtifactRequest)
        or not isinstance(model.runtime, RuntimeRequest)
    ):
        raise EvaluationRequestError("judge model must be a typed local model binding")
    if not isinstance(model.artifact.path, Path):
        raise EvaluationRequestError("judge model requires a local artifact path")
    try:
        reference = model.artifact.path.relative_to(root).as_posix()
    except ValueError as exc:
        raise EvaluationRequestError(
            "judge model must remain inside request root"
        ) from exc
    try:
        spec = ModelRuntimeSpec(
            provider_name=model.runtime.provider,
            model_id=model.artifact.model_id,
            settings=model.runtime.settings,
        )
    except (ValueError, TypeError) as exc:
        raise EvaluationRequestError(f"judge model runtime is invalid: {exc}") from exc
    value = {
        "artifact": {
            "path": reference,
            "model_id": model.artifact.model_id,
            "locator": model.artifact.locator,
        },
        "runtime": {
            "provider": model.runtime.provider,
            "settings": dict(spec.settings),
        },
    }
    definition = load_evaluation_request_schema()
    validator = jsonschema.Draft202012Validator(
        {"$ref": "#/$defs/comparisonSide", "$defs": definition["$defs"]}
    )
    if not validator.is_valid(value):
        raise EvaluationRequestError(
            "judge model binding does not match the closed schema"
        )
    _resolve_existing_reference(
        root, reference, label="judge model artifact", expected="artifact"
    )
    return value


def _validate_judge_model_binding(
    model: ComparisonSideRequest, *, root: Path, workspace: Path, evidence: Path
) -> None:
    _judge_model_payload(model, root=root)
    artifact = model.artifact.path
    assert artifact is not None
    if any(
        destination.is_relative_to(artifact) or artifact.is_relative_to(destination)
        for destination in (workspace, evidence)
    ):
        raise EvaluationRequestError(
            "judge model must not overlap workspace or evidence destination"
        )


def _build_import_side(
    value: dict[str, Any], *, side_name: str, root: Path
) -> ImportSideRequest:
    prefix = f"execution.{side_name}"
    return ImportSideRequest(
        identity=_resolve_existing_reference(
            root,
            cast(str, value["identity"]),
            label=f"{prefix}.identity",
            expected="file",
        ),
        receipt=_resolve_existing_reference(
            root,
            cast(str, value["receipt"]),
            label=f"{prefix}.receipt",
            expected="file",
        ),
        observation=_resolve_existing_reference(
            root,
            cast(str, value["observation"]),
            label=f"{prefix}.observation",
            expected="file",
        ),
        run_report=_resolve_existing_reference(
            root,
            cast(str, value["run_report"]),
            label=f"{prefix}.run_report",
            expected="file",
        ),
        runtime_manifest=_resolve_existing_reference(
            root,
            cast(str, value["runtime_manifest"]),
            label=f"{prefix}.runtime_manifest",
            expected="file",
        ),
        runtime_config=_resolve_existing_reference(
            root,
            cast(str, value["runtime_config"]),
            label=f"{prefix}.runtime_config",
            expected="file",
        ),
    )


def _build_dataset(
    value: object,
    *,
    execution_mode: Literal["run", "import"],
    root: Path,
) -> Path | LocalDatasetRequest:
    if execution_mode == "import":
        if not isinstance(value, str):
            raise EvaluationRequestError(
                "comparison.dataset must reference the canonical schedule in import mode"
            )
        return _resolve_existing_reference(
            root,
            value,
            label="comparison.dataset",
            expected="file",
        )
    if not isinstance(value, dict):
        raise EvaluationRequestError(
            "comparison.dataset must be a pinned local dataset object in run mode"
        )
    try:
        return LocalDatasetRequest(
            path=_resolve_existing_reference(
                root,
                cast(str, value["path"]),
                label="comparison.dataset.path",
                expected="file",
            ),
            sha256=cast(str, value["sha256"]),
            format=cast(str, value["format"]),
            name=cast(str, value["name"]),
            split=cast(str, value["split"]),
            input_field=cast(str, value["input_field"]),
            expected_output_field=cast(str, value["expected_output_field"]),
            id_field=cast(str | None, value.get("id_field")),
            content_role=cast(str | None, value.get("content_role")),
            content_id_field=cast(str | None, value.get("content_id_field")),
            content_sha256_field=cast(str | None, value.get("content_sha256_field")),
            content_byte_length_field=cast(
                str | None, value.get("content_byte_length_field")
            ),
            content_media_type_field=cast(
                str | None, value.get("content_media_type_field")
            ),
            limit=cast(int | None, value.get("limit")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise EvaluationRequestError(f"comparison.dataset is invalid: {exc}") from exc


def _build_request(
    value: dict[str, Any],
    *,
    root: Path,
    provider_resolver: ProviderResolver,
) -> EvaluationRequest:
    comparison = cast(dict[str, Any], value["comparison"])
    execution = cast(dict[str, Any], value["execution"])
    output = cast(dict[str, Any], value["output"])
    execution_mode = cast(Literal["run", "import"], execution["mode"])

    observation_requests: list[ObservationRequest] = []
    observation_ids: set[str] = set()
    for index, item in enumerate(value.get("observations", [])):
        if not isinstance(item, dict) or "path" not in item:
            raise EvaluationRequestError(
                f"observations[{index}] must be an authored observation with path"
            )
        observation_id = cast(str, item["id"])
        if observation_id in observation_ids:
            raise EvaluationRequestError(
                f"duplicate observation id: {observation_id!r}"
            )
        observation_ids.add(observation_id)
        observation_requests.append(
            ObservationRequest(
                observation_id=observation_id,
                kind=cast(str, item["kind"]),
                scope=cast(Literal["baseline", "subject", "comparison"], item["scope"]),
                path=_resolve_existing_reference(
                    root,
                    cast(str, item["path"]),
                    label=f"observations[{index}].path",
                    expected="file",
                ),
            )
        )
    provider_cache: dict[str, RuntimeProvider] = {}
    baseline = _build_side(
        cast(dict[str, Any], comparison["baseline"]),
        side_name="baseline",
        execution_mode=execution_mode,
        root=root,
        provider_cache=provider_cache,
        provider_resolver=provider_resolver,
    )
    subject = _build_side(
        cast(dict[str, Any], comparison["subject"]),
        side_name="subject",
        execution_mode=execution_mode,
        root=root,
        provider_cache=provider_cache,
        provider_resolver=provider_resolver,
    )
    metric = cast(
        Literal["exact_match", "normalized_nll_per_utf8_byte", "judge"] | None,
        comparison.get("metric"),
    )
    try:
        scorer_extension = (
            decode_scorer_binding(comparison["scorer_extension"])
            if "scorer_extension" in comparison
            else None
        )
    except ScorerExtensionError as exc:
        raise EvaluationRequestError(str(exc)) from exc
    if (metric is None) == (scorer_extension is None):
        raise EvaluationRequestError(
            "comparison must select exactly one built-in metric or scorer_extension"
        )
    collection_metric = (
        "exact_match" if scorer_extension is not None or metric == "judge" else metric
    )
    assert collection_metric is not None
    try:
        task = require_runtime_task(comparison["task"], field_name="comparison.task")
    except ValueError as exc:
        raise EvaluationRequestError(str(exc)) from exc
    for side_name, side in (("baseline", baseline), ("subject", subject)):
        provider = provider_cache[side.runtime.provider]
        if task not in provider.capabilities().tasks:
            raise EvaluationRequestError(
                f"comparison.{side_name}.runtime provider {provider.name!r} "
                f"does not support task {task!r}"
            )
        if collection_metric not in provider.capabilities().metrics:
            raise EvaluationRequestError(
                f"comparison.{side_name}.runtime provider {provider.name!r} "
                f"does not support metric {collection_metric!r}"
            )

    if execution_mode == "import":
        execution_request = ExecutionRequest(
            mode="import",
            records=_resolve_existing_reference(
                root,
                cast(str, execution["records"]),
                label="execution.records",
                expected="file",
            ),
            schedule=_resolve_existing_reference(
                root,
                cast(str, execution["schedule"]),
                label="execution.schedule",
                expected="file",
            ),
            baseline=_build_import_side(
                cast(dict[str, Any], execution["baseline"]),
                side_name="baseline",
                root=root,
            ),
            subject=_build_import_side(
                cast(dict[str, Any], execution["subject"]),
                side_name="subject",
                root=root,
            ),
        )
    else:
        execution_request = ExecutionRequest(
            mode="run",
            records=None,
            schedule=None,
            baseline=None,
            subject=None,
        )
    return EvaluationRequest(
        format_version=cast(str, value["format_version"]),
        root=root,
        comparison=ComparisonRequest(
            baseline=baseline,
            subject=subject,
            dataset=_build_dataset(
                comparison["dataset"],
                execution_mode=execution_mode,
                root=root,
            ),
            policy=_resolve_existing_reference(
                root,
                cast(str, comparison["policy"]),
                label="comparison.policy",
                expected="file",
            ),
            task=task,
            metric=metric,
            scorer_extension=scorer_extension,
            judge=(
                _build_judge_request(
                    comparison["judge"],
                    root=root,
                    evidence_reference=output["evidence"],
                    model=(
                        _build_side(
                            comparison["judge"]["model"],
                            side_name="judge.model",
                            execution_mode="run",
                            root=root,
                            provider_cache=provider_cache,
                            provider_resolver=provider_resolver,
                        )
                        if "model" in comparison["judge"]
                        else None
                    ),
                )
                if metric == "judge"
                else None
            ),
        ),
        execution=execution_request,
        observations=tuple(observation_requests),
        output=OutputRequest(
            evidence=_resolve_output_reference(
                root,
                cast(str, output["evidence"]),
                label="output.evidence",
            )
        ),
    )


def _validate_judge_workspace_inputs(
    request: EvaluationRequest, request_path: Path | None = None
) -> None:
    judge = request.comparison.judge
    if (request.comparison.metric == "judge") != (judge is not None):
        raise EvaluationRequestError("judge configuration must accompany metric: judge")
    if judge is None:
        return
    workspace = judge.workspace
    try:
        reference = workspace.relative_to(request.root).as_posix()
        evidence_reference = request.output.evidence.relative_to(
            request.root
        ).as_posix()
    except ValueError as exc:
        raise EvaluationRequestError(
            "judge workspace and output must remain inside the request root"
        ) from exc
    definition = load_evaluation_request_schema()
    judge_value = {"workspace": reference, "signer_identity": judge.signer_identity}
    validator = jsonschema.Draft202012Validator(
        {"$ref": "#/$defs/judgeCollection", "$defs": definition["$defs"]}
    )
    if not validator.is_valid(judge_value):
        raise EvaluationRequestError("native judge configuration is invalid")
    _build_judge_request(
        judge_value, root=request.root, evidence_reference=evidence_reference
    )
    if judge.model is not None:
        _validate_judge_model_binding(
            judge.model,
            root=request.root,
            workspace=workspace,
            evidence=request.output.evidence,
        )
    for side in (
        request.comparison.baseline,
        request.comparison.subject,
        *((judge.model,) if judge.model is not None else ()),
    ):
        artifact = side.artifact.path
        if artifact is not None and (
            workspace.is_relative_to(artifact) or artifact.is_relative_to(workspace)
        ):
            raise EvaluationRequestError(
                "judge workspace must not overlap a model artifact directory"
            )
    dataset = request.comparison.dataset
    inputs = [
        *([request_path.absolute()] if request_path is not None else []),
        request.comparison.policy,
        dataset if isinstance(dataset, Path) else dataset.path,
        *[item.path for item in request.observations],
    ]
    inputs.extend(
        path
        for path in (request.execution.records, request.execution.schedule)
        if path is not None
    )
    for imported in (request.execution.baseline, request.execution.subject):
        if imported is not None:
            inputs.extend(vars(imported).values())
    if any(path.is_relative_to(workspace) for path in inputs):
        raise EvaluationRequestError("judge workspace must not contain request inputs")


def _build_captured_request(
    value: dict[str, Any], *, root: Path, provider_resolver: ProviderResolver
) -> CapturedEvaluationRequest:
    comparison = cast(dict[str, Any], value["comparison"])
    output = cast(dict[str, Any], value["output"])

    def source_request(name: Literal["baseline", "subject"]) -> CapturedSourceRequest:
        source = cast(dict[str, Any], comparison[name])
        provenance = source.get("score_provenance")
        return CapturedSourceRequest(
            path=_resolve_existing_reference(
                root,
                cast(str, source["path"]),
                label=f"comparison.{name}.path",
                expected="file",
            ),
            adapter=cast(str, source["adapter"]),
            source=cast(Mapping[str, str] | None, source.get("source")),
            run_id=cast(str | None, source.get("run_id")),
            artifact_digest=cast(str | None, source.get("artifact_digest")),
            service_identity=cast(
                Mapping[str, Any] | None, source.get("service_identity")
            ),
            score_provenance=cast(
                Mapping[str, Mapping[str, str | None]] | None, provenance
            ),
            expected_run_digest=cast(str | None, source.get("expected_run_digest")),
            input_projection=cast(
                Mapping[str, str] | None, source.get("input_projection")
            ),
        )

    judge = comparison.get("judge")
    return CapturedEvaluationRequest(
        format_version=cast(str, value["format_version"]),
        root=root,
        baseline=source_request("baseline"),
        subject=source_request("subject"),
        policy=_resolve_existing_reference(
            root,
            cast(str, comparison["policy"]),
            label="comparison.policy",
            expected="file",
        ),
        evidence=_resolve_output_reference(
            root,
            cast(str, output["evidence"]),
            label="output.evidence",
        ),
        metric=comparison.get("metric"),
        judge=(
            CapturedJudgeRequest(
                workspace=root.joinpath(
                    *_reference_parts(
                        judge["workspace"], label="comparison.judge.workspace"
                    )
                ),
                signer_identity=judge["signer_identity"],
                model=(
                    _build_side(
                        judge["model"],
                        side_name="judge.model",
                        execution_mode="run",
                        root=root,
                        provider_cache={},
                        provider_resolver=provider_resolver,
                    )
                    if "model" in judge
                    else None
                ),
                measurements=(
                    _resolve_existing_reference(
                        root,
                        judge["measurements"],
                        label="comparison.judge.measurements",
                        expected="file",
                    )
                    if "measurements" in judge
                    else None
                ),
            )
            if judge is not None
            else None
        ),
    )


def load_evaluation_request(
    path: str | Path,
    *,
    provider_resolver: ProviderResolver | None = None,
    request_root: Path | None = None,
    baseline_run: str | Path | None = None,
    subject_run: str | Path | None = None,
    output: str | Path | None = None,
) -> EvaluationRequest | CapturedEvaluationRequest:
    """Load one strict request anchored to its file's real parent directory.

    The built-in resolver intentionally exposes only the canonical Hugging Face
    provider. Optional providers must supply an explicit, authorized
    resolver. Callers must repeat no-follow resolution when opening returned
    paths so a later filesystem mutation cannot cross the request root.
    """

    request_path = Path(path)
    try:
        payload = read_regular_file_bytes(
            request_path,
            label="evaluation request",
            max_bytes=MAX_EVALUATION_REQUEST_BYTES,
        )
        root = (request_root or request_path.parent).resolve(strict=True)
    except (OSError, StrictJsonError) as exc:
        raise EvaluationRequestError(str(exc)) from exc
    value = _load_yaml(payload)
    _reject_include_directives(value)
    if not isinstance(value, dict):
        raise EvaluationRequestError("request must be a YAML object")
    format_version = value.get("format_version")
    is_captured = format_version == CAPTURED_EVALUATION_REQUEST_FORMAT_VERSION
    if not is_captured and format_version != EVALUATION_REQUEST_FORMAT:
        raise EvaluationRequestError(
            f"unsupported evaluation request format {format_version!r}"
        )
    validated = _validate_schema(value, captured=is_captured)
    if not is_captured and (baseline_run is not None or subject_run is not None):
        raise EvaluationRequestError("run overrides require a captured request")
    # Shape and authored path syntax are checked before superseded references are
    # replaced. Overrides are caller-relative, never request-relative.
    _reference_parts(validated["output"]["evidence"], label="output.evidence")
    if is_captured:
        for side in ("baseline", "subject"):
            _reference_parts(
                validated["comparison"][side]["path"], label=f"comparison.{side}.path"
            )
        _reference_parts(validated["comparison"]["policy"], label="comparison.policy")
    overridden = False
    for override, target, key in (
        (baseline_run, validated["comparison"].get("baseline"), "path"),
        (subject_run, validated["comparison"].get("subject"), "path"),
        (output, validated["output"], "evidence"),
    ):
        if override is None:
            continue
        candidate = Path(override).absolute()
        try:
            reference = candidate.relative_to(root).as_posix()
        except ValueError as exc:
            raise EvaluationRequestError(
                "override must remain within request root"
            ) from exc
        _reference_parts(reference, label="override")
        target[key] = reference
        overridden = True
    if overridden:
        _validate_schema(validated, captured=is_captured)
    if is_captured:
        captured = _build_captured_request(
            validated,
            root=root,
            provider_resolver=provider_resolver or _default_provider_resolver,
        )
        if captured.judge is not None and request_path.absolute().is_relative_to(
            captured.judge.workspace
        ):
            raise EvaluationRequestError(
                "Judge workspace must remain separate from request file"
            )
        if captured.judge is not None and captured.judge.model is not None:
            _validate_judge_model_binding(
                captured.judge.model,
                root=root,
                workspace=captured.judge.workspace,
                evidence=captured.evidence,
            )
        return captured
    request = _build_request(
        validated,
        root=root,
        provider_resolver=provider_resolver or _default_provider_resolver,
    )
    _validate_judge_workspace_inputs(request, request_path)
    return request


def evaluation_request_mode(
    path: str | Path,
) -> Literal["captured", "run", "import", "judge_import", "judge_collect"]:
    """Read only the closed request discriminator before provider discovery."""
    try:
        payload = read_regular_file_bytes(
            Path(path),
            label="evaluation request",
            max_bytes=MAX_EVALUATION_REQUEST_BYTES,
        )
    except (OSError, StrictJsonError) as exc:
        raise EvaluationRequestError(
            f"evaluation request is unavailable: {exc}"
        ) from exc
    value = _load_yaml(payload)
    if not isinstance(value, dict):
        raise EvaluationRequestError("request must be a YAML object")
    format_version = value.get("format_version")
    if format_version == "invarlock/evaluation-request-v3":
        execution = value.get("execution")
        if not isinstance(execution, dict) or execution.get("mode") not in {
            "judge_import",
            "judge_collect",
        }:
            raise EvaluationRequestError("judge request execution mode is invalid")
        return cast(Literal["judge_import", "judge_collect"], execution["mode"])
    if format_version == CAPTURED_EVALUATION_REQUEST_FORMAT_VERSION:
        execution = value.get("execution")
        if not isinstance(execution, dict) or execution.get("mode") != "captured":
            raise EvaluationRequestError("captured request execution mode is invalid")
        return "captured"
    if format_version != EVALUATION_REQUEST_FORMAT:
        raise EvaluationRequestError(
            f"unsupported evaluation request format {format_version!r}"
        )
    execution = value.get("execution")
    if not isinstance(execution, dict) or execution.get("mode") not in {
        "run",
        "import",
    }:
        raise EvaluationRequestError("runtime request execution mode is invalid")
    return cast(Literal["run", "import"], execution["mode"])


__all__ = [
    "EVALUATION_REQUEST_FORMAT",
    "MAX_EVALUATION_REQUEST_BYTES",
    "MAX_EVALUATION_REQUEST_DEPTH",
    "MAX_EVALUATION_REQUEST_NODES",
    "ArtifactRequest",
    "CAPTURED_EVALUATION_REQUEST_FORMAT_VERSION",
    "CapturedEvaluationRequest",
    "CapturedJudgeRequest",
    "CapturedSourceRequest",
    "ComparisonRequest",
    "ComparisonSideRequest",
    "evaluation_request_mode",
    "EvaluationRequest",
    "EvaluationRequestError",
    "ExecutionRequest",
    "ImportSideRequest",
    "LocalDatasetRequest",
    "ObservationRequest",
    "OutputRequest",
    "ProviderResolver",
    "RuntimeRequest",
    "load_evaluation_request",
]
