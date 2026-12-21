"""Built-in Hugging Face provider for authenticated local checkpoints.

The provider loads a resolved local checkpoint, records its model and tokenizer
identity, and emits per-record scoring facts for independent verification.
Optional backend imports remain lazy so the core package stays Torch-free.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from invarlock import __version__ as INVARLOCK_VERSION
from invarlock.core.checkpoint_identity import (
    CheckpointIdentityError,
    checkpoint_tree_sha256,
)
from invarlock.core.runtime_provider import (
    INVARLOCK_RUNTIME_PROVIDER_ABI,
    EvaluationBatch,
    HFSnapshotArtifactIdentity,
    ModelRuntimeSpec,
    RuntimeArtifactResources,
    RuntimeExecutionContext,
    RuntimeExecutionSettings,
    RuntimeProviderCapabilities,
    RuntimeProviderPluginIdentity,
    ScoringObservation,
    artifact_identity_sha256,
)
from invarlock.core.runtime_provider.request_bindings import (
    HF_TRANSFORMERS_REQUEST_SETTINGS as _ALLOWED_SETTINGS,
)
from invarlock.core.runtime_provider.request_bindings import (
    HF_TRANSFORMERS_REQUIRED_REQUEST_SETTINGS as _REQUIRED_RECEIPT_SETTINGS,
)
from invarlock.core.runtime_provider.scoring_digests import scoring_records_sha256
from invarlock.core.runtime_provider.types import (
    JSONScalar,
    RuntimeScorer,
)
from invarlock.runtime_providers._hf_tensor_binding import _require_safetensors_match
from invarlock.runtime_providers._hf_transformers_config import (
    _require_model_config_match,
    _require_model_eval_mode,
)
from invarlock.runtime_providers._hf_transformers_identity import (
    _installed_backend_identity,
    _observed_device_facts,
    hf_tokenizer_contract_sha256,
)
from invarlock.runtime_providers._hf_transformers_loading import (
    load_hf_model_with_strict_loading_info,
    load_hf_text_tokenizer,
    load_local_text_model,
)
from invarlock.runtime_providers._hf_transformers_scoring import _hf_score_record
from invarlock.runtime_providers._hf_transformers_session import (
    HF_TRANSFORMERS_NAME,
    _HFReceiptProvenance,
    _HFTransformersSession,
)
from invarlock.runtime_providers._settings import required_integer as _required_integer
from invarlock.runtime_security_helpers import (
    network_allowed,
    remote_code_allowed,
    resolve_runtime_image,
    resolve_runtime_image_digest,
    strict_container_boundary_present,
    third_party_plugins_allowed,
)

_POSITIVE_INTEGER_SETTINGS = frozenset(
    {"batch_size", "context_length", "max_output_tokens", "timeout_seconds"}
)
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_WINDOWS_ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:[\\/]")


def _optional_text(settings: Mapping[str, JSONScalar], name: str) -> str | None:
    value = settings.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty trimmed string")
    return value


def _optional_sha256(settings: Mapping[str, JSONScalar], name: str) -> str | None:
    value = _optional_text(settings, name)
    if value is None:
        return None
    canonical = value.removeprefix("sha256:")
    if _SHA256.fullmatch(canonical) is None:
        raise ValueError(f"{name} must be a sha256 digest")
    return canonical


def _is_local_path_like(model_id: str) -> bool:
    try:
        exists_locally = Path(model_id).exists()
    except OSError:
        # Path APIs reject some malformed/oversized host inputs. Treat those as
        # path-like so they can never flow into a public artifact identity.
        exists_locally = True
    return bool(
        Path(model_id).is_absolute()
        or exists_locally
        or model_id.startswith(("./", "../", "~/"))
        or "\\" in model_id
        or _WINDOWS_ABSOLUTE_PATH.match(model_id)
    )


def _validate_setting_values(spec: ModelRuntimeSpec) -> None:
    for name in _POSITIVE_INTEGER_SETTINGS:
        value = spec.settings.get(name)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
        ):
            raise ValueError(f"{name} must be a positive integer")

    seed = spec.settings.get("seed")
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
    ):
        raise ValueError("seed must be a non-negative integer")

    offline = spec.settings.get("offline")
    if offline is not None and not isinstance(offline, bool):
        raise ValueError("offline must be boolean")

    _optional_text(spec.settings, "immutable_revision")
    _optional_sha256(spec.settings, "checkpoint_tree_sha256")
    _optional_sha256(spec.settings, "tokenizer_metadata_sha256")


def _strict_execution_settings(spec: ModelRuntimeSpec) -> RuntimeExecutionSettings:
    missing = _REQUIRED_RECEIPT_SETTINGS - set(spec.settings)
    if missing:
        rendered = ", ".join(sorted(missing))
        raise ValueError(
            "strict hf_transformers receipt requires setting(s): " + rendered
        )
    if spec.settings.get("offline") is not True:
        raise ValueError("strict hf_transformers receipt requires offline=true")
    return RuntimeExecutionSettings(
        seed=_required_integer(spec.settings, "seed", positive=False),
        context_length=_required_integer(
            spec.settings, "context_length", positive=True
        ),
        batch_size=_required_integer(spec.settings, "batch_size", positive=True),
        max_output_tokens=_required_integer(
            spec.settings, "max_output_tokens", positive=True
        ),
        timeout_seconds=_required_integer(
            spec.settings, "timeout_seconds", positive=True
        ),
        allow_network=False,
    )


def _image_ref_matches_digest(image_ref: str, image_digest: str) -> bool:
    if image_ref == image_digest:
        return True
    repository, separator, digest = image_ref.rpartition("@")
    return bool(repository and separator and digest == image_digest)


def _require_strict_runtime_boundary(context: RuntimeExecutionContext) -> None:
    if context.allow_network:
        raise ValueError("strict hf_transformers execution must disable network")
    if network_allowed():
        raise ValueError("strict hf_transformers execution must be offline")
    if remote_code_allowed():
        raise ValueError("strict hf_transformers execution must disable remote code")
    if third_party_plugins_allowed():
        raise ValueError(
            "strict hf_transformers execution must disable third-party plugins"
        )
    if not strict_container_boundary_present():
        raise ValueError(
            "strict hf_transformers execution requires the authenticated "
            "container boundary"
        )
    image_digest = context.container_image_digest
    if image_digest is None:
        raise ValueError(
            "strict hf_transformers execution requires a pinned outer container image"
        )
    if resolve_runtime_image_digest() != image_digest:
        raise ValueError(
            "strict hf_transformers runtime image digest does not match the "
            "container context"
        )
    if not _image_ref_matches_digest(resolve_runtime_image(), image_digest):
        raise ValueError(
            "strict hf_transformers runtime image reference must embed the exact digest"
        )


def require_loaded_hf_checkpoint_binding(
    *,
    spec: ModelRuntimeSpec,
    identity: HFSnapshotArtifactIdentity,
    model: object,
    tokenizer: object,
    checkpoint: Path | None = None,
) -> None:
    """Bind the live model/tokenizer to one locally authenticated checkpoint."""

    checkpoint = (
        Path(spec.model_id).expanduser() if checkpoint is None else Path(checkpoint)
    )
    if not checkpoint.is_dir():
        raise RuntimeError(
            "strict HF runtime-behavior evidence requires a materialized local "
            "checkpoint; a remote revision alone cannot bind the loaded model"
        )
    declared_tree = identity.checkpoint_tree_sha256
    if declared_tree is None:
        raise RuntimeError(
            "strict HF runtime-behavior evidence requires checkpoint_tree_sha256"
        )
    try:
        before = checkpoint_tree_sha256(checkpoint).removeprefix("sha256:")
    except (CheckpointIdentityError, OSError) as exc:
        raise RuntimeError(
            "strict HF checkpoint tree could not be authenticated"
        ) from exc
    if before != declared_tree:
        raise ValueError(
            "strict HF checkpoint tree does not match the authenticated identity"
        )
    tokenizer_sha256 = hf_tokenizer_contract_sha256(tokenizer)
    if tokenizer_sha256 != identity.tokenizer_metadata_sha256:
        raise ValueError(
            "strict HF live tokenizer does not match tokenizer_metadata_sha256"
        )
    _require_model_eval_mode(model)
    authenticated_config = _require_model_config_match(checkpoint, model=model)
    _require_safetensors_match(
        checkpoint,
        model=model,
        authenticated_config=authenticated_config,
    )
    try:
        after = checkpoint_tree_sha256(checkpoint).removeprefix("sha256:")
    except (CheckpointIdentityError, OSError) as exc:
        raise RuntimeError(
            "strict HF checkpoint tree could not be reauthenticated"
        ) from exc
    if after != before:
        raise RuntimeError("strict HF checkpoint tree changed during model binding")


@dataclass(frozen=True)
class HFTransformersCausalScorer:
    """Provider-owned deterministic scorer bound to one model and tokenizer."""

    model: object = field(repr=False, compare=False)
    tokenizer: object = field(repr=False, compare=False)
    artifact_identity_sha256: str
    checkpoint_path: Path | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if _SHA256.fullmatch(self.artifact_identity_sha256) is None:
            raise ValueError("artifact_identity_sha256 must be a sha256 digest")
        if self.checkpoint_path is not None:
            checkpoint = Path(self.checkpoint_path)
            if not checkpoint.is_absolute():
                raise ValueError("checkpoint_path must be absolute")
            object.__setattr__(self, "checkpoint_path", checkpoint)

    def require_binding(self, *, model: object, artifact_identity_sha256: str) -> None:
        if self.model is not model:
            raise ValueError("strict HF scorer is not bound to the exact native model")
        if self.artifact_identity_sha256 != artifact_identity_sha256:
            raise ValueError(
                "strict HF scorer artifact identity does not match the model spec"
            )

    def __call__(
        self, batch: EvaluationBatch, settings: RuntimeExecutionSettings
    ) -> ScoringObservation:
        if settings.batch_size != 1:
            raise ValueError("strict HF causal scoring currently requires batch_size=1")
        torch = importlib.import_module("torch")
        tokenizer_call = self.tokenizer if callable(self.tokenizer) else None
        decode = getattr(self.tokenizer, "decode", None)
        if (
            not callable(self.model)
            or not callable(tokenizer_call)
            or not callable(decode)
        ):
            raise RuntimeError(
                "strict HF causal scorer requires model and tokenizer APIs"
            )
        _require_model_eval_mode(self.model)

        parameters = tuple(cast(Any, self.model).parameters())
        tensors = parameters or tuple(cast(Any, self.model).buffers())
        if not tensors:
            raise RuntimeError("strict HF native model has no execution tensors")
        device = tensors[0].device
        records = []
        deterministic_enabled = bool(torch.are_deterministic_algorithms_enabled())
        deterministic_warn_only = bool(
            torch.is_deterministic_algorithms_warn_only_enabled()
        )
        torch.use_deterministic_algorithms(True, warn_only=False)
        try:
            with torch.random.fork_rng(), torch.inference_mode():
                torch.manual_seed(settings.seed)
                if getattr(device, "type", None) == "cuda":
                    torch.cuda.manual_seed_all(settings.seed)
                if batch.task != "text_causal":
                    raise ValueError("built-in HF execution supports only text_causal")
                for record in batch.records:
                    records.append(
                        _hf_score_record(
                            record=record,
                            metric=batch.metric,
                            tokenizer=self.tokenizer,
                            tokenizer_call=tokenizer_call,
                            decode=decode,
                            model=self.model,
                            torch=torch,
                            device=device,
                            settings=settings,
                        )
                    )
        finally:
            torch.use_deterministic_algorithms(
                deterministic_enabled,
                warn_only=deterministic_warn_only,
            )
        aggregate_source_sha256 = scoring_records_sha256(records)
        return ScoringObservation(
            provider_name=HFTransformersProvider.name,
            artifact_identity_sha256=self.artifact_identity_sha256,
            schedule_sha256=batch.schedule_sha256,
            records=tuple(records),
            aggregate_source_sha256=aggregate_source_sha256,
        )


def _require_strict_execution_binding(
    *,
    spec: ModelRuntimeSpec,
    identity: HFSnapshotArtifactIdentity,
    context: RuntimeExecutionContext,
) -> RuntimeScorer:
    scorer = context.scorer
    if not isinstance(scorer, HFTransformersCausalScorer):
        raise RuntimeError(
            "strict HF runtime-behavior evidence requires the provider-owned "
            "HFTransformersCausalScorer; arbitrary scorer callbacks are not "
            "authenticated"
        )
    assert context.provider_state is not None
    expected_identity_sha256 = artifact_identity_sha256(identity)
    scorer.require_binding(
        model=context.provider_state,
        artifact_identity_sha256=expected_identity_sha256,
    )
    require_loaded_hf_checkpoint_binding(
        spec=spec,
        identity=identity,
        model=context.provider_state,
        tokenizer=scorer.tokenizer,
        checkpoint=scorer.checkpoint_path,
    )
    return scorer


class HFTransformersProvider:
    """Reference provider for the existing in-process HF adapter pipeline."""

    name = HF_TRANSFORMERS_NAME
    abi_version = INVARLOCK_RUNTIME_PROVIDER_ABI

    def validate_config(self, spec: ModelRuntimeSpec) -> None:
        if spec.provider_name != self.name:
            raise ValueError(
                f"provider_name must be {self.name!r}, got {spec.provider_name!r}"
            )
        unknown = set(spec.settings) - _ALLOWED_SETTINGS
        if unknown:
            rendered = ", ".join(sorted(unknown))
            raise ValueError(f"unsupported hf_transformers setting(s): {rendered}")
        _validate_setting_values(spec)

    def capabilities(self) -> RuntimeProviderCapabilities:
        return RuntimeProviderCapabilities(
            provider_name=self.name,
            artifact_formats=("hf_snapshot",),
            tasks=("text_causal",),
            metrics=(
                "exact_match",
                "normalized_nll_per_utf8_byte",
            ),
            execution_modes=("in_process",),
            required_extra=None,
            required_image=None,
        )

    def identify_artifact(self, spec: ModelRuntimeSpec) -> HFSnapshotArtifactIdentity:
        self.validate_config(spec)
        immutable_revision = _optional_text(spec.settings, "immutable_revision")
        checkpoint_tree_sha256 = _optional_sha256(
            spec.settings, "checkpoint_tree_sha256"
        )
        tokenizer_metadata_sha256 = _optional_sha256(
            spec.settings, "tokenizer_metadata_sha256"
        )
        if immutable_revision is None and checkpoint_tree_sha256 is None:
            raise ValueError(
                "hf_transformers requires an immutable identity revision or tree digest"
            )
        if tokenizer_metadata_sha256 is None:
            raise ValueError(
                "hf_transformers requires tokenizer_metadata_sha256 for artifact identity"
            )
        logical_model_id = spec.model_id
        if _is_local_path_like(spec.model_id):
            if checkpoint_tree_sha256 is None:
                raise ValueError(
                    "local hf_transformers paths require checkpoint_tree_sha256"
                )
            logical_model_id = f"local-checkpoint-{checkpoint_tree_sha256[:12]}"
        return HFSnapshotArtifactIdentity(
            model_id=logical_model_id,
            immutable_revision=immutable_revision,
            checkpoint_tree_sha256=checkpoint_tree_sha256,
            tokenizer_metadata_sha256=tokenizer_metadata_sha256,
        )

    def authenticate_artifact(
        self, spec: ModelRuntimeSpec, artifact_path: Path
    ) -> HFSnapshotArtifactIdentity:
        """Authenticate local checkpoint bytes without importing model runtimes."""

        identity = self.identify_artifact(spec)
        expected_tree = identity.checkpoint_tree_sha256
        if expected_tree is None:
            raise ValueError(
                "hf_transformers authentication requires checkpoint_tree_sha256"
            )
        try:
            observed_tree = checkpoint_tree_sha256(artifact_path).removeprefix(
                "sha256:"
            )
        except (CheckpointIdentityError, OSError) as exc:
            raise ValueError(
                "hf_transformers checkpoint could not be authenticated"
            ) from exc
        if observed_tree != expected_tree:
            raise ValueError("hf_transformers checkpoint tree digest does not match")
        return identity

    def prepare_execution(
        self,
        spec: ModelRuntimeSpec,
        resources: RuntimeArtifactResources,
    ) -> RuntimeExecutionContext:
        """Load and authenticate one local checkpoint without network or remote code."""

        self.validate_config(spec)
        resources.require_support_names(frozenset())
        checkpoint = resources.primary_path()
        if not checkpoint.is_dir():
            raise ValueError("hf_transformers primary artifact must be a directory")
        identity = self.authenticate_artifact(spec, checkpoint)

        model, tokenizer = load_local_text_model(
            checkpoint, device_kind=resources.device_kind
        )
        identity_sha256 = artifact_identity_sha256(identity)
        scorer = HFTransformersCausalScorer(
            model=model,
            tokenizer=tokenizer,
            artifact_identity_sha256=identity_sha256,
            checkpoint_path=checkpoint,
        )
        require_loaded_hf_checkpoint_binding(
            spec=spec,
            identity=identity,
            model=model,
            tokenizer=tokenizer,
            checkpoint=checkpoint,
        )
        return RuntimeExecutionContext(
            strict=True,
            allow_network=False,
            container_image_digest=resources.container_image_digest,
            device_kind=resources.device_kind,
            artifact_identity_sha256=identity_sha256,
            provider_state=model,
            scorer=scorer,
        )

    def open(
        self,
        spec: ModelRuntimeSpec,
        context: RuntimeExecutionContext,
    ) -> _HFTransformersSession:
        self.validate_config(spec)
        if context.strict:
            _require_strict_runtime_boundary(context)
        if context.strict and context.artifact_identity_sha256 is None:
            raise ValueError(
                "strict hf_transformers execution requires artifact_identity_sha256"
            )
        for field_name in ("provider_state", "scorer"):
            if getattr(context, field_name) is None:
                raise ValueError(
                    f"hf_transformers requires prebound {field_name} in context"
                )
        identity = self.identify_artifact(spec)
        if context.artifact_identity_sha256 is not None:
            expected_identity_sha256 = artifact_identity_sha256(identity)
            if context.artifact_identity_sha256 != expected_identity_sha256:
                raise ValueError(
                    "runtime context artifact identity does not match model spec"
                )
        provenance: _HFReceiptProvenance | None = None
        revalidate_binding: Callable[[], None] | None = None
        runtime_scorer = cast(RuntimeScorer, context.scorer)
        if context.strict:
            runtime_scorer = _require_strict_execution_binding(
                spec=spec,
                identity=identity,
                context=context,
            )
            image_digest = context.container_image_digest
            assert image_digest is not None
            execution_settings = _strict_execution_settings(spec)
            backend = _installed_backend_identity(context.provider_state)
            device = _observed_device_facts(
                context.provider_state,
                expected_device_kind=context.device_kind,
            )
            provenance = _HFReceiptProvenance(
                plugin=RuntimeProviderPluginIdentity(
                    name=self.name,
                    distribution="invarlock",
                    distribution_version=INVARLOCK_VERSION,
                ),
                backend=backend,
                capabilities=self.capabilities(),
                artifact_identity=identity,
                execution_settings=execution_settings,
                device=device,
                outer_image_digest=image_digest,
            )
            if isinstance(runtime_scorer, HFTransformersCausalScorer):
                model = context.provider_state
                tokenizer = runtime_scorer.tokenizer

                def revalidate_binding() -> None:
                    require_loaded_hf_checkpoint_binding(
                        spec=spec,
                        identity=identity,
                        model=model,
                        tokenizer=tokenizer,
                        checkpoint=runtime_scorer.checkpoint_path,
                    )

        return _HFTransformersSession(
            _scorer=runtime_scorer,
            _close_callback=context.close_callback,
            _artifact_identity_sha256=context.artifact_identity_sha256,
            _receipt_provenance=provenance,
            _revalidate_binding=revalidate_binding,
        )


__all__ = [
    "HFTransformersCausalScorer",
    "HFTransformersProvider",
    "INVARLOCK_RUNTIME_PROVIDER_ABI",
    "hf_tokenizer_contract_sha256",
    "load_hf_model_with_strict_loading_info",
    "load_hf_text_tokenizer",
    "require_loaded_hf_checkpoint_binding",
]
