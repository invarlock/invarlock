"""Bound Transformers scoring sessions and verified observation receipts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

from invarlock.core.runtime_provider import (
    EvaluationBatch,
    HFSnapshotArtifactIdentity,
    RuntimeBackendIdentity,
    RuntimeDeviceFacts,
    RuntimeExecutionSettings,
    RuntimeProviderCapabilities,
    RuntimeProviderPluginIdentity,
    RuntimeProviderReceipt,
    ScoringObservation,
)
from invarlock.core.runtime_provider.types import RuntimeScorer
from invarlock.runtime_providers._hf_transformers_identity import _sha256
from invarlock.runtime_providers._text_scoring import matches_batch

HF_TRANSFORMERS_NAME = "hf_transformers"


@dataclass(frozen=True)
class _HFReceiptProvenance:
    plugin: RuntimeProviderPluginIdentity
    backend: RuntimeBackendIdentity
    capabilities: RuntimeProviderCapabilities
    artifact_identity: HFSnapshotArtifactIdentity
    execution_settings: RuntimeExecutionSettings
    device: RuntimeDeviceFacts
    outer_image_digest: str


@dataclass
class _HFTransformersSession:
    _scorer: RuntimeScorer
    _close_callback: Callable[[], None] | None = None
    _artifact_identity_sha256: str | None = None
    _receipt_provenance: _HFReceiptProvenance | None = None
    _revalidate_binding: Callable[[], None] | None = field(
        default=None, repr=False, compare=False
    )
    _latest_observation_sha256: str | None = None
    _closed: bool = False

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("runtime provider session is closed")

    def score(self, batch: EvaluationBatch) -> ScoringObservation:
        """Delegate scoring and fail closed on schedule/pairing drift."""

        self._require_open()
        self._latest_observation_sha256 = None
        provenance = self._receipt_provenance
        if provenance is None:
            direct_scorer = cast(
                Callable[[EvaluationBatch], ScoringObservation], self._scorer
            )
            observation = direct_scorer(batch)
        else:
            if self._revalidate_binding is not None:
                self._revalidate_binding()
            try:
                observation = self._scorer(batch, provenance.execution_settings)
            except TypeError as exc:
                raise RuntimeError(
                    "strict hf_transformers scorer must accept the exact runtime "
                    "execution settings contract"
                ) from exc
            finally:
                if self._revalidate_binding is not None:
                    self._revalidate_binding()
        if not isinstance(observation, ScoringObservation):
            raise TypeError("runtime scorer must return ScoringObservation")
        if observation.provider_name != HF_TRANSFORMERS_NAME:
            raise ValueError("scoring observation provider does not match session")
        if (
            self._artifact_identity_sha256 is not None
            and observation.artifact_identity_sha256 != self._artifact_identity_sha256
        ):
            raise ValueError(
                "scoring observation artifact identity does not match session"
            )
        if observation.schedule_sha256 != batch.schedule_sha256:
            raise ValueError("scoring observation schedule does not match batch")
        if not matches_batch(batch, observation.records):
            raise ValueError("scoring observation pairing does not match batch")
        from invarlock.runtime_provider_evidence import encode_scoring_observation

        self._latest_observation_sha256 = _sha256(
            encode_scoring_observation(observation)
        )
        return observation

    def runtime_receipt(self) -> RuntimeProviderReceipt:
        """Return strict provenance bound to the latest complete observation."""

        self._require_open()
        if self._receipt_provenance is None:
            raise RuntimeError(
                "runtime provider receipt requires strict authenticated execution"
            )
        if self._latest_observation_sha256 is None:
            raise RuntimeError("runtime provider receipt is unavailable before scoring")
        provenance = self._receipt_provenance
        return RuntimeProviderReceipt(
            plugin=provenance.plugin,
            backend=provenance.backend,
            capabilities=provenance.capabilities,
            artifact_identity=provenance.artifact_identity,
            execution_settings=provenance.execution_settings,
            device=provenance.device,
            outer_image_digest=provenance.outer_image_digest,
            scoring_observation_sha256=self._latest_observation_sha256,
        )

    def close(self) -> None:
        """Run the existing lifecycle callback at most once."""

        if self._closed:
            return
        self._closed = True
        if self._close_callback is not None:
            self._close_callback()
