"""Native ABI adapter for pre-rendered text. Chat sessions share the same engine."""

import hashlib
import os
import time
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import Any

from invarlock import __version__
from invarlock.core.runtime_provider import (
    INVARLOCK_RUNTIME_PROVIDER_ABI,
    EvaluationBatch,
    HFSnapshotArtifactIdentity,
    ModelRuntimeSpec,
    RuntimeArtifactResources,
    RuntimeBackendIdentity,
    RuntimeDeviceFacts,
    RuntimeExecutionContext,
    RuntimeProviderCapabilities,
    RuntimeProviderPluginIdentity,
    RuntimeProviderReceipt,
    RuntimeScoringRecord,
    ScoringObservation,
    artifact_identity_sha256,
    runtime_execution_settings_from_mapping,
)
from invarlock.core.runtime_provider import offline_profile as profile
from invarlock.core.runtime_provider.scoring_digests import scoring_records_sha256
from invarlock.runtime_provider_evidence import encode_scoring_observation
from invarlock.runtime_security_helpers import (
    network_allowed,
    remote_code_allowed,
    strict_container_boundary_present,
    third_party_plugins_allowed,
)

from ._text_scoring import require_text_prompts, scored_text
from .vllm_offline import OfflineEngine, identify


@dataclass
class _Session:
    spec: ModelRuntimeSpec
    model: dict[str, Any]
    engine: OfflineEngine | None
    latest: str | None = None

    def score(self, batch: EvaluationBatch) -> ScoringObservation:
        self.latest = None
        if (
            not self.engine
            or batch.metric != "exact_match"
            or batch.task != "text_causal"
        ):
            raise ValueError(
                "offline generation requires an open exact-match text session"
            )
        require_text_prompts(batch, backend=profile.NAME)
        timeout = int(str(self.spec.settings["timeout_seconds"]))
        deadline_ns = time.monotonic_ns() + timeout * 1_000_000_000
        rows: list[RuntimeScoringRecord] = []
        for group in batched(batch.records, self.model["batch_size"]):
            encoded = [
                self.engine.tokenizer.encode(
                    r.input_text, add_special_tokens=False, truncation=False
                )
                for r in group
            ]
            position = 0
            while position < len(group):
                limit = position
                total = 0
                for tokens in encoded[position:]:
                    reserve = len(tokens) + self.model["output"]
                    if not tokens or reserve > self.model["context"]:
                        raise ValueError("prompt does not fit the vLLM context")
                    if total + reserve > self.model["batch_tokens"]:
                        break
                    total += reserve
                    limit += 1
                if time.monotonic_ns() >= deadline_ns:
                    raise TimeoutError("offline generation deadline exceeded")
                results = self.engine.generate_tokens(
                    encoded[position:limit], "generate"
                )
                for item, output in zip(group[position:limit], results, strict=True):
                    rows.append(scored_text(item, output["text"]))
                position = limit
        if time.monotonic_ns() >= deadline_ns:
            raise TimeoutError("offline generation deadline exceeded")
        records = tuple(rows)
        observation = ScoringObservation(
            profile.NAME,
            artifact_identity_sha256(profile.artifact(self.model)),
            batch.schedule_sha256,
            records,
            scoring_records_sha256(records),
        )
        self.latest = hashlib.sha256(
            encode_scoring_observation(observation)
        ).hexdigest()
        return observation

    def runtime_receipt(self) -> RuntimeProviderReceipt:
        if not self.engine or self.latest is None:
            raise RuntimeError("no complete observation")
        facts = self.engine.receipt
        return RuntimeProviderReceipt(
            RuntimeProviderPluginIdentity(profile.NAME, "invarlock", __version__),
            RuntimeBackendIdentity(
                "vllm",
                facts["backend"],
                facts["wheel"][7:],
                None,
                profile.build_digest(self.model),
            ),
            profile.capabilities(),
            profile.artifact(self.model),
            runtime_execution_settings_from_mapping(
                self.spec.settings, allow_network=False
            ),
            RuntimeDeviceFacts(
                "cuda", facts["device"], cuda_runtime_version=facts["cuda"]
            ),
            facts["image"].split("@")[1],
            self.latest,
        )

    def close(self) -> None:
        engine, self.engine = self.engine, None
        self.latest = None
        if engine is not None:
            engine.close()


class VLLMProvider:
    name = profile.NAME
    abi_version = INVARLOCK_RUNTIME_PROVIDER_ABI

    def capabilities(self) -> RuntimeProviderCapabilities:
        return profile.capabilities()

    def validate_config(self, spec: ModelRuntimeSpec) -> None:
        model = profile.decode(spec.settings)
        if spec.provider_name != self.name or model["model"] != spec.model_id:
            raise ValueError("offline model identity mismatch")

    def identify_artifact(self, spec: ModelRuntimeSpec) -> HFSnapshotArtifactIdentity:
        self.validate_config(spec)
        return profile.artifact(profile.decode(spec.settings))

    def authenticate_artifact(
        self, spec: ModelRuntimeSpec, artifact_path: Path
    ) -> HFSnapshotArtifactIdentity:
        identity = self.identify_artifact(spec)
        observed = identify(artifact_path)
        if (
            observed["artifact"][7:] != identity.checkpoint_tree_sha256
            or observed["tokenizer"][7:] != identity.tokenizer_metadata_sha256
        ):
            raise ValueError("offline checkpoint or tokenizer changed")
        return identity

    def prepare_execution(
        self, spec: ModelRuntimeSpec, resources: RuntimeArtifactResources
    ) -> RuntimeExecutionContext:
        if (
            not strict_container_boundary_present()
            or network_allowed()
            or remote_code_allowed()
            or third_party_plugins_allowed()
        ):
            raise ValueError("vLLM requires the offline native worker")
        root = resources.primary_path()
        model = profile.decode(spec.settings)
        if (
            resources.device_kind != "cuda"
            or resources.container_image_digest
            != model["settings"]["image"].split("@")[1]
            or resources.support_resources
        ):
            raise ValueError("incorrect vLLM device, image or resources")
        identity = self.identify_artifact(spec)
        os.environ["HF_HUB_OFFLINE"] = "1"
        engine = OfflineEngine(model, root=root, tokenize_only=False)
        session = _Session(spec, model, engine)
        return RuntimeExecutionContext(
            strict=True,
            allow_network=False,
            container_image_digest=resources.container_image_digest,
            device_kind="cuda",
            artifact_identity_sha256=artifact_identity_sha256(identity),
            provider_state=session,
            close_callback=session.close,
        )

    def open(
        self, spec: ModelRuntimeSpec, context: RuntimeExecutionContext
    ) -> _Session:
        state = context.provider_state
        if (
            not isinstance(state, _Session)
            or state.engine is None
            or state.spec != spec
            or not context.strict
            or context.allow_network
            or context.device_kind != "cuda"
            or context.container_image_digest
            != state.model["settings"]["image"].split("@")[1]
            or context.artifact_identity_sha256
            != artifact_identity_sha256(self.identify_artifact(spec))
        ):
            raise ValueError("mismatched vLLM execution context")
        return state
