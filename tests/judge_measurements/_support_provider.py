"""Offline provider identity, sessions and plans."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import pytest

from invarlock.core.runtime_provider import (
    EvaluationBatch,
    HFSnapshotArtifactIdentity,
    ModelRuntimeSpec,
    RuntimeArtifactResources,
    RuntimeBackendIdentity,
    RuntimeDeviceFacts,
    RuntimeExecutionContext,
    RuntimeExecutionSettings,
    RuntimeProviderCapabilities,
    RuntimeProviderPluginIdentity,
    RuntimeProviderReceipt,
    RuntimeScoringRecord,
    ScoringObservation,
    artifact_identity_sha256,
)
from invarlock.core.runtime_provider.behavioral_observation import (
    runtime_scoring_records_sha256,
)
from invarlock.judge_measurement_types import JudgeMeasurementPlan, JudgeMeasurements
from invarlock.judge_measurements.contracts import render_judge_request
from invarlock.judge_measurements.runtime_provider import (
    RuntimeProviderJudgeOptions,
    collect_runtime_provider,
)
from invarlock.runtime_provider_evidence import encode_scoring_observation

FIXTURES = Path(__file__).parents[1] / "fixtures" / "judge_measurements"
IMAGE_DIGEST = "sha256:" + "a" * 64


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _load(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text())


def _identity() -> HFSnapshotArtifactIdentity:
    return HFSnapshotArtifactIdentity(
        model_id="local-judge",
        immutable_revision="b" * 40,
        checkpoint_tree_sha256="c" * 64,
        tokenizer_metadata_sha256="d" * 64,
    )


def _spec() -> ModelRuntimeSpec:
    return ModelRuntimeSpec(
        provider_name="hf_transformers",
        model_id="local-judge",
        settings={
            "batch_size": 1,
            "checkpoint_tree_sha256": "c" * 64,
            "context_length": 8192,
            "immutable_revision": "b" * 40,
            "max_output_tokens": 128,
            "offline": True,
            "seed": 7,
            "timeout_seconds": 30,
            "tokenizer_metadata_sha256": "d" * 64,
        },
    )


def _plan(
    runtime_format: str | None = None, *, system: str | None = None
) -> JudgeMeasurementPlan:
    plan = _load("plan.json")
    if runtime_format is not None:
        plan["prompt"]["runtime_format"] = runtime_format
    if system is not None:
        plan["prompt"]["system"] = system
    identity_digest = artifact_identity_sha256(_identity())
    plan["judge"] = {
        "provider": "hf_transformers",
        "requested_model": "local-judge",
        "approved_resolved_models": ["local-judge"],
        "model_identity": {
            "kind": "local_weights",
            "weights_sha256": identity_digest,
        },
        "config": {
            "temperature": "0",
            "top_p": "1",
            "max_output_tokens": 128,
            "seed": 7,
            "reasoning_effort": None,
        },
        "tools": False,
    }
    plan["schedule"]["retry_on"] = []
    runs = {
        "baseline": _load("baseline_run.json"),
        "subject": _load("subject_run.json"),
    }
    for binding in plan["answer_bindings"]:
        for side in ("baseline", "subject"):
            row = next(
                row for row in runs[side]["records"] if row["id"] == binding["case_id"]
            )
            request = render_judge_request(
                plan,
                input_text=row["input"],
                answer_text=row["output"],
                reference_text=row["expected"],
            )
            binding[f"{side}_request_sha256"] = _sha256(request)
    return plan


def _resources(tmp_path: Path) -> RuntimeArtifactResources:
    tmp_path.mkdir(parents=True, exist_ok=True)
    artifact = tmp_path / "model"
    artifact.mkdir()
    return RuntimeArtifactResources(
        root=tmp_path,
        primary_artifact="model",
        support_resources={},
        device_kind="cpu",
        container_image_digest=IMAGE_DIGEST,
    )


def _capabilities() -> RuntimeProviderCapabilities:
    return RuntimeProviderCapabilities(
        provider_name="hf_transformers",
        artifact_formats=("hf_snapshot",),
        tasks=("text_causal",),
        metrics=("exact_match",),
        execution_modes=("container",),
        required_extra=None,
        required_image=None,
    )


@dataclass
class _Session:
    provider: _Provider
    observation: ScoringObservation | None = None
    closed: bool = False

    def score(self, batch: EvaluationBatch) -> ScoringObservation:
        self.provider.score_calls += 1
        if self.provider.fail_score:
            raise RuntimeError("inference stopped after admission")
        output = self.provider.output
        records = tuple(
            RuntimeScoringRecord(
                record_id=(
                    "wrong-record" if self.provider.bad_record else record.record_id
                ),
                input_sha256=record.input_sha256,
                status=cast(Any, self.provider.record_status),
                output_text=output if self.provider.record_status == "ok" else None,
                output_sha256=(
                    (
                        "0" * 64
                        if self.provider.bad_output_digest
                        else _sha256(output.encode())
                    )
                    if self.provider.record_status == "ok"
                    else None
                ),
                error_code=(
                    "fixture_error" if self.provider.record_status == "error" else None
                ),
            )
            for record in batch.records
        )
        self.observation = ScoringObservation(
            provider_name="hf_transformers",
            artifact_identity_sha256=artifact_identity_sha256(_identity()),
            schedule_sha256=(
                "0" * 64 if self.provider.bad_schedule else batch.schedule_sha256
            ),
            records=records,
            aggregate_source_sha256=(
                "0" * 64
                if self.provider.bad_aggregate
                else runtime_scoring_records_sha256(
                    [asdict(record) for record in records]
                )
            ),
        )
        return self.observation

    def runtime_receipt(self) -> RuntimeProviderReceipt:
        assert self.observation is not None
        return RuntimeProviderReceipt(
            plugin=RuntimeProviderPluginIdentity(
                name="hf_transformers",
                distribution=self.provider.distribution,
                distribution_version="0.16.2",
            ),
            backend=RuntimeBackendIdentity(
                name="transformers",
                version="fixture",
                source_sha256="e" * 64,
                binary_sha256=None,
                build_sha256=None,
            ),
            capabilities=_capabilities(),
            artifact_identity=_identity(),
            execution_settings=RuntimeExecutionSettings(
                seed=7,
                context_length=8192,
                batch_size=1,
                max_output_tokens=128,
                timeout_seconds=30,
                allow_network=False,
            ),
            device=RuntimeDeviceFacts(device_kind="cpu", device_name="fixture"),
            outer_image_digest=IMAGE_DIGEST,
            scoring_observation_sha256=_sha256(
                encode_scoring_observation(self.observation)
            ),
        )

    def close(self) -> None:
        self.closed = True


@dataclass
class _Provider:
    name: str = "hf_transformers"
    abi_version: str = "1"
    fail_score: bool = False
    fail_open: bool = False
    authenticate_calls: int = 0
    prepare_calls: int = 0
    open_calls: int = 0
    score_calls: int = 0
    callback_calls: int = 0
    last_session: _Session | None = None
    capabilities_value: RuntimeProviderCapabilities | None = None
    output: str = '{"rating":"correct"}'
    record_status: str = "ok"
    bad_output_digest: bool = False
    bad_schedule: bool = False
    bad_aggregate: bool = False
    bad_record: bool = False
    distribution: str = "invarlock"
    strict_context: bool = True
    has_close_callback: bool = True
    identify_changed: bool = False

    def validate_config(self, spec: ModelRuntimeSpec) -> None:
        assert spec.provider_name == self.name

    def capabilities(self) -> RuntimeProviderCapabilities:
        return self.capabilities_value or _capabilities()

    def identify_artifact(self, spec: ModelRuntimeSpec) -> HFSnapshotArtifactIdentity:
        if self.identify_changed:
            return HFSnapshotArtifactIdentity(
                model_id="local-judge",
                immutable_revision="b" * 40,
                checkpoint_tree_sha256="c" * 64,
                tokenizer_metadata_sha256="f" * 64,
            )
        return _identity()

    def authenticate_artifact(
        self, spec: ModelRuntimeSpec, artifact_path: Path
    ) -> HFSnapshotArtifactIdentity:
        self.authenticate_calls += 1
        assert artifact_path.is_dir()
        return _identity()

    def prepare_execution(
        self, spec: ModelRuntimeSpec, resources: RuntimeArtifactResources
    ) -> RuntimeExecutionContext:
        self.prepare_calls += 1

        def closed() -> None:
            self.callback_calls += 1

        return RuntimeExecutionContext(
            strict=self.strict_context,
            allow_network=False,
            container_image_digest=resources.container_image_digest,
            device_kind=resources.device_kind,
            artifact_identity_sha256=artifact_identity_sha256(_identity()),
            provider_state=object(),
            scorer=lambda batch, settings: None,  # type: ignore[return-value]
            close_callback=closed if self.has_close_callback else None,
        )

    def open(
        self, spec: ModelRuntimeSpec, context: RuntimeExecutionContext
    ) -> _Session:
        self.open_calls += 1
        if self.fail_open:
            raise RuntimeError("open failed")
        self.last_session = _Session(self)
        return self.last_session


def _collect(
    tmp_path: Path, provider: _Provider, checkpoint: Path | None = None
) -> JudgeMeasurements:
    return collect_runtime_provider(
        _plan(),
        provider=provider,
        spec=_spec(),
        resources=_resources(tmp_path),
        baseline_run=_load("baseline_run.json"),
        subject_run=_load("subject_run.json"),
        options=RuntimeProviderJudgeOptions(checkpoint_directory=checkpoint),
    )


@pytest.fixture(autouse=True)
def _strict_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    module = "invarlock.judge_measurements.runtime_provider"
    monkeypatch.setattr(f"{module}.strict_container_boundary_present", lambda: True)
    monkeypatch.setattr(f"{module}.network_allowed", lambda: False)
    monkeypatch.setattr(f"{module}.remote_code_allowed", lambda: False)
    monkeypatch.setattr(f"{module}.third_party_plugins_allowed", lambda: False)
