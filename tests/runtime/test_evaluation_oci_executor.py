from __future__ import annotations

import subprocess
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

import invarlock.evaluation_oci as evaluation_oci
from invarlock.core.evaluation_request import (
    ArtifactRequest,
    ComparisonRequest,
    ComparisonSideRequest,
    EvaluationRequest,
    ExecutionRequest,
    OutputRequest,
    RuntimeRequest,
)
from invarlock.core.registry import CoreRegistry
from invarlock.core.runtime_provider import RuntimeProvider
from invarlock.evaluation_oci import (
    OciEvaluationError,
    OciEvaluationLaunch,
    OciRuntimeExecutor,
    OciSideLaunch,
    _workers_may_run_parallel,
)
from invarlock.evaluation_run import EvaluationRunResult, load_runtime_side_evidence
from invarlock.evidence_pack import RuntimeSideEvidence
from invarlock.evidence_pack_contract import schedule_bytes as canonical_schedule_bytes
from tests.evidence_packs._support_publication import _schedule
from tests.runtime._support_oci import _BASELINE_DIGEST, _SUBJECT_DIGEST, _launch


def _side(root: Path, name: str, provider: str) -> ComparisonSideRequest:
    artifact = root / "models" / name
    artifact.mkdir(parents=True)
    return ComparisonSideRequest(
        artifact=ArtifactRequest(
            path=artifact,
            model_id=f"local/{name}",
            locator=f"artifact:{name}",
        ),
        runtime=RuntimeRequest(
            provider=provider,
            settings={"batch_size": 1, "timeout_seconds": 30},
        ),
    )


def _request(root: Path) -> EvaluationRequest:
    return EvaluationRequest(
        format_version="invarlock/evaluation-request-v1",
        root=root,
        comparison=ComparisonRequest(
            baseline=_side(root, "baseline", "hf_transformers"),
            subject=_side(root, "subject", "tensorrt_llm"),
            dataset=root / "dataset.jsonl",
            policy=root / "policy.json",
            task="text_causal",
            metric="exact_match",
        ),
        execution=ExecutionRequest(
            mode="run",
            records=None,
            schedule=None,
            baseline=None,
            subject=None,
        ),
        output=OutputRequest(evidence=root / "evidence"),
    )


def test_executor_resolves_each_side_with_its_exact_image_and_device(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    executor = OciRuntimeExecutor(_launch(), environment={})
    registry = CoreRegistry()

    baseline = executor.resolve(
        request_root=request.root,
        role="baseline",
        side=request.comparison.baseline,
        provider=registry.get_runtime_provider("hf_transformers"),
    )
    subject_provider = SimpleNamespace(name="tensorrt_llm")
    subject_root = tmp_path / "subject-resources"
    subject_root.mkdir()
    subject_artifact = request.comparison.subject.artifact.path
    assert subject_artifact is not None
    tokenizer_contract = tmp_path / "tokenizer-contract.json"
    tokenizer_contract.write_text("{}\n", encoding="utf-8")
    environment = {
        "INVARLOCK_TENSORRT_LLM_RESOURCE_ROOT": str(tmp_path),
        "INVARLOCK_TENSORRT_LLM_TOKENIZER_CONTRACT": tokenizer_contract.name,
    }
    executor = OciRuntimeExecutor(_launch(), environment=environment)
    subject = executor.resolve(
        request_root=request.root,
        role="subject",
        side=request.comparison.subject,
        provider=cast(RuntimeProvider, subject_provider),
    )

    assert baseline.container_image_digest == _BASELINE_DIGEST
    assert baseline.device_kind == "cpu"
    assert subject.container_image_digest == _SUBJECT_DIGEST
    assert subject.device_kind == "cuda"


def test_executor_snapshots_caller_owned_resource_environment(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    for root in (first, second):
        (root / "model").mkdir(parents=True)
        (root / "images").mkdir()
    environment = {
        "INVARLOCK_HF_VISION_TEXT_RESOURCE_ROOT": str(first),
        "INVARLOCK_HF_VISION_TEXT_CONTENT_STORE": "images",
    }
    executor = OciRuntimeExecutor(_launch(), environment=environment)
    assert executor.environment is environment
    environment["INVARLOCK_HF_VISION_TEXT_RESOURCE_ROOT"] = str(second)
    side = ComparisonSideRequest(
        artifact=ArtifactRequest(
            path=first / "model",
            model_id="local/vision",
            locator="artifact:vision",
        ),
        runtime=RuntimeRequest(provider="hf_vision_text", settings={}),
    )

    resources = executor.resolve(
        request_root=tmp_path,
        role="baseline",
        side=side,
        provider=cast(RuntimeProvider, SimpleNamespace(name="hf_vision_text")),
    )

    assert resources.root == first
    assert resources.support_path("content_store") == first / "images"


@pytest.mark.parametrize(
    ("baseline", "subject", "expected"),
    [
        ("cpu", "cpu", True),
        ("cuda", "cuda", False),
        ("cuda:0", "cuda:0", False),
        ("cuda:0", "cuda:1", True),
        ("cpu", "cuda:1", False),
    ],
)
def test_worker_parallelism_never_shares_one_cuda_device(
    baseline: str, subject: str, expected: bool
) -> None:
    launch = OciEvaluationLaunch(
        engine="docker",
        baseline=OciSideLaunch(
            image_ref=f"registry.example/baseline@{_BASELINE_DIGEST}",
            image_digest=_BASELINE_DIGEST,
            device=baseline,
        ),
        subject=OciSideLaunch(
            image_ref=f"registry.example/subject@{_SUBJECT_DIGEST}",
            image_digest=_SUBJECT_DIGEST,
            device=subject,
        ),
    )
    assert _workers_may_run_parallel(launch) is expected


class _Registry:
    def get_runtime_provider(self, name: str) -> RuntimeProvider:
        return cast(RuntimeProvider, SimpleNamespace(name=name))


def _evidence(role: str) -> RuntimeSideEvidence:
    return RuntimeSideEvidence(
        run_report=f"{role}-report".encode(),
        runtime_manifest=f"{role}-manifest".encode(),
        runtime_config=f"{role}-config".encode(),
        artifact_identity=f"{role}-identity".encode(),
        provider_receipt=role.encode(),
        scoring_observation=f"{role}-observation".encode(),
    )


def _executor_inputs(tmp_path: Path) -> tuple[EvaluationRequest, dict[str, str]]:
    request = _request(tmp_path)
    support = {
        "INVARLOCK_TENSORRT_LLM_RESOURCE_ROOT": str(tmp_path),
        "INVARLOCK_TENSORRT_LLM_TOKENIZER_CONTRACT": "models/subject/tokenizer.json",
    }
    (tmp_path / "models/subject/tokenizer.json").write_text("{}")
    return request, support


def _execute_pair(
    launch: OciEvaluationLaunch, request: EvaluationRequest, support: dict[str, str]
) -> EvaluationRunResult:
    return OciRuntimeExecutor(launch, environment=support).execute(
        request,
        registry=cast(CoreRegistry, _Registry()),
        schedule_bytes=canonical_schedule_bytes(_schedule()),
        policy_digest="sha256:" + "c" * 64,
    )


def test_executor_launches_different_images_and_collects_only_complete_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, support = _executor_inputs(tmp_path)
    commands: list[list[str]] = []

    observed_timeouts: list[int] = []

    def run(
        command: list[str], *, timeout_seconds: int
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        observed_timeouts.append(timeout_seconds)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(evaluation_oci, "run_side_worker", run)
    monkeypatch.setattr(
        evaluation_oci,
        "ThreadPoolExecutor",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("cpu/cuda workers must run sequentially")
        ),
    )
    monkeypatch.setattr(
        evaluation_oci,
        "load_runtime_side_evidence",
        lambda path: _evidence(path.parent.name.removesuffix("-output")),
    )
    monkeypatch.setattr(
        evaluation_oci,
        "decode_runtime_provider_receipt",
        lambda payload: SimpleNamespace(
            outer_image_digest=(
                _BASELINE_DIGEST if payload == b"baseline" else _SUBJECT_DIGEST
            )
        ),
    )

    result = _execute_pair(_launch(), request, support)

    assert len(commands) == 2
    assert observed_timeouts == [120, 120]
    assert any(_launch().baseline.image_ref in command for command in commands)
    assert any(_launch().subject.image_ref in command for command in commands)
    assert result.baseline.run_report == b"baseline-report"
    assert result.subject.run_report == b"subject-report"
    assert result.baseline_runtime_digest != result.subject_runtime_digest
    baseline_command = next(
        command for command in commands if _launch().baseline.image_ref in command
    )
    subject_command = next(
        command for command in commands if _launch().subject.image_ref in command
    )
    assert str(tmp_path / "models/baseline") in " ".join(baseline_command)
    assert str(tmp_path / "models/subject") not in " ".join(baseline_command)
    assert str(tmp_path / "models/subject") in " ".join(subject_command)
    assert str(tmp_path / "models/baseline") not in " ".join(subject_command)
    assert "/opt/invarlock/bin/tensorrt-llm-runner" not in subject_command


def test_executor_fails_closed_when_one_side_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, support = _executor_inputs(tmp_path)

    def run(
        command: list[str], *, timeout_seconds: int
    ) -> subprocess.CompletedProcess[str]:
        assert timeout_seconds == 120
        failed = _launch().subject.image_ref in command
        return subprocess.CompletedProcess(
            command,
            7 if failed else 0,
            stdout="",
            stderr="backend failed" if failed else "",
        )

    monkeypatch.setattr(evaluation_oci, "run_side_worker", run)
    with pytest.raises(OciEvaluationError, match="subject worker exited with status 7"):
        _execute_pair(_launch(), request, support)


def test_sequential_executor_does_not_start_subject_after_baseline_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, support = _executor_inputs(tmp_path)
    commands: list[list[str]] = []

    def run(
        command: list[str], *, timeout_seconds: int
    ) -> subprocess.CompletedProcess[str]:
        assert timeout_seconds == 120
        commands.append(command)
        is_baseline = _launch().baseline.image_ref in command
        return subprocess.CompletedProcess(
            command,
            7 if is_baseline else 0,
            stdout="",
            stderr="baseline failed" if is_baseline else "",
        )

    monkeypatch.setattr(evaluation_oci, "run_side_worker", run)

    with pytest.raises(
        OciEvaluationError, match="baseline worker exited with status 7"
    ):
        _execute_pair(_launch(), request, support)

    assert len(commands) == 1
    assert _launch().baseline.image_ref in commands[0]


def _parallel_launch() -> OciEvaluationLaunch:
    launch = _launch()
    return replace(launch, subject=replace(launch.subject, device="cpu"))


def _cancelled_worker(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        command,
        evaluation_oci._WORKER_CANCELLED_STATUS,  # noqa: SLF001
        stdout="",
        stderr="worker cancelled after paired side failure",
    )


def _install_failing_pair(
    monkeypatch: pytest.MonkeyPatch,
    launch: OciEvaluationLaunch,
    run_baseline: Callable[[list[str]], subprocess.CompletedProcess[str]],
) -> threading.Event:
    both_started = threading.Barrier(2)
    subject_cancelled = threading.Event()

    def run(
        command: list[str],
        *,
        timeout_seconds: int,
        cancellation_event: threading.Event,
    ) -> subprocess.CompletedProcess[str]:
        assert timeout_seconds == 120
        both_started.wait(timeout=2)
        if launch.baseline.image_ref in command:
            return run_baseline(command)
        assert cancellation_event.wait(timeout=2)
        subject_cancelled.set()
        return _cancelled_worker(command)

    monkeypatch.setattr(evaluation_oci, "run_side_worker", run)
    return subject_cancelled


def test_parallel_executor_cancels_sibling_after_side_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, support = _executor_inputs(tmp_path)
    launch = _parallel_launch()

    def fail_side(command: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            command, 7, stdout="", stderr="baseline failed"
        )

    subject_cancelled = _install_failing_pair(monkeypatch, launch, fail_side)

    with pytest.raises(
        OciEvaluationError, match="baseline worker exited with status 7"
    ):
        _execute_pair(launch, request, support)

    assert subject_cancelled.is_set()


def test_parallel_executor_cancels_sibling_when_worker_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, support = _executor_inputs(tmp_path)
    launch = _parallel_launch()

    def fail_launch(_command: list[str]) -> subprocess.CompletedProcess[str]:
        raise RuntimeError("launcher failed")

    subject_cancelled = _install_failing_pair(monkeypatch, launch, fail_launch)

    with pytest.raises(RuntimeError, match="launcher failed"):
        _execute_pair(launch, request, support)

    assert subject_cancelled.is_set()


@pytest.mark.parametrize(
    "control_error",
    [
        pytest.param(KeyboardInterrupt(), id="keyboard-interrupt"),
        pytest.param(SystemExit(17), id="system-exit"),
    ],
)
def test_parallel_executor_does_not_mask_worker_control_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    control_error: BaseException,
) -> None:
    request, support = _executor_inputs(tmp_path)
    launch = _parallel_launch()
    subject_observed_cancellation = threading.Event()

    def run(
        command: list[str],
        *,
        timeout_seconds: int,
        cancellation_event: threading.Event,
    ) -> subprocess.CompletedProcess[str]:
        assert timeout_seconds == 120
        if launch.baseline.image_ref in command:
            raise RuntimeError("launcher failed first")
        assert cancellation_event.wait(timeout=2)
        subject_observed_cancellation.set()
        raise control_error

    monkeypatch.setattr(evaluation_oci, "run_side_worker", run)

    with pytest.raises(type(control_error)) as raised:
        _execute_pair(launch, request, support)

    if isinstance(control_error, SystemExit):
        assert raised.value.code == 17
    assert subject_observed_cancellation.is_set()


def test_parallel_executor_cancels_workers_when_collection_is_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, support = _executor_inputs(tmp_path)
    launch = _parallel_launch()
    worker_started = (threading.Event(), threading.Event())
    worker_cancelled = (threading.Event(), threading.Event())

    def run(
        command: list[str],
        *,
        timeout_seconds: int,
        cancellation_event: threading.Event,
    ) -> subprocess.CompletedProcess[str]:
        assert timeout_seconds == 120
        index = 0 if launch.baseline.image_ref in command else 1
        worker_started[index].set()
        assert cancellation_event.wait(timeout=2)
        worker_cancelled[index].set()
        return _cancelled_worker(command)

    def interrupt_collection(_futures: object) -> None:
        assert all(started.wait(timeout=2) for started in worker_started)
        raise KeyboardInterrupt

    monkeypatch.setattr(evaluation_oci, "run_side_worker", run)
    monkeypatch.setattr(evaluation_oci, "as_completed", interrupt_collection)

    with pytest.raises(KeyboardInterrupt):
        _execute_pair(launch, request, support)

    assert all(cancelled.is_set() for cancelled in worker_cancelled)


def test_six_file_loader_rejects_partial_or_mixed_output(tmp_path: Path) -> None:
    output = tmp_path / "output"
    output.mkdir()
    names = {
        "report.json",
        "runtime.manifest.json",
        "run.yaml",
        "model-artifact.identity.json",
        "runtime-provider.receipt.json",
        "runtime-scoring.observation.json",
    }
    for name in names - {"report.json"}:
        output.joinpath(name).write_text("{}")
    with pytest.raises(ValueError, match="missing report.json"):
        load_runtime_side_evidence(output)
    output.joinpath("report.json").write_text("{}")
    output.joinpath("foreign.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected foreign.json"):
        load_runtime_side_evidence(output)
