"""Preflight preserves caller-owned resources and workflow-specific failures."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from invarlock import evaluation_transaction as transaction
from invarlock.evaluation_runtime import CallerRuntimeResources
from invarlock.judge_measurements import native_workflow
from invarlock.judge_measurements.workflow import JudgeWorkflowError
from tests._support_native import _materialize_run_request
from tests.core._support_native_judge import _import


def test_direct_run_uses_the_same_resolver_for_preflight_and_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, key = _materialize_run_request(tmp_path)
    image = "sha256:" + "a" * 64
    resolver = Mock(wraps=CallerRuntimeResources(container_image_digest=image))
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_DIGEST", "sha256:" + "b" * 64)
    execute = Mock(side_effect=RuntimeError("worker unavailable"))
    monkeypatch.setattr(transaction, "execute_runtime_comparison", execute)

    with pytest.raises(
        transaction.EvaluationTransactionError, match="worker unavailable"
    ):
        transaction.evaluate_request_file(
            request,
            signing_key_path=key,
            runtime_image_digests=dict.fromkeys(("baseline", "subject"), image),
            resource_resolver=resolver,
        )

    assert [call.kwargs["role"] for call in resolver.resolve.call_args_list] == [
        "baseline",
        "subject",
    ]
    execute.assert_called_once()
    assert execute.call_args.kwargs["resource_resolver"] is resolver
    assert not (tmp_path / "artifacts/evidence").exists()


def test_judge_preflight_preserves_workflow_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, key, _ = _import(tmp_path)
    failure = JudgeWorkflowError("collection unavailable")
    monkeypatch.setattr(
        native_workflow, "collection_preflight", Mock(side_effect=failure)
    )

    with pytest.raises(JudgeWorkflowError) as error:
        transaction.preflight_evaluation_request(request, signing_key_path=key)

    assert error.value is failure
    assert not (tmp_path / "judge-workspace").exists()
    assert not (tmp_path / "artifacts").exists()
