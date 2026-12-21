"""Offline SDK probes for installed batch evaluators."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from invarlock.evaluation_records.batch_integrations import serialize_results

SDK_REQUIREMENTS = {
    "pydantic-evals": ("pydantic_evals", "2.18.0"),
    "evidently": ("evidently", "0.7.21"),
    "mlflow": ("mlflow", "3.14.0"),
    "garak": ("garak", "0.15.1"),
    "trulens": ("trulens", "2.9.0"),
    "openai-evals": ("evals", None),  # Pinned by source revision.
    "azure-ai-evaluation": ("azure.ai.evaluation", "1.18.1"),
}


def _prepare_offline_sdk(provider, monkeypatch, tmp_path):
    import importlib.metadata
    import importlib.util
    import os
    import socket

    module, pinned_version = SDK_REQUIREMENTS[provider]
    required = os.environ.get("INVARLOCK_REQUIRE_EVALUATOR_SDK") in ("1", provider)
    package = "evals" if provider == "openai-evals" else provider
    try:
        installed = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        if required:
            pytest.fail(f"required SDK {package} is missing")
        pytest.skip(f"optional {package} SDK is not installed")
    if pinned_version is not None and installed != pinned_version:
        if required:
            pytest.fail(f"required SDK {package}=={pinned_version}, found {installed}")
        pytest.skip(f"requires pinned {package}=={pinned_version}")
    if provider == "openai-evals":
        lock = (
            Path(__file__).parents[2]
            / "examples/evaluator-qualification/locks/openai-evals.txt"
        )
        expected_revision = lock.read_text().strip().rsplit("@", 1)[-1]
        direct_text = importlib.metadata.distribution(package).read_text(
            "direct_url.json"
        )
        direct = json.loads(direct_text) if direct_text is not None else {}
        if direct.get("vcs_info", {}).get("commit_id") != expected_revision:
            if required:
                pytest.fail("required OpenAI Evals source revision differs from lock")
            pytest.skip("requires pinned OpenAI Evals source revision")
    try:
        available = importlib.util.find_spec(module)
    except ModuleNotFoundError:
        available = None
    if available is None:
        if required:
            pytest.fail(f"required SDK {provider} cannot be imported")
        pytest.skip(f"optional {provider} SDK is not installed")

    def forbid_network(*args, **kwargs):
        raise AssertionError("SDK capture tests cannot access network services")

    monkeypatch.setattr(socket.socket, "connect", forbid_network)
    monkeypatch.setattr(socket, "create_connection", forbid_network)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "unused-offline")
    monkeypatch.setenv("AZURE_TELEMETRY_DISABLED", "1")


def _pydantic_result():
    import asyncio

    from pydantic_evals import Case, Dataset
    from pydantic_evals.evaluators import EqualsExpected

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return Dataset(
            name="offline",
            cases=[Case(name="a", inputs="q", expected_output="yes")],
            evaluators=[EqualsExpected()],
        ).evaluate_sync(lambda value: "yes")
    finally:
        loop.close()
        asyncio.set_event_loop(None)


def _mlflow_result(provider, monkeypatch, tmp_path):
    import pandas as pd
    from mlflow.models import EvaluationResult
    from mlflow.models.evaluation.artifacts import JsonEvaluationArtifact

    from tests.evaluation_records.sdk_batch_roundtrip import roundtrip

    result = EvaluationResult(metrics={"accuracy": 1.0}, artifacts={})
    value = {
        "metrics": result.metrics,
        "prediction_table": pd.DataFrame(
            [{"record_id": "a", "input": "q", "prediction": "yes", "target": "yes"}]
        ),
    }
    capture = serialize_results(provider, value)
    roundtrip(provider, capture, tmp_path=tmp_path / "artifact-roundtrip")
    load_content = JsonEvaluationArtifact._load_content_from_file

    def altered_artifact(self, path):
        content = load_content(self, path)
        content[0]["prediction"] = "changed after SDK save"
        return content

    # This must fail only after the actual SDK reload, proving the handoff
    # uses artifact bytes rather than the original in-memory prediction table.
    with monkeypatch.context() as patch:
        patch.setattr(
            JsonEvaluationArtifact, "_load_content_from_file", altered_artifact
        )
        with pytest.raises(AssertionError, match="SDK changed a field output"):
            roundtrip(provider, capture, tmp_path=tmp_path / "altered-artifact")
    return value


def _azure_result(tmp_path):
    from azure.ai.evaluation import evaluate

    def exact_match(*, response: str, ground_truth: str) -> dict[str, float]:
        return {"exact_match": float(response == ground_truth)}

    data = tmp_path / "data.jsonl"
    data.write_text(
        json.dumps(
            {
                "record_id": "a",
                "input": "q",
                "response": "yes",
                "ground_truth": "yes",
            }
        )
        + "\n"
    )
    return evaluate(
        data=data,
        evaluators={"exact_match": exact_match},
        output_path=tmp_path / "results.json",
        fail_on_evaluator_errors=True,
    )


def offline_sdk_result(provider, monkeypatch, tmp_path):
    """Check the selected SDK pin and disable network access before use."""
    _prepare_offline_sdk(provider, monkeypatch, tmp_path)
    if provider == "pydantic-evals":
        return _pydantic_result()
    if provider == "evidently":
        import pandas as pd
        from evidently import DataDefinition, Dataset
        from evidently.descriptors import ExactMatch

        return Dataset.from_pandas(
            pd.DataFrame(
                [{"record_id": "a", "input": "q", "output": "yes", "reference": "yes"}]
            ),
            data_definition=DataDefinition(),
            descriptors=[
                ExactMatch(columns=["output", "reference"], alias="exact_match")
            ],
        )
    if provider == "mlflow":
        return _mlflow_result(provider, monkeypatch, tmp_path)
    if provider == "garak":
        from garak.attempt import Attempt

        try:
            from garak.attempt import Message
        except ImportError:
            attempt = Attempt(prompt="q", status=2)
        else:
            attempt = Attempt(prompt=Message(text="q"), status=2)
        attempt.outputs = ["yes"]
        attempt.detector_results = {"native": [1.0]}
        return [attempt]
    if provider == "trulens":
        from trulens.core.schema.feedback import FeedbackResult
        from trulens.core.schema.record import Record

        record = Record(app_id="app", main_input="q", main_output="yes", calls=[])
        feedback = FeedbackResult(
            record_id=record.record_id, name="quality", result=1.0
        )
        return {"records": [record], "feedback_results": [feedback]}
    if provider == "azure-ai-evaluation":
        return _azure_result(tmp_path)
    from evals.record import Event

    return [
        Event(
            run_id="run",
            event_id=1,
            sample_id="a",
            type="sampling",
            data={"prompt": "q", "sampled": "yes"},
            created_by="offline",
            created_at="2026-09-20",
        )
    ]
