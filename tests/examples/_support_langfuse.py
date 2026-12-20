"""Offline Langfuse SDK and experiment inputs."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os

import pytest


@pytest.fixture
def sdk(monkeypatch):
    required = os.environ.get("INVARLOCK_REQUIRE_LANGFUSE_SDK") == "1"
    try:
        version = importlib.metadata.version("langfuse")
    except importlib.metadata.PackageNotFoundError:
        version = None
    if version != "4.14.1":
        if required:
            pytest.fail("required Langfuse 4.14.1 SDK is not installed")
        pytest.skip("optional Langfuse 4.14.1 SDK is not installed")
    import httpx
    from langfuse import Evaluation, Langfuse

    def forbidden(*args, **kwargs):
        pytest.fail("offline Langfuse capture attempted HTTP")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbidden)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", forbidden)
    client = Langfuse(
        public_key="offline-public", secret_key="offline-secret", tracing_enabled=False
    )
    return client, Evaluation


def experiment(sdk, *, fail=False, output="Paris"):
    client, Evaluation = sdk

    def task(*, item, **_):
        if fail and item["metadata"]["invarlock_id"] == "two":
            raise RuntimeError("deliberate synthetic task failure")
        return output

    return client.run_experiment(
        name="synthetic-offline-sdk-journey",
        data=[
            {
                "input": "Capital of France?",
                "expected_output": "Paris",
                "metadata": {"invarlock_id": identity},
            }
            for identity in ("one", "two")
        ],
        task=task,
        evaluators=[
            lambda *, output, expected_output, **_: Evaluation(
                name="exact_match", value=output == expected_output, data_type="BOOLEAN"
            )
        ],
        max_concurrency=1,
    )
