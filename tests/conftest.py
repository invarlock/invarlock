from __future__ import annotations

import pytest

_VALID_TEST_IMAGE_DIGEST = "sha256:" + ("a" * 64)


def pytest_make_parametrize_id(val: object, argname: str) -> str | None:
    """Keep large payloads out of worker messages, inventories and JUnit reports."""
    if isinstance(val, (bytes, str)) and len(val) >= 64 * 1024:
        unit = "bytes" if isinstance(val, bytes) else "chars"
        return f"{argname}-{len(val)}-{unit}"
    return None


@pytest.fixture(autouse=True)
def isolate_job_summary(monkeypatch):
    """Do not publish test fixture decisions to the test runner's own summary."""
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


@pytest.fixture
def allow_host_execution_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("INVARLOCK_ALLOW_HOST_EXECUTION", "1")
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_DIGEST", _VALID_TEST_IMAGE_DIGEST)
    yield
