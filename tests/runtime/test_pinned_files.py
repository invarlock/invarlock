"""Both native providers bind the opened file and its named entry."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from invarlock.runtime_providers import _tensorrt_llm_execution, llama_cpp_session

pytestmark = pytest.mark.skipif(
    os.name != "posix" or not hasattr(os, "O_NOFOLLOW"),
    reason="secure file pinning requires POSIX nofollow support",
)


@pytest.mark.parametrize(
    "provider,error,label",
    [
        (
            llama_cpp_session,
            llama_cpp_session.LlamaCppExecutionError,
            "llama.cpp binary",
        ),
        (
            _tensorrt_llm_execution,
            _tensorrt_llm_execution.TensorRTLLMExecutionError,
            "TensorRT-LLM runner",
        ),
    ],
)
def test_provider_pin_preserves_identity_and_error_type(
    tmp_path: Path, provider, error, label
):
    source = tmp_path.resolve() / "runtime"
    payload = b"same content"
    source.write_bytes(payload)
    source.chmod(0o600)
    expected = hashlib.sha256(payload).hexdigest()
    with pytest.raises(error) as caught:
        provider._PinnedFile.open(
            source, expected_sha256=expected, require_executable=True
        )
    assert str(caught.value) == f"pinned {label} is not executable"

    source.chmod(0o700)
    pinned = provider._PinnedFile.open(
        source, expected_sha256=expected, require_executable=True
    )
    try:
        pinned.recheck()
        replacement = source.with_name("replacement")
        replacement.write_bytes(payload)
        replacement.chmod(0o700)
        replacement.replace(source)
        with pytest.raises(error, match="identity changed"):
            pinned.recheck()
    finally:
        pinned.close()
    pinned.close()
    for descriptor in (pinned.descriptor, pinned.parent_descriptor):
        with pytest.raises(OSError):
            os.fstat(descriptor)
    with pytest.raises(error, match="is closed"):
        pinned.recheck()
