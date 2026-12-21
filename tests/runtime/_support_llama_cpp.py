"""Local llama.cpp command and runtime inputs."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from invarlock.core.runtime_provider import (
    ModelRuntimeSpec,
    RuntimeExecutionContext,
    artifact_identity_sha256,
)
from invarlock.runtime_providers import llama_cpp
from invarlock.runtime_providers.gguf_identity import read_gguf_artifact_identity
from invarlock.runtime_providers.llama_cpp import LlamaCppRuntimeBindings
from tests.runtime._support import _gguf_fixture

_IMAGE_DIGEST = "sha256:" + "a" * 64
_BACKEND_VERSION = "version: 4242 (test) built with TestCompiler for TestOS"


def _authenticated_test_cpu() -> llama_cpp.RuntimeDeviceFacts:
    canonical_identity = {
        "fields": {"model name": ["observed test CPU"]},
        "machine": "test-machine",
    }
    identity_sha256 = hashlib.sha256(
        json.dumps(
            canonical_identity,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return llama_cpp.RuntimeDeviceFacts(
        device_kind="cpu",
        device_name=(
            f"observed test CPU [test-machine; cpu_identity_sha256={identity_sha256}]"
        ),
    )


def _configure_llama_cpp_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INVARLOCK_CONTAINER_EXECUTION", "1")
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_DIGEST", _IMAGE_DIGEST)
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE", "invarlock-runtime@" + _IMAGE_DIGEST)
    monkeypatch.setattr(llama_cpp, "strict_container_boundary_present", lambda: True)
    monkeypatch.setattr(llama_cpp, "_require_isolated_network_namespace", lambda: None)
    monkeypatch.setattr(llama_cpp, "_observe_linux_cpu", _authenticated_test_cpu)


def _write_fake_llama_completion(path: Path) -> None:
    path.write_text(
        f"""#!{sys.executable}
import json
import os
import sys
import time

if "--version" in sys.argv:
    print("version: 4242 (test)")
    print("built with TestCompiler for TestOS")
    raise SystemExit(0)

prompt = sys.stdin.read()

def write_output(payload, *, framed=True):
    os.write(1, payload)
    if framed:
        os.write(1, b"\\n\\n")

if prompt == "__sleep__":
    time.sleep(30)
elif prompt == "__flood__":
    os.write(1, b"x" * (2 * 1024 * 1024))
elif prompt == "__stderr__":
    os.write(2, b"unexpected diagnostic")
elif prompt == "__fail__":
    raise SystemExit(7)
elif prompt == "__invalid_utf8__":
    write_output(b"\\xff")
elif prompt == "__bad_framing__":
    write_output(b"bad", framed=False)
elif prompt == "__eog_marker__":
    write_output(b"visible [end of text]\\n")
elif prompt == "__argv__":
    write_output(json.dumps(sys.argv[1:], separators=(",", ":")).encode("utf-8"))
elif prompt == "__env__":
    write_output(json.dumps(dict(os.environ), sort_keys=True, separators=(",", ":")).encode("utf-8"))
else:
    write_output(("OUT:" + prompt).encode("utf-8"))
""",
        encoding="utf-8",
    )
    path.chmod(0o700)


def _runtime_inputs(
    tmp_path: Path,
) -> tuple[
    ModelRuntimeSpec,
    LlamaCppRuntimeBindings,
    RuntimeExecutionContext,
]:
    model_path = tmp_path / "private-model-name.gguf"
    model_path.write_bytes(_gguf_fixture())
    executable_path = tmp_path / "private-llama-completion"
    _write_fake_llama_completion(executable_path)
    source_archive_path = tmp_path / "private-llama-cpp-source.tar"
    source_archive_path.write_bytes(b"llama.cpp-source-commit-4242")
    identity = read_gguf_artifact_identity(model_path)
    executable_sha256 = hashlib.sha256(executable_path.read_bytes()).hexdigest()
    source_sha256 = hashlib.sha256(source_archive_path.read_bytes()).hexdigest()
    spec = ModelRuntimeSpec(
        provider_name="llama_cpp",
        model_id=identity.artifact_name,
        settings={
            "artifact_sha256": identity.sha256,
            "artifact_byte_length": identity.byte_length,
            "gguf_metadata_sha256": identity.gguf_metadata_sha256,
            "tensor_inventory_sha256": identity.tensor_inventory_sha256,
            "tokenizer_metadata_sha256": identity.tokenizer_metadata_sha256,
            "backend_binary_sha256": executable_sha256,
            "backend_source_sha256": source_sha256,
            "backend_version": _BACKEND_VERSION,
            "seed": 7,
            "context_length": 256,
            "batch_size": 32,
            "cpu_threads": 4,
            "max_output_tokens": 16,
            "prompt_batch_size": 32,
            "prompt_microbatch_size": 16,
            "timeout_seconds": 1,
        },
    )
    bindings = LlamaCppRuntimeBindings(
        gguf_path=model_path,
        executable_path=executable_path,
        source_archive_path=source_archive_path,
    )
    context = RuntimeExecutionContext(
        strict=True,
        allow_network=False,
        container_image_digest=_IMAGE_DIGEST,
        device_kind="cpu",
        artifact_identity_sha256=artifact_identity_sha256(identity),
        provider_state=bindings,
    )
    return spec, bindings, context
