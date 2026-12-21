"""Trust mode selection across the integration commands."""

from __future__ import annotations

from importlib import import_module
from itertools import combinations
from pathlib import Path

import pytest

from examples.integrations import (
    gguf_deployment,
    gguf_llama_cpp,
    hf_vision_text,
    launch,
    run,
)

_PATH_FLAGS = ("--evidence-signing-key", "--verifier-signing-key", "--trust-root")
_PATHS = "--evidence-signing-key, --verifier-signing-key, and --trust-root"
_PARTIAL = f"{_PATHS} must be supplied together"
_HINT = "use --ephemeral-trust-root only for a disposable non-acceptance demo"
_REQUIRED = f"caller-owned {_PATHS} are required; {_HINT}"
_MIXED = "--ephemeral-trust-root cannot be combined with caller-owned trust"
_DEPLOYMENT_REQUIRED = (
    f"caller-owned evidence/verifier keys and trust root are required; {_HINT}"
)
_DEPLOYMENT_MIXED = "external trust material cannot use ephemeral mode"


@pytest.mark.parametrize(
    ("supplied", "ephemeral", "error", "deployment_error"),
    [
        (0, False, _REQUIRED, _DEPLOYMENT_REQUIRED),
        (0, True, None, None),
        (1, False, _PARTIAL, _PARTIAL),
        (1, True, _PARTIAL, _PARTIAL),
        (2, False, _PARTIAL, _PARTIAL),
        (2, True, _PARTIAL, _PARTIAL),
        (3, False, None, None),
        (3, True, _MIXED, _DEPLOYMENT_MIXED),
    ],
)
def test_trust_options_before_runtime_setup(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    supplied: int,
    ephemeral: bool,
    error: str | None,
    deployment_error: str | None,
) -> None:
    # Valid combinations reach the next local input check before any model work.
    workspace = ["--workspace", str(tmp_path)]
    existing = f"workspace already exists: {tmp_path}"
    digest = "sha256:" + "a" * 64
    direct = [*workspace, "--runtime-image-digest", digest]
    tensorrt = import_module("examples.integrations.tensorrt-llm.run")
    prepared = [
        "--container-engine",
        "docker",
        "--runtime-image",
        digest,
        "--resource-root",
        str(tmp_path),
        "--baseline-locator",
        "baseline",
        "--subject-locator",
        "subject",
        "--baseline-device",
        "cpu",
    ]
    for selected in combinations(_PATH_FLAGS, supplied):
        options = [part for flag in selected for part in (flag, flag[2:])]
        if ephemeral:
            options.append("--ephemeral-trust-root")
        for main, args in (
            (run.main, ["hf-transformers", *direct]),
            (hf_vision_text.main, direct),
        ):
            with pytest.raises(SystemExit) as caught:
                main([*args, *options])
            assert caught.value.code == (
                error or "full execution requires --runtime-image"
            )
            assert capsys.readouterr() == ("", "")

        for main, args, expected in (
            (launch.main, ["hf-transformers", *workspace], error or existing),
            (gguf_llama_cpp.main, workspace, error or existing),
            (gguf_deployment.main, workspace, deployment_error or existing),
            (
                tensorrt.main,
                prepared,
                error or "devices must use cuda:<nonnegative-index>",
            ),
        ):
            assert main([*args, *options]) == 2
            assert capsys.readouterr() == ("", f"FAIL {expected}\n")
