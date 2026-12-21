from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from examples.integrations import local_registry

ROOT = Path(__file__).resolve().parents[2]


def test_flat_script_entrypoints_resolve_their_sibling_helpers(tmp_path: Path) -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        (
            str(ROOT / "src"),
            str(ROOT / "examples/integrations"),
        )
    )
    registry = subprocess.run(
        [
            sys.executable,
            "-c",
            "import local_registry; print(local_registry.REGISTRY_IMAGE)",
        ],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert registry.returncode == 0, registry.stderr
    assert registry.stdout.strip() == local_registry.REGISTRY_IMAGE

    runner = subprocess.run(
        [sys.executable, str(ROOT / "examples/integrations/run.py"), "--help"],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert runner.returncode == 0, runner.stderr
    assert "--runtime-image-digest" in runner.stdout


def _help(script: Path, cwd: Path, *args: str) -> str:
    result = subprocess.run(
        [sys.executable, str(script), *args, "--help"],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize(
    "evaluator",
    ("inspect-ai", "openai-evals", "lm-evaluation-harness"),
)
def test_launchers_resolve_the_checkout_from_another_directory(
    tmp_path: Path, evaluator: str
) -> None:
    script = ROOT / "examples/integrations" / evaluator / "launch.py"
    assert "--corpus-profile" in _help(script, tmp_path)


def test_harness_entrypoints_in_the_checkout_and_worker_image(tmp_path: Path) -> None:
    integrations = ROOT / "examples/integrations"
    script = integrations / "lm-evaluation-harness/example.py"
    assert "--workspace" in _help(script, tmp_path, "complete")

    # The image puts the worker's dependencies beside the renamed script.
    image = tmp_path / "opt/invarlock/examples"
    image.mkdir(parents=True)
    worker = image / "lm-evaluation-harness-example.py"
    shutil.copyfile(script, worker)
    for name in ("bounded_command", "launch", "local_registry", "trust_material"):
        shutil.copyfile(integrations / f"{name}.py", image / f"{name}.py")
    shutil.copytree(
        integrations / "evaluator_transaction",
        image / "evaluator_transaction",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    assert "--role" in _help(worker, tmp_path, "worker")


@pytest.mark.parametrize("entrypoint", ("run.py", "showcase.py"))
def test_tensorrt_entrypoints_start_as_direct_scripts(entrypoint: str) -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        (
            str(ROOT / "src"),
            str(ROOT),
        )
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples/integrations/tensorrt-llm" / entrypoint),
            "--help",
        ],
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
