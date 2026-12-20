"""Captured results, wheel transport and Harness handoffs."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from invarlock.cli.app import app

ROOT = Path(__file__).resolve().parents[2]
WHEEL_SCRIPT = ROOT / "examples/captured-results/wheel_smoke.py"


def _real_cli_transport(monkeypatch, module, *, fault=None):
    """Replace only process launching; execute each command against the real CLI."""
    runner = CliRunner()
    calls, roots = [], []
    executable = "/candidate/bin/invarlock"
    monkeypatch.setattr(sys, "argv", [str(WHEEL_SCRIPT), "--cli", executable])
    monkeypatch.setattr(module.shutil, "which", lambda name: name)
    monkeypatch.setenv("PYTHONPATH", "/untrusted/checkout")
    monkeypatch.setenv("INVARLOCK_SIGNING_KEY", "/untrusted/private.pem")

    real_run = subprocess.run

    def run(command, *, cwd, env, capture_output, text, check):
        if command[0] == "/bin/sh":
            # Source-level harness: execute the guide with a real shell and CLI.
            # The maintained wheel consumer separately proves installed imports.
            commands = cwd.parent / "test-commands"
            commands.mkdir(exist_ok=True)
            shim = commands / "invarlock"
            shim.write_text(
                f"#!{sys.executable}\nimport sys\n"
                f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
                "from invarlock.cli.app import app\napp()\n"
            )
            shim.chmod(0o700)
            shell_env = dict(env)
            shell_env["PATH"] = str(commands) + os.pathsep + env["PATH"]
            return real_run(
                command,
                cwd=cwd,
                env=shell_env,
                capture_output=capture_output,
                text=text,
                check=check,
            )
        assert command[0] == executable
        assert capture_output is True and text is True
        assert "PYTHONPATH" not in env and "INVARLOCK_SIGNING_KEY" not in env
        assert env["PYTHONSAFEPATH"] == "1"
        assert not cwd.is_relative_to(ROOT)
        roots.append(cwd)
        with monkeypatch.context() as process:
            process.chdir(cwd)
            process.delenv("PYTHONPATH", raising=False)
            process.delenv("INVARLOCK_SIGNING_KEY", raising=False)
            result = runner.invoke(app, command[1:], env=env)
        completed = subprocess.CompletedProcess(
            command, result.exit_code, result.stdout, result.stderr
        )
        calls.append(completed)
        if fault is not None:
            fault(completed, cwd)
        if check:
            completed.check_returncode()
        return completed

    monkeypatch.setattr(module.subprocess, "run", run)
    return calls, roots


LIKELIHOOD_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "examples/captured-results/harness_likelihood_handoff.py"
)


@pytest.fixture
def helper():
    spec = importlib.util.spec_from_file_location("harness_handoff", LIKELIHOOD_SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODEL_SCRIPT = ROOT / "examples/captured-results/harness_model_handoff.py"


def module(path=MODEL_SCRIPT):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value
