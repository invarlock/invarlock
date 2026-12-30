"""Human guidance must leave automation and the original evidence intact."""

import json
import shlex

import pytest
from typer.testing import CliRunner

from invarlock.cli.app import app

runner = CliRunner()


@pytest.mark.parametrize("width", [48, 80, 120])
def test_help_starts_with_local_path_and_keeps_whole_flags(width, monkeypatch):
    monkeypatch.setenv("COLUMNS", str(width))
    for args in ([], ["evaluate"]):
        result = runner.invoke(app, [*args, "--help"], terminal_width=width)
        assert result.exit_code == 0
        assert "evaluate --init demo" in "\n".join(result.stdout.splitlines()[:15])
        if not args:
            commands = result.stdout.partition("\nCommands\n")[2]
            assert (
                commands.index("  evaluate")
                < commands.index("  verify")
                < commands.index("  report")
            )
    assert "--allow-installed-scorers" in result.stdout
    assert "INVARLOCK_ALLOW_INSTALLED_SCORERS" in result.stdout
    assert "--request-root" not in result.stdout
    assert "…" not in result.stdout
    for cmd in ("verify", "report"):
        text = runner.invoke(app, [cmd, "--help"], terminal_width=width).stdout
        assert "…" not in text and "--json" in text
        assert "\nArguments\n  EVIDENCE" in text
        if cmd == "verify":
            assert "llama_cpp" in text and "vllm_offline" in text
        if cmd == "report":
            assert "--compare-with" in text


def test_setup_prints_runnable_commands_and_recovery_without_overwriting(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    name = "trial 'a' $HOME"
    init = runner.invoke(app, ["evaluate", "--init", name])
    assert init.exit_code == 0
    commands = [
        shlex.split(s) for s in init.stdout.splitlines() if s.startswith("invarlock ")
    ]
    assert commands[0] == [
        "invarlock",
        "evaluate",
        name + "/request.yaml",
        "--unsigned",
    ]
    created = runner.invoke(app, commands[0][1:])
    assert created.exit_code == 0 and "invarlock report" in created.stdout
    manifest = tmp_path / name / "artifacts/evidence/manifest.json"
    before = manifest.read_bytes()
    again = runner.invoke(app, commands[0][1:])
    assert again.exit_code == 2 and "--output" in again.stdout
    assert manifest.read_bytes() == before
    report = runner.invoke(app, commands[1][1:])
    assert report.exit_code == 0 and "Unsigned local evidence" in report.stdout
    failed = runner.invoke(app, commands[1][1:])
    assert failed.exit_code != 0 and "new" in failed.stdout.lower()
    assert manifest.read_bytes() == before


def test_guidance_respects_authentication_and_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert "--init" in runner.invoke(app, ["evaluate"]).stdout
    assert runner.invoke(app, ["evaluate", "--init", "demo"]).exit_code == 0
    for suffix in ([], ["--json"]):
        result = runner.invoke(
            app, ["evaluate", "demo/request.yaml", "--preflight", *suffix]
        )
        assert result.exit_code == 2
        if suffix:
            assert (
                not json.loads(result.stdout)["ok"] and "Next step" not in result.stdout
            )
        else:
            assert "--signing-key" in result.stdout and "--unsigned" in result.stdout
    native = runner.invoke(
        app, ["evaluate", "--init", "judge", "--example", "native-judge"]
    )
    assert "README.md" in native.stdout and "--unsigned" not in native.stdout


def test_native_import_preflight_requires_signing_without_unsigned_hint(
    tmp_path, monkeypatch
):
    from tests._support_native import _materialize_request

    monkeypatch.delenv("INVARLOCK_SIGNING_KEY", raising=False)
    request = _materialize_request(tmp_path)["request"]
    result = runner.invoke(app, ["evaluate", str(request), "--preflight"])

    assert result.exit_code == 2, result.output
    assert "--signing-key" in result.stdout
    assert "--unsigned" not in result.stdout
    assert not (tmp_path / "artifacts/evidence").exists()


def test_empty_invocation_shows_the_same_offline_path():
    bare = runner.invoke(app, [])
    assert bare.exit_code == 2
    assert "invarlock evaluate --init demo" in bare.output
    assert "invarlock report demo/artifacts/evidence" in bare.output


def test_inert_paths_and_recovery_avoid_suggesting_overwrite(tmp_path, monkeypatch):
    from io import StringIO
    from pathlib import Path

    from rich.console import Console

    from invarlock.cli.guidance import show_command

    stream = StringIO()
    console = Console(file=stream)
    show_command(console, "report", Path("-demo"))
    show_command(console, "report", Path("path\nFAKE"))
    assert stream.getvalue().splitlines() == [
        "invarlock report ./-demo",
        "Use invarlock report --help for the required paths.",
    ]
    monkeypatch.chdir(tmp_path)
    init = ["evaluate", "--init", "demo"]
    assert runner.invoke(app, init).exit_code == 0
    assert "Choose a new destination" in runner.invoke(app, init).stdout
    assert "manifest.json" in runner.invoke(app, ["report", "demo"]).stdout
    assert (
        runner.invoke(app, ["evaluate", "demo/request.yaml", "--unsigned"]).exit_code
        == 0
    )
    untrusted = runner.invoke(app, ["verify", "demo/artifacts/evidence"])
    assert untrusted.exit_code == 2 and "--trust-profile" not in untrusted.stdout
    assert "invarlock report demo/artifacts/evidence" in untrusted.stdout
    assert "Unsigned local evidence cannot be verified" in untrusted.stdout
