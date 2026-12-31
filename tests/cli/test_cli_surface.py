from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
from rich.console import Console
from typer.core import TyperArgument, TyperCommand, TyperGroup, TyperOption
from typer.main import get_command
from typer.testing import CliRunner

from invarlock.cli.app import app

RUNNER = CliRunner()
ROOT_COMMAND = cast(TyperGroup, get_command(app))


def _command(name: str) -> TyperCommand:
    return cast(TyperCommand, ROOT_COMMAND.commands[name])


def _arguments(name: str) -> set[str]:
    return {
        param.name
        for param in _command(name).params
        if isinstance(param, TyperArgument) and param.name is not None
    }


def _options(name: str) -> set[str]:
    return {
        option
        for param in _command(name).params
        if isinstance(param, TyperOption)
        for option in param.opts
        if option.startswith("--")
    }


def _command_imports(*args: str, expected: int = 0) -> set[str]:
    # Run in a fresh process so previous commands cannot mask eager imports.
    script = """
import sys
from invarlock.cli import app
status = app(standalone_mode=False)
print(*sys.modules, file=sys.stderr)
raise SystemExit(status)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, *args],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == expected, result.stderr
    assert result.stdout
    return set(result.stderr.split())


def test_help_and_version_skip_comparison_and_output_modules() -> None:
    for flag in ("--help", "--version"):
        imported = _command_imports(flag)
        assert "invarlock.cli.evaluation_output" not in imported
        assert "invarlock.core.scoring" not in imported
        assert "invarlock.evaluation_comparison.capacity" not in imported
        assert "invarlock.evidence_pack_contract" not in imported
        assert "invarlock.report_presentation" not in imported


def test_workflow_preflight_skips_terminal_and_html_renderers(tmp_path: Path) -> None:
    from examples.workflow_review.generate import generate

    plan, trust, key = generate(tmp_path, selection=["intake"])
    key.unlink()
    imported = _command_imports(
        "evaluate", str(plan), "--workflow-trust", str(trust), "--preflight", "--json"
    )
    assert "invarlock._report.html" not in imported
    assert "rich.console" not in imported
    assert "invarlock.judge_measurements.statistics" in imported
    assert "invarlock.judge_measurements.collector" not in imported
    assert "invarlock.judge_measurements.runner" not in imported
    assert "invarlock.judge_measurements.openai_compatible" not in imported
    assert "invarlock.judge_measurements.runtime_provider" not in imported


def test_workflow_schedules_skip_unrelated_engine_imports(tmp_path: Path) -> None:
    requirements = tmp_path / "requirements.json"
    requirements.write_text("{}")
    imported = _command_imports(
        "verify",
        str(requirements),
        "--workflow-run",
        "one=one",
        "--workflow-run",
        "two=two",
        "--json",
        expected=4,
    )
    assert "invarlock.workflows.qualification" in imported
    assert "invarlock.engine" not in imported


def test_judge_exports_remain_available_after_workflow_import() -> None:
    from invarlock import judge_measurements as judge
    from invarlock import workflows

    assert callable(workflows.preflight)
    assert set(judge.__all__) <= set(dir(judge))
    for name in judge.__all__:
        assert getattr(judge, name) is not None
    from invarlock.judge_measurements import collector, runner

    assert judge.CollectionOptions is collector.CollectionOptions
    assert judge.collect is runner.collect
    assert not hasattr(judge, "unknown_collector")


def test_keygen_and_native_setup_skip_captured_examples(tmp_path: Path) -> None:
    for options in (
        ("--keygen", str(tmp_path / "keys")),
        ("--init", str(tmp_path / "native"), "--example", "native-judge"),
    ):
        imported = _command_imports("evaluate", *options, "--json")
        assert "invarlock.cli.evaluation_output" not in imported
        assert "invarlock.evaluation_records.templates" not in imported
        assert "invarlock.evaluation_records.cases" not in imported


def test_captured_report_skips_engine_and_judge_collection() -> None:
    evidence = (
        Path(__file__).resolve().parents[2]
        / "examples/captured-results/references/harness-likelihood/evidence"
    )
    imported = _command_imports("report", str(evidence))
    assert "invarlock.engine" not in imported
    assert "invarlock.judge_measurements" not in imported


def test_bootstrap_defaults_match_the_comparison_budget() -> None:
    from invarlock.evaluation_comparison.capacity import DEFAULT_MAX_BOOTSTRAP_DRAWS

    for command in ("evaluate", "verify"):
        option = next(
            param
            for param in _command(command).params
            if param.name == "max_bootstrap_draws"
        )
        assert option.default == DEFAULT_MAX_BOOTSTRAP_DRAWS == 102_400_000


@pytest.mark.parametrize("name", ["evaluate", "verify"])
def test_workflow_parser_context(name: str, tmp_path: Path) -> None:
    command = _command(name)
    source = tmp_path / "request.json"
    source.write_text("{}", encoding="utf-8")
    args = [str(source), "--json"]
    with pytest.raises(TypeError, match="parser context"):
        command.parse_args(object(), args)
    # The parser may come from Click or from Typer's bundled implementation.
    with command.context_class(command) as ctx:
        assert command.parse_args(ctx, args) == []
        assert ctx.params["json_out"] is True


def test_core_help_renders() -> None:
    for args in ((), ("evaluate",), ("verify",), ("report",)):
        result = RUNNER.invoke(app, [*args, "--help"])
        assert result.exit_code == 0, result.output


def test_root_exposes_only_the_public_evaluation_journeys() -> None:
    assert set(ROOT_COMMAND.commands) == {"evaluate", "verify", "report"}


def test_evaluate_accepts_one_request_instead_of_model_flag_sprawl() -> None:
    options = _options("evaluate")

    assert _arguments("evaluate") == {"request"}
    assert "--baseline" not in options
    assert "--subject" not in options
    assert "--edit-config" not in options
    assert "--clean-selection" not in options
    assert "--allow-network" not in options
    assert "--allow-remote-code" not in options
    assert "--allow-installed-scorers" in options
    assert "--preflight" in options


def test_evaluate_setup_actions_are_request_free_and_machine_readable(
    tmp_path,
) -> None:
    options = _options("evaluate")
    assert {
        "--init",
        "--example",
        "--keygen",
        "--freeze-cases",
        "--case-set-output",
    } <= options

    initialized = RUNNER.invoke(
        app, ["evaluate", "--init", str(tmp_path / "example"), "--json"]
    )
    assert initialized.exit_code == 0, initialized.output
    init_result = json.loads(initialized.stdout)
    assert init_result["format_version"] == "invarlock/evaluation-setup-v1"
    assert init_result["action"] == "init"
    assert init_result["details"] == {
        "directory": str(tmp_path / "example"),
        "request": str(tmp_path / "example/request.yaml"),
        "example": "review",
    }
    assert (tmp_path / "example/request.yaml").is_file()
    subject = json.loads((tmp_path / "example/inputs/subject.json").read_text())
    assert len(subject["records"]) == 80
    text_root = tmp_path / "text"
    text_setup = RUNNER.invoke(app, ["evaluate", "--init", str(text_root)])
    assert text_setup.exit_code == 0, text_setup.output

    def contents(root):
        return {
            f.relative_to(root): f.read_bytes() for f in root.rglob("*") if f.is_file()
        }

    assert contents(text_root) == contents(tmp_path / "example")

    keygen = RUNNER.invoke(
        app, ["evaluate", "--keygen", str(tmp_path / "keys"), "--json"]
    )
    assert keygen.exit_code == 0, keygen.output
    assert (tmp_path / "keys/private.pem").is_file()
    assert (tmp_path / "keys/public.pem").is_file()


def test_keygen_text_reports_only_key_paths_and_the_public_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from cryptography.hazmat.primitives.serialization import load_pem_public_key

    from invarlock.evidence_pack_integrity import public_key_fingerprint

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        importlib.import_module("invarlock.cli.app"),
        "_console",
        lambda: Console(width=120, markup=False, highlight=False),
    )
    result = RUNNER.invoke(app, ["evaluate", "--keygen", "keys"])
    assert result.exit_code == 0, result.output
    key = load_pem_public_key(Path("keys/public.pem").read_bytes())
    assert isinstance(key, Ed25519PublicKey)
    assert result.stdout.splitlines() == [
        "private_key: keys/private.pem",
        "public_key: keys/public.pem",
        f"public_key_fingerprint: {public_key_fingerprint(key)}",
    ]


def test_evaluate_setup_rejects_request_and_conflicting_options(tmp_path) -> None:
    request = tmp_path / "request.yaml"
    request.write_text("not used", encoding="utf-8")
    result = RUNNER.invoke(
        app,
        ["evaluate", str(request), "--keygen", str(tmp_path / "keys"), "--json"],
    )
    assert result.exit_code == 2
    payload = json.loads(result.stdout)
    assert payload == {
        "action": None,
        "details": None,
        "errors": ["setup actions do not accept a positional request"],
        "format_version": "invarlock/evaluation-setup-v1",
        "ok": False,
    }
    assert not (tmp_path / "keys").exists()


def test_verify_uses_the_bundle_and_independent_trust_anchors() -> None:
    options = _options("verify")

    assert _arguments("verify") == {"evidence"}
    assert "--policy" in options
    assert "--expected-baseline-runtime" in options
    assert "--expected-subject-runtime" in options
    assert "--expected-baseline-artifact" in options
    assert "--expected-subject-artifact" in options
    assert "--expected-schedule" in options
    assert "--expected-signer" in options
    assert "--receipt" in options
    assert "--verifier-signing-key" in options
    assert "--verifier-identity" in options
    assert "--allow-installed-scorers" in options
    assert "--trust-profile" in options
    assert "--baseline" not in options


def test_report_renders_directly_from_the_bundle() -> None:
    options = _options("report")

    assert _arguments("report") == {"evidence"}
    assert "--html" in options
    assert "--case-id" in options
    assert "--run" not in options
