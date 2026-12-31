"""Schedule comparison is a read-only verification route."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from invarlock.cli.app import app
from invarlock.engine import workflows

RUNNER = CliRunner()


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    requirements = tmp_path / "requirements.json"
    requirements.write_text("{}")
    runs = {"serial": tmp_path / "one", "batch-16": tmp_path / "many = 16"}
    for path in runs.values():
        path.mkdir()
    args = ["verify", str(requirements)]
    for name, path in runs.items():
        args.extend(["--workflow-run", f"{name}={path}"])
    calls = []
    result = {
        "verified": True,
        "result": "qualified",
        "roles": {"baseline": {}, "subject": {}},
        "owner_decision": None,
    }

    def qualify(source, entries):
        calls.append((source, entries))
        return result

    monkeypatch.setattr(workflows, "qualify_schedules", qualify)
    return args, (requirements, runs), calls, result


@pytest.mark.parametrize(
    ("status", "code"), [("qualified", 0), ("changed", 1), ("insufficient_evidence", 1)]
)
def test_schedule_routing(inputs, status, code):
    args, expected, calls, result = inputs
    result["result"] = status
    response = RUNNER.invoke(app, [*args, "--json"])
    assert response.exit_code == code, response.output
    assert json.loads(response.stdout) == result
    assert calls == [expected]
    plain = RUNNER.invoke(app, args)
    assert plain.exit_code == code
    assert status.replace("_", " ") in plain.stdout.lower()
    assert "owner decision pending" in plain.stdout.lower()


@pytest.mark.parametrize(
    "extra",
    [
        ["--workflow-run", "serial=duplicate"],
        ["--workflow-run", "serial"],
        ["--workflow-run", "other="],
        ["--workflow-run", "=run"],
        ["--workflow-run", "bad/name=path"],
        ["--trust-profile", "unexpected.json"],
        ["--policy", "unexpected.json"],
        ["--expected-signer", "unexpected"],
        ["--max-bootstrap-draws", "102400000"],
        ["--allow-installed-scorers"],
        ["--html", "ignored.html"],
        ["--receipt", "ignored.json"],
        ["--insights", "ignored.json"],
        ["--unknown-option"],
        ["--workflow-run"],
    ],
)
def test_invalid_arguments_never_dispatch(inputs, extra):
    args, _, calls, _ = inputs
    response = RUNNER.invoke(app, [*args, "--json", *extra])
    assert response.exit_code == 4
    assert json.loads(response.stdout)["verified"] is False
    assert calls == []


def test_non_schedule_usage_keeps_the_normal_cli_error():
    response = RUNNER.invoke(app, ["verify", "--no-such-option"])
    assert response.exit_code == 2


@pytest.mark.parametrize("json_out", [True, False])
def test_schedule_parse_error_redacts_input_even_before_run_option(inputs, json_out):
    args, _, calls, _ = inputs
    response = RUNNER.invoke(
        app,
        [
            "verify",
            "--private-argument",
            f"--workflow-run={args[3]}",
            *(["--json"] if json_out else []),
        ],
    )
    assert response.exit_code == 4
    assert "private-argument" not in response.output
    assert args[3] not in response.output
    assert "--workflow-run" in response.stdout
    if json_out:
        assert json.loads(response.stdout)["verified"] is False
    assert calls == []


def test_missing_requirements_or_runs(inputs):
    args, _, calls, _ = inputs
    req = Path(args[1])
    excess = [item for i in range(31) for item in ("--workflow-run", f"k{i}=d")]
    for arguments in [
        args[:4],
        args[:2],
        [args[0], *args[2:]],
        [args[0], str(req.parent), *args[2:]],
        [*args, "--workflow-run"],
        [*args, *excess],
    ]:
        response = RUNNER.invoke(app, [*arguments, "--json"])
        assert response.exit_code == 4
        assert json.loads(response.stdout)["verified"] is False
    req.unlink()
    missing = RUNNER.invoke(app, [*args, "--json"])
    assert missing.exit_code == 4
    assert json.loads(missing.stdout)["verified"] is False
    assert calls == []


def test_engine_error_is_safe(inputs, monkeypatch):
    args, _, _, _ = inputs

    def failed(*args):
        raise ValueError("sensitive input\n\x1b[31m")

    monkeypatch.setattr(workflows, "qualify_schedules", failed)
    for options in [[], ["--json"]]:
        response = RUNNER.invoke(app, [*args, *options])
        assert response.exit_code == 4
        assert "sensitive" not in response.output
        if options:
            assert json.loads(response.stdout)["verified"] is False


@pytest.mark.parametrize(
    "changes",
    [
        {"verified": False},
        {"verified": 1},
        {"result": "other"},
        {"result": None},
        {"roles": None},
        {"owner_decision": "release"},
    ],
)
def test_untrusted_status_never_qualifies(inputs, changes):
    args, _, _, result = inputs
    result.update(changes)
    response = RUNNER.invoke(app, [*args, "--json"])
    assert response.exit_code == 4
    assert json.loads(response.stdout)["verified"] is False


def test_reject_real_malformed_requirements(tmp_path):
    requirements = tmp_path / "requirements.json"
    requirements.write_text('{"untrusted":"private input"}')
    response = RUNNER.invoke(
        app,
        [
            "verify",
            str(requirements),
            "--workflow-run=serial=run-1",
            "--workflow-run=batch=run-2",
            "--json",
        ],
    )
    assert response.exit_code == 4
    assert json.loads(response.stdout)["verified"] is False
    assert "private input" not in response.output
    assert str(tmp_path) not in response.output
