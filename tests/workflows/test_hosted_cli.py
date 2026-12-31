"""Keep hosted call permits confined to one explicit deployment stage."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from click import unstyle
from typer.testing import CliRunner

from invarlock.cli import app, session_review

_PERMIT = ["--workflow-service", "permit.json"]
_TRUST = ["--workflow-trust", "trust.json"]
_EVALUATE = ["evaluate", "plan.json", "--signing-key", "key.pem"]


@pytest.mark.parametrize(
    "selection",
    [
        [],
        *[
            ["--workflow-stage", stage]
            for stage in (
                "all",
                "storage",
                "checks",
                "judge",
                "mask",
                "assess",
                "publish",
            )
        ],
        ["--preflight"],
        ["--workflow-stage", "subject", "--preflight"],
        ["--workflow-stage", "subject", "--workflow-stage=baseline"],
        ["--workflow-stage", "subject", "--workflow-service=other.json"],
    ],
)
def test_permit_requires_one_collection_stage(monkeypatch, selection):
    collect = Mock()
    monkeypatch.setattr(session_review, "collect", collect)
    result = CliRunner().invoke(
        app, [*_EVALUATE, *_TRUST, *_PERMIT, *selection, "--json"]
    )
    assert result.exit_code == 2, result.output
    failure = json.loads(result.output)
    assert failure["verified"] is False and "--workflow-service" in failure["error"]
    collect.assert_not_called()


@pytest.mark.parametrize(
    ("args", "defaults"),
    [
        ([*_TRUST, *_PERMIT], {"workflow_stage": ["baseline"]}),
        (
            [*_TRUST, "--workflow-stage", "subject"],
            {"workflow_service": ["permit.json"]},
        ),
        ([*_PERMIT, "--workflow-stage", "subject"], {"workflow_trust": "trust.json"}),
    ],
)
def test_collection_authorization_cannot_come_from_defaults(
    monkeypatch, args, defaults
):
    collect = Mock()
    monkeypatch.setattr(session_review, "collect", collect)
    result = CliRunner().invoke(
        app, [*_EVALUATE, *args, "--json"], default_map={"evaluate": defaults}
    )
    assert result.exit_code == 2, result.output
    assert "--workflow-service" in json.loads(result.output)["error"]
    collect.assert_not_called()


@pytest.mark.parametrize("extra", [[], ["--workflow-stage", "baseline"]])
def test_permit_alone_cannot_enter_legacy_evaluation(extra):
    result = CliRunner().invoke(app, [*_EVALUATE, *_PERMIT, *extra])
    assert result.exit_code == 2
    assert "independent trust file required" in result.output


def test_permit_cannot_authorize_setup(tmp_path):
    target = tmp_path / "demo"
    result = CliRunner().invoke(app, ["evaluate", "--init", str(target), *_PERMIT])
    assert result.exit_code == 2 and not target.exists()
    assert "unsupported option" in result.output


@pytest.mark.parametrize("command", ["verify", "report"])
def test_permit_is_not_a_recipient_option(command, tmp_path):
    result = CliRunner().invoke(app, [command, str(tmp_path), *_PERMIT])
    assert result.exit_code == 2
    message = unstyle(result.output)
    assert "No such option" in message and "--workflow-service" in message


@pytest.mark.parametrize("side", ["baseline", "subject"])
@pytest.mark.parametrize("permit", [True, False])
def test_deployment_routes_optional_permit_as_a_path(monkeypatch, side, permit):
    collect = Mock(return_value={"complete": True})
    monkeypatch.setattr(session_review, "collect", collect)
    args = [*_EVALUATE, *_TRUST, "--workflow-stage", side, "--max-batches", "1"]
    if permit:
        args.extend(_PERMIT)
    result = CliRunner().invoke(app, [*args, "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"complete": True}
    collect.assert_called_once()
    assert collect.call_args.args == (
        Path("plan.json"),
        Path("trust.json"),
        Path("key.pem"),
        Path("journal"),
        side,
    )
    assert collect.call_args.kwargs["max_batches"] == 1
    if permit:
        assert collect.call_args.kwargs["service"] == Path("permit.json")
    else:
        assert "service" not in collect.call_args.kwargs
