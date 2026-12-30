"""Ambiguous hosted arguments must fail before starting a collection."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from invarlock.cli import app, session_review

_STAGE = [
    "evaluate",
    "--workflow-trust=trust.json",
    "--signing-key",
    "key.pem",
    "--workflow-stage",
    "subject",
]
_PERMIT = "--workflow-service=permit.json"


@pytest.fixture
def collect(monkeypatch):
    call = Mock(return_value={"complete": True})
    monkeypatch.setattr(session_review, "collect", call)
    return call


@pytest.mark.parametrize(
    "flags",
    [
        ["--max-batches=1", "--max-batches", "3"],
        ["--journal", "existing", "--journal=fresh"],
        ["--resources=first", "--resources=second"],
        ["--workflow-trust", "second.json"],
        ["--signing-key=second.pem"],
        ["--resources", "--preflight"],
        ["--journal", "--max-batches=1"],
        ["--resources", "--help"],
        ["--resources", "-h"],
        ["--journal", "--"],
        ["--resources", ""],
        ["--journal="],
        ["--resources=  "],
    ],
)
def test_ambiguous_hosted_options_rejected_before_collection(collect, flags):
    result = CliRunner().invoke(app, [*_STAGE, "plan.json", _PERMIT, "--json", *flags])
    assert result.exit_code == 2, result.output
    failure = json.loads(result.output)
    assert failure["verified"] is False and "--workflow-service" in failure["error"]
    collect.assert_not_called()


@pytest.mark.parametrize(
    "tail",
    [
        [_PERMIT, "--journal", "--json"],
        ["--resources", _PERMIT, "--json"],
        ["--resources", "--", _PERMIT, "--json"],
    ],
)
def test_swallowed_flags_cannot_change_routing(collect, tail):
    result = CliRunner().invoke(app, [*_STAGE, "plan.json", *tail])
    assert result.exit_code == 2, result.output
    assert json.loads(result.output)["verified"] is False
    collect.assert_not_called()


def test_help_keeps_its_eager_exit(collect):
    result = CliRunner().invoke(app, [*_STAGE, _PERMIT, "--journal=", "--help"])
    assert result.exit_code == 0 and "--workflow-service" in result.output
    collect.assert_not_called()


def test_missing_path_in_text_mode_does_not_echo_inputs(collect):
    result = CliRunner().invoke(
        app, [*_STAGE, "plan.json", _PERMIT, "--journal", "--preflight"]
    )
    assert result.exit_code == 2 and "--journal" in result.output
    assert "key.pem" not in result.output and "permit.json" not in result.output
    collect.assert_not_called()


def test_attached_values_and_literal_request_name_are_unambiguous(collect):
    result = CliRunner().invoke(
        app,
        [
            *_STAGE,
            _PERMIT,
            "--journal=--preflight",
            "--resources=local=inputs",
            "--max-batches=1",
            "--json",
            "--",
            "--workflow-service=plan.json",
        ],
    )
    assert result.exit_code == 0, result.output
    collect.assert_called_once_with(
        Path("--workflow-service=plan.json"),
        Path("trust.json"),
        Path("key.pem"),
        Path("--preflight"),
        "subject",
        resources=Path("local=inputs"),
        max_batches=1,
        control=None,
        check_workers=1,
        service=Path("permit.json"),
    )


def test_local_collection_retains_last_value_and_literal_arguments(collect):
    result = CliRunner().invoke(
        app, [*_STAGE, "--max-batches=1", "--max-batches", "2", "--", _PERMIT]
    )
    assert result.exit_code == 0, result.output
    collect.assert_called_once()
    assert collect.call_args.args[0] == Path(_PERMIT)
    assert collect.call_args.kwargs["max_batches"] == 2
    assert "service" not in collect.call_args.kwargs
