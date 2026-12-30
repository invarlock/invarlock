"""A hosted comparison needs room for both sides before either worker starts."""

import json

import pytest
from typer.testing import CliRunner

from examples.workflow_review.generate import generate
from invarlock.cli.app import app
from invarlock.workflows import collection, schedule, storage
from invarlock.workflows.contracts import SIDES, read
from tests.workflows.test_hosted_journey import _permit
from tests.workflows.test_hosted_preflight import _save, _service


@pytest.mark.parametrize("hosted", [("baseline",), ("subject",), SIDES])
@pytest.mark.parametrize("stage", ["preflight", *SIDES])
def test_hosted_plan_reserves_both_sides(tmp_path, monkeypatch, hosted, stage):
    path, trust, key = generate(
        tmp_path, compact=True, selection=["actions"], variants=1
    )
    plan = read(path)
    plan["workflows"][0]["scenarios"][0]["variants"][0]["prompt"] = "Copy the value."
    plan["limits"].update(attempts=1, unresolved="stop")
    for side in hosted:
        _service(plan[side])
    limit = storage.project(plan)["projected_journal_bytes"]
    plan["limits"]["journal_bytes"] = limit
    _save(path, trust, plan)
    assert schedule.preflight(path, trust)["storage_warning"] is None

    def forbidden(*args, **kwargs):
        pytest.fail("started a worker before reserving the hosted comparison")

    monkeypatch.setattr(schedule, "worker", forbidden)
    monkeypatch.setattr(collection, "worker", forbidden)
    plan["limits"]["journal_bytes"] -= 1
    _save(path, trust, plan)
    args = ["evaluate", str(path), "--workflow-trust", str(trust), "--json"]
    runner = CliRunner()
    if stage == "preflight":
        info = runner.invoke(app, [*args, "--workflow-stage", "storage"])
        assert info.exit_code == 0, info.output
        sizing = json.loads(info.output)
        assert sizing["storage_warning"] and sizing["projected_journal_bytes"] == limit
        args.append("--preflight")
    else:
        args.extend(["--workflow-stage", stage, "--signing-key", str(key)])
        if stage in hosted:
            args.extend(["--workflow-service", str(_permit(path, stage))])
    result = runner.invoke(app, args)
    assert result.exit_code == 2, result.output
    assert "insufficient volume reservation" in json.loads(result.output)["error"]
    assert not (tmp_path / "journal").exists()
