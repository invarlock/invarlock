"""Only unsigned preflight uses the actual zero-effect interval."""

import json

import pytest
from typer.testing import CliRunner

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.cli.app import app
from invarlock.workflows.analysis import precision
from invarlock.workflows.contracts import read
from tests.workflows.test_session_boundaries import approve, run


@pytest.mark.parametrize(
    ("n", "minimum", "margin", "width", "status", "raw_status"),
    [
        (1, 1, 1, 2, "within_limit", "insufficient_at_zero_effect"),
        (
            12,
            1,
            precision(12, 2, 0.05),
            2,
            "insufficient_at_zero_effect",
            "within_limit",
        ),
        (
            144,
            1,
            1,
            2 * precision(144, 2, 0.05),
            "insufficient_at_zero_effect",
            "within_limit",
        ),
        (1, 2, 1, 2, "too_few_units", "too_few_units"),
    ],
)
def test_zero_effect_forecast_matches_decision_interval(
    tmp_path, n, minimum, margin, width, status, raw_status
):
    path, trust, key = generate(
        tmp_path, selection=["writing"], scenarios=n, variants=1
    )
    plan = read(path)
    plan["family"] = 2
    plan["workflows"][0]["policy"].update(
        role="statistical", minimum_units=minimum, margin=margin, maximum_width=width
    )
    approve(path, trust, plan)
    result = CliRunner().invoke(
        app,
        [
            "evaluate",
            str(path),
            "--workflow-trust",
            str(trust),
            "--preflight",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    forecast = json.loads(result.stdout)["workflows"][0]
    pack = tmp_path / "evidence"
    signed = run(path, trust, key, tmp_path / "journal", pack)
    key.unlink()
    assert signed == workflows.verify(pack, trust)
    observed = signed["workflows"][0]
    assert observed["unit_results"]["delta"] == 0
    assert observed["precision_status"] == raw_status
    assert "zero_effect_interval" not in observed
    assert observed["policy_result"] == (
        "pass" if status == "within_limit" else "insufficient_evidence"
    )
    assert forecast["raw_paired_half_width"] == observed["raw_paired_half_width"]
    assert forecast["raw_width"] == observed["raw_width"]
    assert forecast["precision_status"] == status
    assert forecast["zero_effect_interval"] == observed["interval"]["delta"]
    assert forecast["raw_precision_status"] == raw_status
