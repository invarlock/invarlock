"""Verify precision forecasts and independent-unit limits through replay."""

from decimal import Context, Decimal, localcontext

import pytest

from examples.workflow_review.generate import generate
from invarlock.engine import workflows
from invarlock.workflows.contracts import ROLES, encode, read


@pytest.mark.parametrize(
    ("group", "units", "forecast", "decision"),
    [
        (True, 1, "too_few_units", "insufficient_evidence"),
        (False, 2, "outcome_dependent", "pass"),
    ],
)
def test_minimum_units_counts_independent_groups(
    tmp_path, group, units, forecast, decision
):
    path, trust, key = generate(
        tmp_path, selection=["intake"], scenarios=2, variants=2, group=group
    )
    plan = read(path)
    # Allow the entire binary effect range to isolate the minimum-unit gate.
    plan["workflows"][0]["policy"].update(
        role="statistical", minimum_units=2, margin=1, maximum_width=2
    )
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    design = workflows.preflight(path, trust)["workflows"][0]
    assert design["scenarios"] == 2
    assert design["independent_units"] == units
    assert design["precision_status"] == forecast

    journal, pack = tmp_path / "journal", tmp_path / "pack"
    for role in ROLES:
        workflows.collect(path, trust, key, journal, role)
    workflows.publish(path, trust, key, journal, pack)
    review = workflows.verify(pack, trust)
    assert review["verified"]
    profile = review["workflows"][0]
    assert profile["variant_results"]["matched"] == 4
    assert profile["unit_results"]["matched"] == units
    assert profile["precision_status"] == forecast
    assert profile["policy_result"] == review["policy_result"] == decision


@pytest.mark.parametrize("alpha", [0.05, 1e-310, 5e-324])
def test_precision_survives_extreme_family_ratios(tmp_path, alpha):
    path, trust, key = generate(
        tmp_path, selection=["writing"], variants=1, compact=True
    )
    plan = read(path)
    plan["alpha"] = alpha
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    with localcontext(Context(prec=80)):
        ratio = Decimal(2 * plan["family"]) / Decimal(str(alpha))
        expected = float((2 * ratio.ln()).sqrt())
    design = workflows.preflight(path, trust)["workflows"][0]
    assert design["raw_paired_half_width"] == pytest.approx(expected, rel=1e-14)
    assert design["precision_status"] == "insufficient_at_zero_effect"
    journal, pack = tmp_path / "journal", tmp_path / "pack"
    for role in ROLES:
        workflows.collect(path, trust, key, journal, role)
    workflows.publish(path, trust, key, journal, pack)
    review = workflows.verify(pack, trust)
    assert review["verified"]
    assert review["workflows"][0]["raw_width"] == design["raw_width"]
