"""The host's priority policy is an independently approved schedule input."""

from copy import deepcopy

import pytest

from examples.workflow_review.generate import generate
from invarlock.core.runtime_provider.offline_profile import build_digest
from invarlock.workflows import qualification
from invarlock.workflows.contracts import PLAN_V2, digest, expectations, read, validate
from tests.workflows.test_continuous import use_simulated_engine


def _fixture(root, sides=(), workflow="actions"):
    path, trust, _ = generate(root, selection=[workflow], batch_size=2)
    plan = read(path)
    for side in sides:
        use_simulated_engine(plan[side])
    return plan, read(trust)["signer"]


@pytest.mark.parametrize(
    "value", [None, True, False, 1, {}, "reserve-v2", "reserve-v1\n"]
)
def test_priority_is_closed(tmp_path, value):
    plan, signer = _fixture(tmp_path, ("subject",))
    plan["continuation_priority"] = value
    with pytest.raises(ValueError, match="continuation_priority"):
        validate(plan, expectations(plan, signer))


@pytest.mark.parametrize("profile", ["synthetic", "batch", "judge-only"])
def test_priority_needs_a_continuous_deployment(tmp_path, profile):
    if profile == "judge-only":
        plan, signer = _fixture(tmp_path, ("judge",), "writing")
    elif profile == "batch":
        plan, signer = _fixture(tmp_path, ("baseline", "subject"))
        for side in ("baseline", "subject"):
            del plan[side]["settings"]["scheduler"]
    else:
        plan, signer = _fixture(tmp_path)
    validate(plan, expectations(plan, signer))
    plan["continuation_priority"] = "reserve-v1"
    with pytest.raises(ValueError, match="continuous"):
        validate(plan, expectations(plan, signer))


@pytest.mark.parametrize("version", ["invarlock/workflow-plan-v1", PLAN_V2])
def test_priority_omission_preserves_plan(tmp_path, version):
    plan, signer = _fixture(tmp_path, ("subject",))
    plan["format"] = version
    assert "continuation_priority" not in plan
    original = digest(plan)
    trust = expectations(plan, signer)
    validate(plan, trust)
    assert digest(plan) == trust["plan"] == original


@pytest.mark.parametrize(
    "sides", [("baseline",), ("subject",), ("baseline", "subject")]
)
def test_priority_changes_plan_and_design_but_preserves_worker(tmp_path, sides):
    old, signer = _fixture(tmp_path, sides)
    new = deepcopy(old)
    new["continuation_priority"] = "reserve-v1"
    prior, selected = expectations(old, signer), expectations(new, signer)
    validate(old, prior)
    validate(new, selected)
    assert prior["inventory"] == selected["inventory"]
    assert prior["plan"] != selected["plan"]
    assert qualification._design(old) != qualification._design(new)
    for side in sides:
        assert build_digest(old[side]) == build_digest(new[side])
    for plan, trust in ((new, prior), (old, selected)):
        with pytest.raises(ValueError, match="plan or approved inventory mismatch"):
            validate(plan, trust)
    serial = deepcopy(new)
    serial["run_id"] = "serial"
    for side in sides:
        serial[side]["batch_size"] = 1
    validate(serial, expectations(serial, signer))
    assert digest(serial) != selected["plan"]
    assert qualification._design(serial) == qualification._design(new)
