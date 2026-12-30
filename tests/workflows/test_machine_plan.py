"""An external machine panel must cover the predeclared masked schedule exactly."""

from pathlib import Path

import pytest

from examples.workflow_review.generate import generate
from invarlock.core.runtime_provider.offline_profile import PlanValidator
from invarlock.workflows import contracts
from invarlock.workflows.contracts import digest, expectations, read, validate
from tests.workflows.test_protected_runs import make_rule


def member(signer):
    return {
        "signer": signer,
        "model": "grader",
        "revision": digest("revision"),
        "runtime": digest("runtime"),
        "settings": digest("settings"),
        "template": digest("template"),
    }


@pytest.fixture
def machine(tmp_path):
    path, trust, _ = generate(
        tmp_path,
        selection=["writing", "synthesis", "analysis"],
        variants=1,
        compact=True,
    )
    plan = read(path)
    first, second, third = (digest(["key", i]) for i in range(3))
    plan["judge"] = None
    plan["machine_panel"] = {
        "format": "invarlock/machine-panel-v1",
        "members": [member(f) for f in (first, second, third)],
    }
    for w in plan["workflows"][:2]:
        w["rating"].update(reviewers=[first, second], adjudicator=third)
    return plan, read(trust)["signer"]


def test_machine_panel_rejects_inexact_signer_set(machine):
    plan, collector = machine
    members = plan["machine_panel"]["members"]
    original = members.copy()
    for altered in (
        original[:-1],
        original + [member(digest("unused"))],
        original + [original[0]],
        original + [dict(original[0], model="other")],
        [*original[:2], member(digest("swapped"))],
    ):
        members[:] = altered
        with pytest.raises(ValueError, match="machine panel"):
            validate(plan, expectations(plan, collector))


def test_shared_model_and_shared_roster_with_criteria_and_suite(machine):
    plan, collector = machine
    w = plan["workflows"][0]
    w["rating"]["method"] = "all-required-v1"
    v = w["scenarios"][0]["variants"][0]
    v["criteria"] = [
        {
            "id": "support",
            "requirement": "Support the answer.",
            "evidence": "Use the supplied record.",
        }
    ]
    v["grade"] = {
        "kind": "assessment",
        "method": digest("protocol"),
        "material": digest("record"),
        "assessor": digest("assessor"),
        "suite": make_rule(),
    }
    frozen = expectations(plan, collector)
    validate(plan, frozen)
    w["direction"] = "lower"
    with pytest.raises(ValueError, match="machine panel"):
        validate(plan, expectations(plan, collector))
    w["direction"] = "higher"
    for field in ("model", "revision", "settings", "runtime", "template"):
        one = plan["machine_panel"]["members"][0]
        old = one[field]
        one[field] = "other" if field == "model" else digest("other")
        with pytest.raises(ValueError, match="inventory mismatch"):
            validate(plan, frozen)
        one[field] = old


@pytest.mark.parametrize("where", ["collector", "external", "protected"])
def test_machine_signers_cannot_hold_another_role_even_across_workflows(machine, where):
    plan, collector = machine
    reserved = plan["machine_panel"]["members"][-1]["signer"]
    if where == "collector":
        collector = reserved
    else:
        # The assessor belongs to a different workflow with no ratings.
        variant = plan["workflows"][-1]["scenarios"][0]["variants"][0]
        variant["grade"] = {
            "kind": "assessment",
            "assessor": reserved,
            "method": digest("method"),
            "material": digest("material"),
        }
        if where == "protected":
            variant["grade"]["suite"] = make_rule()
    with pytest.raises(ValueError, match="machine panel"):
        validate(plan, expectations(plan, collector))


def test_one_machine_can_cover_multiple_workflows_without_adjudication(machine):
    plan, collector = machine
    panel = plan["machine_panel"]
    panel["members"] = panel["members"][:1]
    for workflow in plan["workflows"][:2]:
        workflow["rating"].update(
            repetitions=1, reviewers=[panel["members"][0]["signer"]], adjudicator=None
        )
    validate(plan, expectations(plan, collector))


def test_machine_mode_requires_compact_v2_and_only_scheduled_panels(machine):
    plan, collector = machine

    def reject():
        with pytest.raises(ValueError):
            validate(plan, expectations(plan, collector))
        with pytest.raises(ValueError, match="machine panel"):
            contracts.validate_machine_panel(plan, collector)

    plan["format"] = "invarlock/workflow-plan-v1"
    reject()
    plan["format"] = contracts.PLAN_V2
    encoding = plan.pop("checkpoint_encoding")
    reject()
    plan["checkpoint_encoding"] = encoding
    plan["judge"] = plan["subject"]
    reject()
    plan["judge"] = None
    plan["workflows"][1]["rating"].update(reviewers=[], adjudicator=None)
    reject()
    plan["workflows"] = plan["workflows"][-1:]
    reject()


@pytest.mark.parametrize("directory", ["contracts", "src/invarlock/_data/contracts"])
def test_machine_panel_schema_and_detached_member(machine, directory):
    plan, _ = machine
    schema = read(
        Path(__file__).resolve().parents[2] / directory / "workflow_plan.schema.json"
    )
    check = PlanValidator(schema)
    panel = plan["machine_panel"]
    members = panel["members"]
    example = members[0]
    example["model"] = "a" * 96
    assert check.is_valid(plan)
    contracts.validate_machine_member(example)
    for bad in (
        {k: v for k, v in example.items() if k != "template"},
        dict(example, extra=True),
        dict(example, model="a" * 97),
        dict(example, model=""),
        dict(example, model="a\n"),
        dict(example, model=True),
        *(
            dict(example, **{name: digest(name) + "\n"})
            for name in example
            if name != "model"
        ),
        dict(example, settings="sha256:" + "A" * 64),
    ):
        members[0] = bad
        assert not check.is_valid(plan)
        with pytest.raises(ValueError, match="machine"):
            contracts.validate_machine_member(bad)
    members[0] = example
    for bad_panel in (
        None,
        dict(panel, format="other"),
        dict(panel, extra=True),
        dict(panel, members=[]),
        dict(panel, members=[example] * 3301),
    ):
        plan["machine_panel"] = bad_panel
        assert not check.is_valid(plan)


def test_panel_is_explicit_and_cannot_be_downgraded(machine):
    plan, collector = machine
    prior = expectations(plan, collector)
    plan.pop("machine_panel")
    with pytest.raises(ValueError, match="inventory mismatch"):
        validate(plan, prior)
    validate(plan, expectations(plan, collector))
