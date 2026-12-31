"""Approved host priority is independent of the simulated worker profile."""

import pytest

from invarlock.workflows import collect, continuous, expectations, preflight
from invarlock.workflows.contracts import digest, encode, read
from tests.workflows.test_continuous import (
    install,
    invoke,
    setup_plan,
    use_simulated_engine,
)


@pytest.mark.parametrize("enabled", [False, True])
def test_host_priority_reaches_deployment_and_judge(tmp_path, monkeypatch, enabled):
    path, trust, key = setup_plan(tmp_path, "writing", 1)
    plan = read(path)
    use_simulated_engine(plan["judge"])
    if enabled:
        plan["continuation_priority"] = "reserve-v1"
    path.write_bytes(encode(plan))
    approved = expectations(plan, read(trust)["signer"])
    trust.write_bytes(encode(approved))
    machines = install(monkeypatch)
    calls = []
    original = continuous.run

    def observe(worker, model, *args, **kwargs):
        calls.append((digest(model), kwargs.get("reserve_continuations", False)))
        return original(worker, model, *args, **kwargs)

    monkeypatch.setattr(continuous, "run", observe)
    status = invoke("evaluate", path, "--workflow-trust", trust, "--preflight")
    assert status["plan"] == approved["plan"]
    assert status == preflight(path, trust, parallel=True)
    assert not calls and not machines
    stats = status["deployments"]
    assert "continuation_priority" not in stats["baseline"]
    if enabled:
        assert stats["subject"]["continuation_priority"] == "reserve-v1"
    else:
        assert "continuation_priority" not in stats["subject"]
    journal = tmp_path / "journal"
    for role in ("baseline", "subject", "judge"):
        assert collect(path, trust, key, journal, role)["complete"]
    assert calls == [(digest(plan[k]), enabled) for k in ("subject", "judge")]
    assert [len(engine.adds) for engine in machines] == [2, 8]


def test_judge_alone_cannot_select_host_priority(tmp_path, monkeypatch):
    path, trust, _ = setup_plan(tmp_path, "writing", 1, "judge")
    plan = read(path)
    plan["continuation_priority"] = "reserve-v1"
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    install(monkeypatch)
    with pytest.raises(ValueError):
        preflight(path, trust)


@pytest.mark.parametrize("priority", [{"serial", "batch"}, {"serial"}, {"batch"}])
def test_signed_qualification_requires_matching_priority(
    tmp_path, monkeypatch, priority
):
    from tests.workflows import test_qualification_journey as journey

    def prepare(root):
        path, trust, key = setup_plan(root)
        if root.name in priority:
            plan = read(path)
            plan["continuation_priority"] = "reserve-v1"
            path.write_bytes(encode(plan))
            trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
        return path, trust, key

    monkeypatch.setattr(journey, "setup_plan", prepare)
    requirements, runs = journey._panel(tmp_path, monkeypatch)
    if len(priority) == 1:
        with pytest.raises(ValueError, match="mismatched workload"):
            journey.workflows.qualify_schedules(requirements, runs)
    journey._qualify(
        requirements, runs, "invalid" if len(priority) == 1 else "qualified"
    )
