"""CPU-only deployment preflight controls, including failure during overlap."""

from contextlib import contextmanager
from importlib import import_module
from threading import Barrier, Event, current_thread

import pytest

from examples.workflow_review.generate import generate
from invarlock.workflows import expectations, preflight, schedule, simulator
from invarlock.workflows.contracts import SIDES, digest, encode, read
from tests.workflows.test_continuous import use_simulated_engine
from tests.workflows.test_functions import handler, operator


def test_overlap_keeps_serial_checks_and_order(tmp_path, monkeypatch):
    resources = tmp_path / "fixtures"
    path, trust, _ = generate(resources, batch_size=1, compact=True, volume_mib=8)
    original = schedule.worker
    owner = current_thread()
    both = Barrier(2, timeout=5)
    finished = []
    subject_done = Event()
    overlap = False

    @contextmanager
    def observed(model, root, role, limits, *, preflight):
        assert preflight and root == resources
        with original(model, root, role, limits, preflight=preflight) as engine:
            if overlap and role in SIDES:
                assert current_thread() is not owner and finished[0] == "judge"
                both.wait()
                if role == "baseline":
                    assert subject_done.wait(5)
            else:
                assert current_thread() is owner
            yield engine
        finished.append(role)
        if overlap and role == "subject":
            subject_done.set()

    monkeypatch.setattr(schedule, "worker", observed)
    serial = preflight(path, trust, resources=resources)
    assert finished == ["judge", *SIDES]
    assert serial["judge_context"] == "checked on frozen answers"
    finished.clear()
    overlap = True
    parallel = preflight(path, trust, resources=resources, parallel=True)
    assert finished == ["judge", "subject", "baseline"]
    assert tuple(parallel["deployments"]) == SIDES
    assert encode(parallel) == encode(serial)


@pytest.mark.parametrize(
    ("calls", "generated", "expected"),
    [
        (0, 8192, (2048, 1024)),
        (2, 8192, (4096, 2048)),
        (5, 1537, (2561, 2049)),
        (5, 1024, (2048, 1536)),
    ],
)
def test_preflight_bounds_generated_tokens_per_deployment(
    tmp_path, calls, generated, expected
):
    # One fixed reply and one tool session with room for a final reply.
    path, trust, _ = generate(tmp_path, selection=["intake", "actions"], variants=1)
    plan = read(path)
    plan["subject"]["output"] = 512
    plan["limits"].update(calls=calls, generated=generated)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))

    result = preflight(path, trust)
    assert result["pairs"] == 2 and result["tool_variants"] == 1
    deployments = result["deployments"]
    assert tuple(deployments[s]["max_generated_tokens"] for s in SIDES) == expected


def test_human_trials_do_not_reserve_judge_context(tmp_path):
    path, trust, _ = generate(tmp_path, selection=["writing"], variants=1)
    plan = read(path)
    plan["judge"] = None
    plan["workflows"][0]["rating"].update(
        reviewers=[digest("first"), digest("second")], adjudicator=digest("third")
    )
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))

    result = preflight(path, trust)
    assert result["trials"] == 6
    assert result["judge_context"] is None


@pytest.mark.parametrize("option", [1, "yes", None])
def test_overlap_requires_explicit_boolean(tmp_path, option):
    path, trust, _ = generate(tmp_path, selection=["analysis"])
    with pytest.raises(ValueError, match="parallel"):
        preflight(path, trust, parallel=option)


@pytest.mark.parametrize("role", ["checks", "judge", *SIDES])
def test_parallel_preflight_authenticates_every_artifact(tmp_path, role):
    path, trust, _ = generate(tmp_path)
    (tmp_path / f"{role}.json").write_text("{}")
    with pytest.raises(ValueError, match="artifact|fixture"):
        preflight(path, trust, parallel=True)


def test_parallel_preflight_preserves_operator_registration(tmp_path):
    path, trust, _ = generate(tmp_path, selection=["actions"], compact=True)
    plan = read(path)
    case = operator()
    variant = plan["workflows"][0]["scenarios"][0]["variants"][0]
    variant.update({key: value for key, value in case.items() if key != "id"})
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    with pytest.raises(ValueError, match="operator simulator unavailable"):
        preflight(path, trust, parallel=True)
    with simulator(case["tools"]["simulator"]["identity"], handler):
        assert preflight(path, trust, parallel=True) == preflight(path, trust)


@pytest.mark.parametrize("failed", SIDES)
def test_preflight_stops_peer_after_inflight_count(tmp_path, monkeypatch, failed):
    # A full frame and a pending tail on each side.
    path, trust, _ = generate(tmp_path, selection=["intake"], scenarios=33)
    plan = read(path)
    for side in SIDES:
        use_simulated_engine(plan[side])
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    both = Barrier(2, timeout=5)
    stopped = Event()
    closed = {}
    calls = []

    class CountingWorker:
        def __init__(self, model, root, preflight, timeout):
            assert preflight and timeout == plan["limits"]["seconds"]
            self.role = root.name

        def call(self, sessions, op):
            assert op == "count" and len(sessions) == 64
            calls.append(self.role)
            both.wait()
            if self.role == failed:
                raise TimeoutError("failed deployment")
            assert stopped.wait(5)
            return [{"rendered": digest("ok"), "input_tokens": 123} for _ in sessions]

        def close(self, *, force):
            assert self.role not in closed
            closed[self.role] = force

    monkeypatch.setattr(schedule, "Event", lambda: stopped)
    monkeypatch.setattr(
        import_module("invarlock.workflows.providers"), "DockerWorker", CountingWorker
    )
    with pytest.raises(TimeoutError, match="failed deployment"):
        preflight(path, trust, parallel=True)
    assert sorted(calls) == list(SIDES)
    assert closed == {"baseline": True, "subject": True}
