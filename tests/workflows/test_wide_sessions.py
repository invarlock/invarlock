"""Wide continuous admission on simulated devices, including signed CPU replay."""

import pytest

from invarlock.engine import workflows
from invarlock.workflows import continuous
from invarlock.workflows.contracts import effective_batch_size, encode, read, validate
from invarlock.workflows.providers import DockerWorker, worker
from invarlock.workflows.schedule import jobs, session
from invarlock.workflows.schedule_facts import schedule_facts
from invarlock.workflows.wide_replies import unpack_tick
from tests.workflows.test_continuous import install, setup_plan
from tests.workflows.test_continuous_count_groups import simultaneous
from tests.workflows.test_qualification_journey import _simulate


def test_wide_contract_only_applies_to_non_strict_continuous_vllm(tmp_path):
    path, trust, _ = setup_plan(tmp_path, "analysis", count=1)
    signer = read(trust)["signer"]

    def check(width, *, side="subject", scheduler=True, strict=False):
        plan = read(path)
        model = plan[side]
        model["batch_size"] = width
        if model["settings"]:
            model["settings"].update(strict=strict, cache=False)
            if not scheduler:
                del model["settings"]["scheduler"]
        validate(plan, workflows.expectations(plan, signer))

    with pytest.raises(ValueError):
        check(513)
    with pytest.raises(ValueError):
        check(65, side="baseline")  # Synthetic provider.
    with pytest.raises(ValueError):
        check(65, scheduler=False)
    with pytest.raises(ValueError):
        check(65, strict=True)
    for width in (65, 128, 256, 512):
        check(width)


@pytest.mark.parametrize(
    ("width", "size", "expected"),
    [
        (64, 65536, 42),
        (64, 1048576, 2),
        (65, 65536, 65),
        (128, 32768, 128),
        (256, 32768, 256),
        (512, 32768, 365),
        (512, 16384, 512),
        (512, 1048576, 11),
    ],
)
def test_all_completions_fit_with_legacy_and_wide_frames(width, size, expected):
    model = {
        "provider": "vllm_offline",
        "settings": {"scheduler": "continuous-v1", "strict": False},
        "batch_size": width,
    }
    assert effective_batch_size(model, {"bytes": size}) == expected


def _plan(root, width, scenarios=65, budget=1048576):
    path, trust, key = setup_plan(root, "analysis", count=scenarios)
    plan = read(path)
    plan["run_id"] = root.name
    plan["checkpoint_encoding"] = "replies-v1"
    plan["limits"]["bytes"] = 32768
    plan["baseline"]["batch_size"] = 64
    plan["subject"].update(batch_size=width, batch_tokens=budget)
    plan["subject"]["settings"].update(
        cache=False,
        token_evidence="sha256-v1",
        stop_ids=[257],
        engine_step_tokens=32768,
    )
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    return path, trust, key, root / "journal"


def _install(monkeypatch, root, on_tick=None, *, bursts=None):
    if bursts is None:
        machines = _simulate(monkeypatch, root, change_tokens=False)
    else:
        machines = install(monkeypatch, simultaneous(root, bursts))
    exchange = DockerWorker.exchange

    def loopback(self, request):
        # The in-process fixture replaces the Docker pipe, including its decoder.
        frame = exchange(self, request)
        if request["op"] != "tick" or self.runtime.model["batch_size"] <= 64:
            return frame
        if on_tick is not None:
            on_tick(request)
        return unpack_tick(frame)

    monkeypatch.setattr(DockerWorker, "exchange", loopback)
    return machines


@pytest.mark.parametrize(("size", "groups"), [(32768, [365, 147]), (16384, [512])])
def test_all_live_requests_finish_in_reverse_order(tmp_path, monkeypatch, size, groups):
    path, trust, _ = setup_plan(tmp_path, "analysis", count=256)
    plan = read(path)
    model, limits = plan["subject"], plan["limits"]
    model.update(batch_size=512, batch_tokens=1048576)
    limits["bytes"] = size
    approved = workflows.expectations(plan, read(trust)["signer"])
    validate(plan, approved)
    expected = read(tmp_path / "subject.json")
    bursts, admitted, finished = [], [], []
    _install(monkeypatch, tmp_path, bursts=bursts)
    with worker(model, tmp_path, "subject", limits) as engine:
        stats = continuous.run(
            engine,
            model,
            (session(plan, "subject", job) for job in jobs(plan, "subject", {})),
            continuous.Controls(None, approved["plan"], "subject", set(expected)),
            admitted.append,
            finished.append,
            limits,
        )
    assert [len(group) for group in bursts] == groups
    assert stats["peak_requests"] == groups[0]
    assert len(admitted) == len(finished) == len(expected) == 512
    assert [s.identifier for s in finished[: groups[0]]] == [
        s.identifier for s in reversed(admitted[: groups[0]])
    ]
    assert {s.identifier: [s.answer] for s in finished} == expected


@pytest.mark.parametrize(
    ("width", "scenarios", "budget", "peak"),
    [
        (64, 65, 65536, 61),  # A narrow frame can also be token-limited.
        (128, 65, 65536, 61),  # Full output reserves constrain admission.
        (512, 65, 1048576, 130),  # Fewer positions than the requested width.
        (512, 256, 1048576, 365),  # All openings fit the budget but not one frame.
    ],
)
def test_wide_preflight_bounds_openings(
    tmp_path, monkeypatch, width, scenarios, budget, peak
):
    args = _plan(tmp_path, width, scenarios, budget)
    machines = _install(monkeypatch, tmp_path)
    stats = workflows.preflight(*args[:2])["deployments"]["subject"]
    assert not machines
    assert stats["effective_concurrency"] == min(width, 365)
    assert stats["max_opening_concurrency"] == peak
    # Count the simulated tokenizer's words independently of the preflight.
    plan = read(args[0])
    costs = sorted(
        len(plan["template"].split())
        + len(v["prompt"].split())
        + plan["subject"]["output"]
        for scenario in plan["workflows"][0]["scenarios"]
        for v in scenario["variants"]
    )
    need = sum(costs[:width]) if len(costs) >= width else None
    assert stats["shortest_opening_tokens_at_cap"] == need
    assert sum(costs[:peak]) <= budget
    if peak < min(len(costs), stats["effective_concurrency"]):
        assert sum(costs[: peak + 1]) > budget


def test_signed_serial_wide_and_restarted_schedules_match(tmp_path, monkeypatch):
    evidence = {}
    runs = []
    for name, width, workers in (
        ("serial", 1, [130]),
        ("batch", 128, [130]),
        ("restart", 128, [128, 2]),
    ):
        root = tmp_path / name
        args = _plan(root, width)
        evidence[name] = root / "evidence"
        with monkeypatch.context() as mp:
            machines = _install(mp, root)
            preflight = workflows.preflight(*args[:2])
            assert preflight["deployments"]["subject"]["effective_concurrency"] == width
            assert workflows.collect(*args, "baseline")["complete"]
            if name == "restart":
                first = workflows.collect(*args, "subject", max_batches=128)
                assert not first["complete"] and first["records"] == 128
                assert first["scheduler"]["peak_requests"] == width
            last = workflows.collect(*args, "subject")
            assert last["complete"] and last["records"] == 130
            assert last["scheduler"]["peak_requests"] == min(width, workers[-1])
            assert [len(m.adds) for m in machines] == workers
            profile = workflows.publish(*args, evidence[name])
        assert profile["policy_result"] == "pass"
        runs.append(
            {
                "name": name,
                "kind": "reference" if name == "serial" else name,
                "against": {"serial": None, "batch": "serial", "restart": "batch"}[
                    name
                ],
                "trust": read(args[1]),
                "limits": {
                    "subject": {
                        "cap": width,
                        "minimum_peak": width,
                        "worker_sessions": workers,
                        "minimum_cohort_changes": int(width > 1),
                    }
                },
            }
        )
    requirements = tmp_path / "requirements.json"
    requirements.write_bytes(
        encode(
            {
                "format": "invarlock/workflow-qualification-v1",
                "roles": {
                    "subject": {
                        "torch": "fixture",
                        "cuda": "fixture",
                        "memory": 1024,
                        "minimum_sessions": 130,
                        "minimum_multiturn": 0,
                        "minimum_prompt_tokens": 20000,
                    }
                },
                "runs": runs,
            }
        )
    )
    decision = workflows.qualify_schedules(requirements, evidence)
    assert decision["verified"] and decision["result"] == "qualified"
    role = decision["roles"]["subject"]
    assert role["runs"]["restart"]["worker_sessions"] == [128, 2]
    for name in ("batch", "restart"):
        assert role["runs"][name]["peak"] == 128
        comparison = role["comparisons"][name]
        assert comparison["sessions"] == 130 and comparison["changed_cohorts"] > 0
        assert not comparison["changed"] and not comparison["incomplete"]


def test_wide_live_cancellation_remains_unresolved_on_restart(tmp_path, monkeypatch):
    args = _plan(tmp_path, 128)
    trust = read(args[1])
    control = tmp_path / "control.json"
    slot = "analysis/t0-case0/v0"

    def update(cancel, drain):
        control.write_bytes(
            encode(
                {
                    "plan": trust["plan"],
                    "role": "subject",
                    "cancel": cancel,
                    "drain": drain,
                }
            )
        )

    def on_tick(request):
        if len(request["add"]) == 128:
            # The last admitted request finished first. The first is still live.
            update([slot], True)

    update([], False)
    machines = _install(monkeypatch, tmp_path, on_tick)
    assert workflows.collect(*args, "baseline")["complete"]
    partial = workflows.collect(*args, "subject", control=control)
    assert not partial["complete"] and partial["records"] == 128
    assert partial["scheduler"]["cancelled"] == 1
    assert machines[0].aborts == [[machines[0].adds[0][0]]]
    update([], False)
    final = workflows.collect(*args, "subject", control=control)
    assert final["complete"] and final["records"] == 130
    assert [len(m.adds) for m in machines] == [128, 2]
    evidence = tmp_path / "evidence"
    result = workflows.publish(*args, evidence)
    run = workflows.verify_records(evidence, args[1])
    assert result == run[0] and result["verified"]
    workflow = result["workflows"][0]
    assert workflow["unresolved"] == [slot]
    assert workflow["counts"]["subject"]["infrastructure_failures"] == 1
    assert workflow["variants"][0]["subject"]["score"] is None
    facts = schedule_facts(run, "subject")
    assert facts["peak"] == 128 and facts["incomplete"]
