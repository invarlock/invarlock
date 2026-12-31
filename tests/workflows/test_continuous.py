"""Local continuous admission, recovery and replay. No real inference."""

import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from examples.workflow_review.generate import generate
from invarlock.cli.app import app
from invarlock.workflows import collect, expectations, publish, verify
from invarlock.workflows.contracts import digest, encode, read, validate
from invarlock.workflows.providers import DockerWorker


def setup_plan(root, selection="actions", count=3, role="subject"):
    path, trust, key = generate(
        root, selection=[selection], scenarios=count, batch_size=2
    )
    plan = read(path)
    use_simulated_engine(plan[role])
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    return path, trust, key


def use_simulated_engine(model):
    model.update(
        provider="vllm_offline",
        revision="a" * 40,
        settings={
            "scheduler": "continuous-v1",
            "strict": False,
            "cache": True,
            "device": "simulated",
            "backend": "unit-test",
            "wheel": digest("wheel"),
            "precision": "bf16",
            "image": "fixture@" + digest("image"),
            "tokenizer": digest("tokenizer"),
            "chat_template": digest("template"),
            "memory_fraction": 0.8,
            "stop_ids": [],
            "parser": "json-call-v1",
            "reasoning": "disabled",
        },
    )


def test_scheduler_contract(tmp_path):
    path, trust, _ = setup_plan(tmp_path)
    plan = read(path)
    settings = plan["subject"]["settings"]
    for mode in ("auto", "continuous", True, None):
        settings["scheduler"] = mode
        with pytest.raises(ValueError):
            validate(plan, expectations(plan, read(trust)["signer"]))
    validate(read(path), read(trust))


def test_pinned_fp8_scale_dtype(tmp_path):
    path, trust, _ = setup_plan(tmp_path)
    plan = read(path)
    settings = plan["subject"]["settings"]
    settings["fp8_scale_dtype"] = "bf16"
    with pytest.raises(ValueError):
        validate(plan, expectations(plan, read(trust)["signer"]))
    settings["precision"] = "fp8"
    for dtype in ("bf16", "fp32"):
        settings["fp8_scale_dtype"] = dtype
        validate(plan, expectations(plan, read(trust)["signer"]))
    settings["fp8_scale_dtype"] = "auto"
    with pytest.raises(ValueError):
        validate(plan, expectations(plan, read(trust)["signer"]))


def test_local_immutable_image(tmp_path):
    path, trust, _ = setup_plan(tmp_path)
    plan = read(path)

    def check(image):
        plan["subject"]["settings"]["image"] = image
        validate(plan, expectations(plan, read(trust)["signer"]))

    for invalid in ("vllm:latest", "sha256:abc", digest("image") + "\n"):
        with pytest.raises(ValueError):
            check(invalid)
    check(digest("image"))


class Steps:
    """A controllable engine that reports only one completed request per step."""

    def __init__(self):
        self.active = {}
        self.aborts = []
        self.adds = []
        self.fail_at = None
        self.steps = 0
        self.emit = None

    def add_request(self, request_id, prompt, params):
        assert request_id not in self.active
        self.active[request_id] = prompt
        self.adds.append((request_id, prompt.copy(), tuple(self.active)))

    def abort_request(self, ids):
        self.aborts.append(list(ids))
        for i in ids:
            self.active.pop(i, None)

    def has_unfinished_requests(self):
        return bool(self.active)

    def step(self):
        self.steps += 1
        if self.fail_at == self.steps:
            raise OSError("lost engine")
        if self.emit:
            return self.emit()
        key = next(reversed(self.active))
        tokens = self.active.pop(key)["prompt_token_ids"]
        choice = SimpleNamespace(text="done", token_ids=[1], finish_reason="stop")
        return [
            SimpleNamespace(
                request_id=key, prompt_token_ids=tokens, finished=True, outputs=[choice]
            )
        ]


def backend(model):
    from invarlock.runtime_providers.vllm_steps import Stepper

    engine = Steps()
    return engine, Stepper(engine, model, object())


def request(i, slot, n=5):
    return {"id": digest(i), "scope": digest(slot), "tokens": [1] * n}


def test_request_isolation_and_abort(tmp_path):
    path, _, _ = setup_plan(tmp_path)
    model = read(path)["subject"]
    engine, runner = backend(model)
    a, b, c = request(1, 1), request(2, 2), request(3, 2)
    first = runner.tick([a, b], [])
    assert first["done"][0]["id"] == b["id"] and first["active"] == [a["id"]]
    second = runner.tick([c], [a["id"]])
    assert second["cancelled"] == [a["id"]] and not second["active"]
    salts = [prompt["cache_salt"] for _, prompt, _ in engine.adds]
    assert salts[0] != salts[1] == salts[2]
    assert engine.aborts == [[a["id"]]]
    with pytest.raises(ValueError):
        runner.tick([a], [])
    with pytest.raises(ValueError):
        runner.tick([], [b["id"]])
    runner.close()


def test_scheduler_rejects_duplicate_live_scope_and_token_overcommit(tmp_path):
    model = read(setup_plan(tmp_path)[0])["subject"]
    model.update(context=64, output=8, batch_tokens=64)
    for invalid in (
        [request(1, 1), request(2, 1)],
        [request(1, 1), request(1, 2)],
        [request(1, 1, 40), request(2, 2, 12)],
        [request(i, i) for i in range(3)],
    ):
        engine, runner = backend(model)
        with pytest.raises(ValueError):
            runner.tick(invalid, [])
        assert not engine.adds


def invoke(*args, code=0):
    result = CliRunner().invoke(app, [*map(str, args), "--json"])
    assert result.exit_code == code, result.output[:400]
    return json.loads(result.output)


def install(monkeypatch, on_step=None, *, render=None):
    """Run the real host protocol against controllable simulated generation."""
    machines = []

    def init(self, model, root, preflight, timeout):
        from invarlock.runtime_providers.vllm_offline import OfflineEngine

        s = model["settings"]
        self.receipt = {
            k: s[k]
            for k in (
                "image",
                "backend",
                "precision",
                "wheel",
                "tokenizer",
                "scheduler",
            )
        }
        self.receipt.update(
            artifact=model["artifact"],
            model=digest(model),
            quantization=digest(None),
            tensor_types=digest([]),
            cache_scope="session" if s["cache"] else "disabled",
        )
        self.runtime = object.__new__(OfflineEngine)
        self.runtime.model = model
        self.runtime.tokenizer = None  # This fixture implements scalar rendering only.
        self.runtime.render = render or (
            lambda messages: [len(m["content"].split()) for m in messages]
        )
        self.runtime.stepper = None
        if not preflight:
            self.receipt.update(
                device=s["device"], torch="fixture", cuda="fixture", memory=1024
            )
            engine, self.runtime.stepper = backend(model)
            self.steps = engine
            machines.append(engine)

    def exchange(self, req):
        if req["op"] == "tick" and on_step:
            on_step(self.steps, req)
        return self.runtime.run(req)

    def close(self, force):
        if self.runtime.stepper:
            self.runtime.stepper.close()

    monkeypatch.setattr(DockerWorker, "__init__", init)
    monkeypatch.setattr(DockerWorker, "close", close)
    monkeypatch.setattr(DockerWorker, "exchange", exchange)
    return machines


def test_refill_recovery_and_canonical_replay(tmp_path, monkeypatch):
    from invarlock.runtime_providers import vllm_steps
    from invarlock.workflows import continuous

    clock = SimpleNamespace(monotonic_ns=lambda: 9_000_000_000)
    monkeypatch.setattr(vllm_steps, "time", clock)
    monkeypatch.setattr(continuous, "time", clock)
    path, trust, key = setup_plan(tmp_path, "analysis")
    work = tmp_path / "work"
    collect(path, trust, key, work, "baseline")

    def interrupt(engine, req):
        if engine.steps == 1:
            assert (work / "subject-000001.json").exists()
            assert not (work / "subject-000000.json").exists()
            assert len(req["add"]) == 1
            engine.fail_at = 2

    machines = install(monkeypatch, interrupt)
    with pytest.raises(OSError, match="lost engine"):
        collect(path, trust, key, work, "subject")
    engine = machines[0]
    assert len(engine.adds) == 3 and len(engine.aborts[0]) == 2
    existing = work / "subject-000001.json"
    snapshot = existing.read_bytes()
    existing.write_bytes(b"{}")
    with pytest.raises(ValueError):
        collect(path, trust, key, work, "subject")
    assert len(machines) == 1
    existing.write_bytes(snapshot)
    restarted = install(monkeypatch)
    result = collect(path, trust, key, work, "subject")
    assert result["complete"] and result["records"] == 6
    assert len(restarted[0].adds) == 5
    assert existing.read_bytes() == snapshot
    assert result["attempts"]["subject"] == {"batches": 8, "unresolved": 2}
    out = tmp_path / "out"
    published = publish(path, trust, key, work, out)
    assert verify(out, trust) == published
    names = [item["name"] for item in read(out / "workflow.json")["body"]["shards"]]
    assert names == sorted(names)
    control = tmp_path / "uninterrupted"
    collect(path, trust, key, control, "subject")
    for target in control.glob("*.json"):
        assert read(work / target.name)["body"]["rows"] == read(target)["body"]["rows"]


def test_cancel_one_and_drain_from_cli(tmp_path, monkeypatch):
    path, trust, key = setup_plan(tmp_path, "analysis")
    plan = read(trust)["plan"]
    journal = tmp_path / "journal"
    control = tmp_path / "control.json"

    def update(cancel, drain):
        control.write_bytes(
            encode({"plan": plan, "role": "subject", "cancel": cancel, "drain": drain})
        )

    update([], False)
    slot = "analysis/t0-case0/v0"

    def interrupt(engine, req):
        if not engine.steps:
            update([slot], True)

    cli = ["evaluate", path, "--workflow-trust", trust, "--signing-key", key]
    machines = install(monkeypatch, interrupt)
    result = invoke(*cli, "--workflow-stage", "subject", "--workflow-control", control)
    assert result["records"] == 2 and not result["complete"]
    assert machines[0].aborts == [[machines[0].adds[0][0]]]
    assert (
        read(journal / "subject-000000.json")["body"]["rows"][0]["stop"] == "cancelled"
    )
    update([], False)
    install(monkeypatch)
    result = invoke(*cli)
    assert result["verified"]
    w = result["workflows"][0]
    assert (
        w["unresolved"] == [slot]
        and w["counts"]["subject"]["infrastructure_failures"] == 1
    )
    assert w["variants"][0]["subject"]["score"] is None
    assert invoke("verify", tmp_path / "evidence", "--trust-profile", trust) == result


def test_abort_requested_before_start_and_bad_control(tmp_path, monkeypatch):
    path, trust, key = setup_plan(tmp_path, "analysis", count=1)
    control = tmp_path / "control.json"
    machines = install(monkeypatch)
    work = tmp_path / "work"

    def run(**overrides):
        data = {
            "plan": read(trust)["plan"],
            "role": "subject",
            "cancel": [],
            "drain": True,
        }
        data.update(overrides)
        control.write_bytes(encode(data))
        return collect(path, trust, key, work, "subject", control=control)

    for bad in (
        {"cancel": ["nonsense"]},
        {"plan": "bad"},
        {"role": "baseline"},
        {"drain": 1},
        {"extra": True},
    ):
        with pytest.raises(ValueError):
            run(**bad)
    assert not run()["complete"] and not machines
    assert run(cancel=["analysis/t0-case0/v0"], drain=False)["records"] == 1
    assert not list(work.glob("subject-000000*"))
    assert collect(path, trust, key, work, "subject")["complete"]


def test_host_deadline_aborts_laggard_and_marks_late_answer(tmp_path, monkeypatch):
    from invarlock.workflows import continuous

    path, trust, key = setup_plan(tmp_path, "analysis", 1)
    tick = [0]
    monkeypatch.setattr(
        continuous,
        "time",
        SimpleNamespace(monotonic_ns=lambda: tick[0] * 1_000_000_000),
    )

    def step(engine, req):
        tick[0] += 300

    machines = install(monkeypatch, step)
    work = tmp_path / "journal"
    result = collect(path, trust, key, work, "subject")
    assert result["scheduler"]["timed_out"] == 2
    assert len(machines[0].aborts[0]) == 1
    for checkpoint in work.glob("*.json"):
        row = read(checkpoint)["body"]["rows"][0]
        assert row["answer"] is None and row["stop"] == "timeout"
        assert row["events"][0]["reply"]["elapsed_ms"] >= 300000


def test_terminal_commit_before_next_turn_count(tmp_path, monkeypatch):
    path, trust, key = setup_plan(tmp_path, count=1)

    def interrupt(engine, req):
        def emit():
            replies = []
            for n, i in enumerate(list(engine.active)):
                tokens = engine.active.pop(i)["prompt_token_ids"]
                choice = SimpleNamespace(
                    text='{"call":"get","key":"requested"}' if not n else "done",
                    token_ids=[2],
                    finish_reason="stop",
                )
                replies.append(
                    SimpleNamespace(
                        request_id=i,
                        finished=True,
                        prompt_token_ids=tokens,
                        outputs=[choice],
                    )
                )
            return replies

        engine.emit = emit

    install(monkeypatch, interrupt)
    old = DockerWorker.call

    def fail(self, sessions, op):
        if sessions[0].events:
            raise OSError("count interrupted")
        return old(self, sessions, op)

    monkeypatch.setattr(DockerWorker, "call", fail)
    work = tmp_path / "journal"
    with pytest.raises(OSError, match="count interrupted"):
        collect(path, trust, key, work, "subject")
    assert (work / "subject-000001.json").exists()
    assert not (work / "subject-000000.json").exists()


def test_worker_drain_and_forced_cleanup(monkeypatch):
    import subprocess

    engine = object.__new__(DockerWorker)
    engine.name = "fixture"
    engine.process = SimpleNamespace(stdin=None, stdout=None, wait=lambda **opts: 9)
    with pytest.raises(ValueError, match="drain"):
        engine.close(force=False)
    engine.close(force=True)

    def timeout(**opts):
        if opts:
            raise subprocess.TimeoutExpired("test", 15)
        return 9

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    engine.process.wait = timeout
    engine.process.kill = lambda: None
    with pytest.raises(TimeoutError):
        engine.close(force=False)


def test_interleaved_state_and_history_bound_replay(tmp_path, monkeypatch):
    from invarlock.workflows.schedule import jobs, session

    path, trust, key = setup_plan(tmp_path, count=1)
    plan = read(path)
    prompts = {}
    trajectories = {}

    def step(engine, req):
        for job in req["add"]:
            # The two initial states must not cross the worker boundary.
            assert set(job) == {"id", "scope", "messages", "rendered"}
            messages = json.loads(encode(job["messages"]))
            prompts[job["id"]] = messages
            history = trajectories.setdefault(job["scope"], [])
            history.append(job["id"])

        def emit():
            key = next(reversed(engine.active))
            messages = prompts[key]
            if messages[-1]["content"].startswith("{"):
                value = json.loads(messages[-1]["content"])["observation"]
                text = (
                    json.dumps({"call": "set", "key": "confirmed", "value": value})
                    if value
                    else "done"
                )
            else:
                text = '{"call":"get","key":"requested"}'
            choice = SimpleNamespace(text=text, token_ids=[1], finish_reason="stop")
            return [
                SimpleNamespace(
                    request_id=key,
                    prompt_token_ids=engine.active.pop(key)["prompt_token_ids"],
                    finished=True,
                    outputs=[choice],
                )
            ]

        engine.emit = emit

    machines = install(monkeypatch, step)
    work = tmp_path / "journal"
    collect(path, trust, key, work, "baseline")
    result = collect(path, trust, key, work, "subject")
    assert result["scheduler"]["peak_requests"] == 2
    assert len(trajectories) == 2 and len(prompts) == 6
    a, b = trajectories.values()
    assert prompts[a[0]] == prompts[b[0]]
    assert prompts[a[1]] != prompts[b[1]]
    salts = {key: job["cache_salt"] for key, job, _ in machines[0].adds}
    assert len({salts[k] for k in a}) == len({salts[k] for k in b}) == 1
    assert salts[a[0]] != salts[b[0]]
    rows = [read(p)["body"]["rows"][0] for p in sorted(work.glob("subject-*.json"))]
    assert rows[0]["state"]["confirmed"] != rows[1]["state"]["confirmed"]
    assert all(
        row["answer"] == "done"
        and row["state"]["confirmed"] == row["state"]["requested"]
        for row in rows
    )
    rows[0]["events"][0]["reply"] = rows[1]["events"][0]["reply"]
    with pytest.raises(ValueError, match="request identity"):
        session(plan, "subject", jobs(plan, "subject", {})[0]).replay(rows[0])
    out = tmp_path / "out"
    assert publish(path, trust, key, work, out) == verify(out, trust)


def test_continuous_judge_repetitions_and_resume(tmp_path, monkeypatch):
    path, trust, key = setup_plan(tmp_path, "writing", 1, "judge")
    work = tmp_path / "journal"
    for role in ("baseline", "subject"):
        collect(path, trust, key, work, role)

    def step(engine, req):
        def emit():
            key = next(reversed(engine.active))
            choice = SimpleNamespace(
                text='{"rating":1}', token_ids=[1], finish_reason="stop"
            )
            return [
                SimpleNamespace(
                    request_id=key,
                    prompt_token_ids=engine.active.pop(key)["prompt_token_ids"],
                    finished=True,
                    outputs=[choice],
                )
            ]

        engine.emit = emit

    machines = install(monkeypatch, step)
    part = collect(path, trust, key, work, "judge", max_batches=3)
    assert not part["complete"] and part["records"] == 3
    final = collect(path, trust, key, work, "judge")
    assert final["complete"] and final["records"] == 8
    assert [len(m.adds) for m in machines] == [3, 5]
    assert len({j["cache_salt"] for m in machines for _, j, _ in m.adds}) == 8
    out = tmp_path / "out"
    assert publish(path, trust, key, work, out) == verify(out, trust)


def test_wide_cancellations_reduce_the_first_admission_limit():
    from invarlock.workflows.continuous import PAGE_LIMIT, _first_job_limit

    assert _first_job_limit({}) == PAGE_LIMIT
    abort = {digest(i): "cancelled" for i in range(128)}
    frame = {"op": "tick", "add": [], "cancel": list(abort)}
    allowance = _first_job_limit(abort)
    assert allowance == PAGE_LIMIT - len(encode(frame)) < PAGE_LIMIT - 4096


def test_live_credits_survive_empty_steps_and_refill(tmp_path, monkeypatch):
    from invarlock.workflows.continuous import Controls, Turn

    path, trust, key = setup_plan(tmp_path, selection="analysis", count=2)
    plan = read(path)
    plan["subject"].update(context=64, batch_tokens=64, output=8)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    reads = []
    original = Turn.budget

    def observe(turn):
        reads.append(turn.session.identifier)
        return original.__get__(turn)

    monkeypatch.setattr(Turn, "budget", property(observe))
    during_decode = []
    visited = []

    class Cancellations(set):
        def __contains__(self, slot):
            visited.append(slot)
            return super().__contains__(slot)

    monkeypatch.setattr(Controls, "poll", lambda self: (False, Cancellations()))

    def step(engine, req):
        if not req["add"] and engine.steps <= 20:
            during_decode.append(len(reads))
            # Both live sessions need cancellation checks. Unstarted
            # waiters cannot acquire a slot until a live turn finishes.
            assert len(set(visited)) == 2
        visited.clear()
        engine.emit = (lambda: []) if engine.steps < 20 else None

    machines = install(monkeypatch, step, render=lambda messages: [1] * 24)
    result = collect(path, trust, key, tmp_path / "work", "subject")
    assert result["complete"] and len(machines[0].adds) == 4
    assert result["scheduler"]["peak_reserved_tokens"] == 64
    assert len(during_decode) >= 2 and len(set(during_decode)) == 1


def test_context_growth_and_credit_limit(tmp_path, monkeypatch):
    from invarlock.workflows.contracts import effective_batch_size

    path, trust, key = setup_plan(tmp_path, count=1)
    plan = read(path)
    model = plan["subject"]
    assert effective_batch_size({**model, "batch_size": 64}, {"bytes": 1048576}) == 2
    model.update(context=1027, batch_tokens=1027)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))

    def step(engine, req):
        def emit():
            key = next(iter(engine.active))
            choice = SimpleNamespace(
                text='{"call":"get","key":"requested"}',
                token_ids=[1],
                finish_reason="stop",
            )
            return [
                SimpleNamespace(
                    request_id=key,
                    prompt_token_ids=engine.active.pop(key)["prompt_token_ids"],
                    finished=True,
                    outputs=[choice],
                )
            ]

        engine.emit = emit

    machines = install(monkeypatch, step)
    work = tmp_path / "work"
    result = collect(path, trust, key, work, "subject")
    assert result["scheduler"]["peak_requests"] == 1
    assert len(machines[0].adds) == 2
    assert all(
        read(p)["body"]["rows"][0]["stop"] == "context"
        for p in work.glob("subject-*.json")
    )


def test_control_changed_during_lookahead(tmp_path, monkeypatch):
    path, trust, key = setup_plan(tmp_path, "analysis", 1)
    machines = install(monkeypatch)
    original = DockerWorker.call
    control = tmp_path / "control"
    doc = {"plan": read(trust)["plan"], "role": "subject", "cancel": [], "drain": False}
    control.write_bytes(encode(doc))

    def hold(self, sessions, op):
        control.write_bytes(encode({**doc, "drain": True}))
        return original(self, sessions, op)

    monkeypatch.setattr(DockerWorker, "call", hold)
    result = collect(path, trust, key, tmp_path / "work", "subject", control=control)
    assert not result["complete"] and not result["records"] and not machines[0].adds


def test_cancel_between_tool_turns(tmp_path, monkeypatch):
    path, trust, key = setup_plan(tmp_path, count=1)
    control = tmp_path / "control"
    doc = {"plan": read(trust)["plan"], "role": "subject", "cancel": [], "drain": False}
    control.write_bytes(encode(doc))

    def step(engine, req):
        def emit():
            key = next(iter(engine.active))
            choice = SimpleNamespace(
                text='{"call":"get","key":"requested"}',
                token_ids=[1],
                finish_reason="stop",
            )
            control.write_bytes(
                encode(
                    {**doc, "cancel": ["actions/t0-case0/v0", "actions/t0-case0/v1"]}
                )
            )
            return [
                SimpleNamespace(
                    request_id=key,
                    prompt_token_ids=engine.active.pop(key)["prompt_token_ids"],
                    finished=True,
                    outputs=[choice],
                )
            ]

        engine.emit = emit

    machines = install(monkeypatch, step)
    work = tmp_path / "work"
    result = collect(path, trust, key, work, "subject", control=control)
    assert result["complete"] and result["scheduler"]["cancelled"] == 2
    assert len(machines[0].adds) == 2 and len(machines[0].aborts[0]) == 1
    row = read(work / "subject-000000.json")["body"]["rows"][0]
    assert row["stop"] == "cancelled" and len(row["events"]) == 2 and not row["writes"]


@pytest.mark.parametrize("compact", [False, True])
def test_continuous_capacity(tmp_path, monkeypatch, compact):
    """Set INVARLOCK_FULL_CONTINUOUS=1 for all 4,032 simulated sessions."""
    import os

    full = os.getenv("INVARLOCK_FULL_CONTINUOUS") == "1"
    path, trust, key = generate(tmp_path, full=full, batch_size=16)
    plan = read(path)
    scripts = {}
    for role in ("baseline", "subject", "judge"):
        use_simulated_engine(plan[role])
        for slot, replies in read(tmp_path / f"{role}.json").items():
            scripts[digest([role, slot])] = iter(replies)
    plan["run_id"] = "simulated-continuous"
    if compact:
        plan["checkpoint_encoding"] = "replies-v1"
        plan["limits"]["bytes"] = 32768
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    answers = {}

    def step(engine, req):
        for job in req["add"]:
            answers[job["id"]] = next(scripts[job["scope"]])

        def emit():
            # Leave the first request running during refill. Return simultaneous
            # completions out of order, then drain the final straggler.
            result = []
            for key in list(reversed(engine.active))[: max(1, len(engine.active) // 2)]:
                text = answers.pop(key)
                choice = SimpleNamespace(
                    text=text, token_ids=[1] * len(text.split()), finish_reason="stop"
                )
                result.append(
                    SimpleNamespace(
                        request_id=key,
                        prompt_token_ids=engine.active.pop(key)["prompt_token_ids"],
                        finished=True,
                        outputs=[choice],
                    )
                )
            return result

        engine.emit = emit

    def render(messages):
        return [1] * sum(2 + len(m["content"].split()) for m in messages)

    machines = install(monkeypatch, step, render=render)
    cli = ["evaluate", path, "--workflow-trust", trust]
    check = invoke(*cli, "--preflight")
    assert check["sessions"] == (4032 if full else 28)
    assert check["trials"] == (2304 if full else 16)
    cli.extend(["--signing-key", key, "--workflow-stage"])
    for role in ("baseline", "subject", "checks", "judge"):
        result = invoke(*cli, role)
        assert result["complete"]
        if role != "checks":
            assert result["records"] == (
                check["trials"] if role == "judge" else check["pairs"]
            )
            stats = result["scheduler"]
            assert stats["peak_requests"] == min(16, result["records"])
            assert stats["peak_reserved_tokens"] <= plan[role]["batch_tokens"]
    assert not answers and all(list(it) == [] for it in scripts.values())
    assert len(machines) == 3 and all(not machine.active for machine in machines)
    result = invoke(*cli, "publish")
    assert result["verified"] and result["policy_result"] == "pass"
    assert invoke("verify", tmp_path / "evidence", "--trust-profile", trust) == result
    assert len(result["workflows"]) == 7
