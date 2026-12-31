"""Quiet decode ticks must respect slot, token and transport limits."""

import pytest

from invarlock.workflows import collect, continuous, expectations
from invarlock.workflows.contracts import digest, encode, read
from invarlock.workflows.schedule import jobs
from tests.workflows.test_continuous import install, setup_plan


def test_token_blocked_waiters_sleep_until_credits_return(tmp_path, monkeypatch):
    path, trust, key = setup_plan(tmp_path, "analysis", 2)
    plan = read(path)
    plan["subject"].update(context=64, batch_tokens=64, output=8)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    slots = [j["id"] for j in jobs(plan, "subject", {})]
    polls = []
    reads = []
    scopes = []
    budget = continuous.Turn.budget

    def observe(turn):
        reads.append(turn.session.identifier)
        return budget.__get__(turn)

    monkeypatch.setattr(continuous.Turn, "budget", property(observe))
    control = tmp_path / "control"
    doc = {"plan": read(trust)["plan"], "role": "subject", "cancel": [], "drain": False}
    control.write_bytes(encode(doc))

    def step(engine, req):
        scopes.extend(j["scope"] for j in req["add"])
        if not req["add"] and not req["cancel"]:
            polls.append(len(reads))
        if engine.steps == 32:
            # Cancel the live turn and one unstarted waiter during decode.
            control.write_bytes(encode({**doc, "cancel": slots[:2]}))
        engine.emit = (lambda: []) if engine.steps <= 32 else None

    install(monkeypatch, step, render=lambda messages: [1] * 40)
    result = collect(path, trust, key, tmp_path / "work", "subject", control=control)
    assert result["scheduler"]["cancelled"] == 1
    assert result["scheduler"]["peak_reserved_tokens"] == 48
    assert scopes == [digest(["subject", slots[i]]) for i in (0, 2, 3)]
    assert len(polls) >= 3 and len(set(polls)) == 1


def test_frame_blocked_waiters_retry_without_completion(tmp_path, monkeypatch):
    path, trust, key = setup_plan(tmp_path, "analysis", 1)
    plan = read(path)
    for job in jobs(plan, "subject", {}):
        job["case"]["prompt"] = "x" * 5000
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    monkeypatch.setattr(continuous, "PAGE_LIMIT", 12000)
    ticks = []

    def step(engine, req):
        ticks.append(len(req["add"]))
        engine.emit = (lambda: []) if engine.steps == 0 else None

    install(monkeypatch, step)
    result = collect(path, trust, key, tmp_path / "work", "subject")
    assert result["complete"] and result["scheduler"]["peak_requests"] == 2
    assert ticks == [1, 1, 0]


def test_empty_tick_checks_all_live_ids_even_when_reordered():
    live = {"a": None, "b": None}
    frame = {"cancelled": [], "done": []}
    for active in (["a", "b"], ["b", "a"]):
        assert continuous._results({**frame, "active": active}, live, {}) == []
    for active in (["a"], ["a", "a"], ["a", "c"], "ab"):
        with pytest.raises(ValueError, match="lost or unexpected"):
            continuous._results({**frame, "active": active}, live, {})
    with pytest.raises(ValueError, match="cancellation acknowledgement"):
        continuous._results({**frame, "active": list(live)}, live, {"a": "cancelled"})


@pytest.mark.parametrize("expire", [False, True])
def test_waiting_tool_turn_keeps_deadline_without_waking_openings(
    tmp_path, monkeypatch, expire
):
    from types import SimpleNamespace

    path, trust, key = setup_plan(tmp_path, "actions", 2)
    plan = read(path)
    plan["subject"].update(context=64, batch_tokens=64, output=8)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    slots = [job["id"] for job in jobs(plan, "subject", {})]
    visited, quiet = [], []
    ticks = 0
    now = [1]
    start = iter([0])  # Start the tool session one second before its peer.
    clock = SimpleNamespace(monotonic_ns=lambda: next(start, now[0]) * 1_000_000_000)
    monkeypatch.setattr(continuous, "time", clock)

    class Cancellations(set):
        def __contains__(self, slot):
            visited.append(slot)
            return super().__contains__(slot)

    monkeypatch.setattr(
        continuous.Controls, "poll", lambda self: (False, Cancellations())
    )

    def step(engine, req):
        nonlocal ticks
        ticks += 1

        def tool():
            ident = next(iter(engine.active))
            choice = SimpleNamespace(
                text='{"call":"get","key":"requested"}',
                token_ids=[1],
                finish_reason="stop",
            )
            return [
                SimpleNamespace(
                    request_id=ident,
                    prompt_token_ids=engine.active.pop(ident)["prompt_token_ids"],
                    finished=True,
                    outputs=[choice],
                )
            ]

        if ticks == 1:
            engine.emit = tool
        elif ticks <= 17:
            engine.emit = lambda: []
            if ticks >= 3:
                quiet.append(set(visited))
            if expire and ticks == 17:
                now[0] = plan["limits"]["seconds"]
        else:
            engine.emit = None
        visited.clear()

    # The continuation requires 56 credits. Its live peer still holds 16.
    install(
        monkeypatch,
        step,
        render=lambda messages: [1] * (8 if len(messages) <= 2 else 48),
    )
    result = collect(path, trust, key, tmp_path / "work", "subject")
    assert result["complete"] and result["scheduler"]["timed_out"] == int(expire)
    assert len(quiet) == 15 and all(seen == set(slots[:2]) for seen in quiet)


def test_quiet_tick_bounds_deadlines_but_keeps_cancel_and_timeout_order(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from invarlock.workflows.providers import worker
    from invarlock.workflows.schedule import session

    path, _, _ = setup_plan(tmp_path, "analysis", 8)
    plan = read(path)
    limits, model = plan["limits"], plan["subject"]
    model.update(batch_size=16, batch_tokens=65536)
    pending = [session(plan, "subject", j) for j in jobs(plan, "subject", {})]
    # Later admissions may have shorter deadlines. Cancellation wins if
    # both stop reasons apply to the same session on the same tick.
    for s in pending[1:4]:
        s.limits = {**s.limits, "seconds": 1}
    now = 0
    reads = 0

    def clock():
        nonlocal reads
        reads += 1
        return now

    monkeypatch.setattr(continuous, "time", SimpleNamespace(monotonic_ns=clock))
    cancelled = set()
    controls = continuous.Controls(None, "", "subject", set())
    monkeypatch.setattr(controls, "poll", lambda: (False, cancelled))
    observed = []
    additions = []

    def step(engine, req):
        nonlocal reads, now
        if req["add"]:
            additions.extend(job["id"] for job in req["add"])
        elif engine.steps <= 32:
            observed.append(reads)
        reads = 0
        if engine.steps == 32:
            now = 1_000_000_000
            cancelled.update(pending[i].identifier for i in (2, 5))
        engine.emit = (lambda: []) if engine.steps <= 32 else None

    machines = install(monkeypatch, step)
    finished = []
    with worker(model, tmp_path, "subject", limits) as engine:
        stats = continuous.run(
            engine, model, pending, controls, lambda _: None, finished.append, limits
        )
    assert len(finished) == len(pending) == 16
    assert stats["cancelled"] == stats["timed_out"] == 2
    assert machines[0].aborts == [[additions[i] for i in (1, 2, 3, 5)]]
    assert [s.stop for s in finished[:4]] == [
        "timeout",
        "cancelled",
        "timeout",
        "cancelled",
    ]
    # One receipt timestamp and one bound per quiet interval.
    assert observed == [2] * 4
