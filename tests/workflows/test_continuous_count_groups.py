"""Continuous tokenizer exchanges must leave admission and replay unchanged."""

from types import SimpleNamespace

import pytest

from invarlock.runtime_providers import vllm_steps
from invarlock.workflows import collect, continuous, expectations, publish, verify
from invarlock.workflows.contracts import digest, encode, read
from invarlock.workflows.providers import DockerWorker
from invarlock.workflows.schedule import jobs, session
from tests.workflows.test_continuous import install, setup_plan


def plan_for(root, kind="actions", scenarios=16, width=16):
    path, trust, key = setup_plan(root, kind, scenarios)
    plan = read(path)
    plan["subject"].update(batch_size=width, batch_tokens=65536)
    plan["limits"]["bytes"] = 16384
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    return path, trust, key


def simultaneous(root, seen):
    scripts = {
        digest(["subject", case]): iter(replies)
        for case, replies in read(root / "subject.json").items()
    }
    replies = {}

    def step(engine, request):
        seen.append([job["id"] for job in request["add"]])
        for job in request["add"]:
            assert set(job) == {"messages", "scope", "id", "rendered"}
            replies[job["id"]] = next(scripts[job["scope"]])

        def emit():
            outputs = []
            for key in reversed(list(engine.active)):
                choice = SimpleNamespace(
                    text=replies.pop(key), token_ids=[1], finish_reason="stop"
                )
                outputs.append(
                    SimpleNamespace(
                        request_id=key,
                        prompt_token_ids=engine.active.pop(key)["prompt_token_ids"],
                        outputs=[choice],
                        finished=True,
                    )
                )
            return outputs

        engine.emit = emit

    return step


def count_log(monkeypatch, hook=None):
    sizes = []
    old = DockerWorker.call

    def count(self, sessions, op):
        assert op == "count"
        sizes.append(len(sessions))
        rows = old(self, sessions, op)
        if hook:
            hook(sessions, rows)
        return rows

    monkeypatch.setattr(DockerWorker, "call", count)
    return sizes


def test_opening_and_continuation_groups_preserve_order_and_history(
    tmp_path, monkeypatch
):
    path, trust, key = plan_for(tmp_path)
    clock = SimpleNamespace(monotonic_ns=lambda: 1_000_000_000)
    monkeypatch.setattr(continuous, "time", clock)
    monkeypatch.setattr(vllm_steps, "time", clock)
    ticks = []
    install(monkeypatch, simultaneous(tmp_path, ticks))
    sizes = count_log(monkeypatch)
    work = tmp_path / "grouped"
    collect(path, trust, key, work, "baseline")
    result = collect(path, trust, key, work, "subject")
    assert sizes == [32] + [16] * 6
    assert result["complete"] and result["scheduler"]["peak_requests"] == 16
    out = tmp_path / "evidence"
    assert publish(path, trust, key, work, out) == verify(out, trust)

    # Repeat one request per count frame with the same reversed completions.
    singleton_ticks = []
    sizes.clear()
    install(monkeypatch, simultaneous(tmp_path, singleton_ticks))
    monkeypatch.setattr(continuous, "count_groups", lambda items: ([s] for s in items))
    reference = tmp_path / "single"
    single = collect(path, trust, key, reference, "subject")
    assert sizes == [1] * 128
    assert ticks == singleton_ticks
    assert result["scheduler"] == single["scheduler"]
    for f in reference.glob("subject-*.json"):
        assert read(work / f.name)["body"]["rows"] == read(f)["body"]["rows"]


@pytest.mark.parametrize("corrupt", ["short", "extra", "bool", "overflow"])
def test_malformed_group_stops_before_admission(tmp_path, monkeypatch, corrupt):
    path, trust, key = plan_for(tmp_path, "analysis", 2)
    machines = install(monkeypatch)

    def bad_group(sessions, rows):
        if len(sessions) == 1:
            return
        if corrupt == "short":
            rows.pop()
        elif corrupt == "extra":
            rows.append(rows[-1])
        else:
            rows[-1]["input_tokens"] = True if corrupt == "bool" else 10**7

    count_log(monkeypatch, bad_group)
    journal = tmp_path / "journal"
    with pytest.raises(ValueError, match="count"):
        collect(path, trust, key, journal, "subject")
    assert not machines[0].adds and not list(journal.iterdir())


def test_reordered_rendered_counts_cannot_cross_sessions(tmp_path, monkeypatch):
    path, trust, key = plan_for(tmp_path, "analysis", 1)
    machines = install(
        monkeypatch,
        render=lambda messages: [int(digest(messages)[7:14], 16)],
    )

    def swap(sessions, rows):
        assert len(rows) == 2 and rows[0]["rendered"] != rows[1]["rendered"]
        rows.reverse()

    count_log(monkeypatch, swap)
    journal = tmp_path / "journal"
    with pytest.raises(ValueError, match="rendered prompt changed"):
        collect(path, trust, key, journal, "subject")
    assert not machines[0].adds and not list(journal.glob("*.json"))
    assert len(list(journal.glob("*.start"))) == 2


def test_drain_between_groups_suppresses_further_lookahead(tmp_path, monkeypatch):
    path, trust, key = plan_for(tmp_path, "analysis", 64, 64)
    control = tmp_path / "control"
    doc = {"plan": read(trust)["plan"], "role": "subject", "cancel": [], "drain": False}
    control.write_bytes(encode(doc))
    machines = install(monkeypatch)

    def hold(sessions, rows):
        control.write_bytes(encode({**doc, "drain": True}))

    sizes = count_log(monkeypatch, hold)
    journal = tmp_path / "journal"
    result = collect(path, trust, key, journal, "subject", control=control)
    assert sizes == [64] and not machines[0].adds
    assert not result["complete"] and not list(journal.iterdir())


def test_mixed_count_frames_and_token_credits(tmp_path, monkeypatch):
    from invarlock.workflows import count_groups

    path, trust, key = plan_for(tmp_path, "analysis", 2, 2)
    plan = read(path)
    plan["subject"].update(context=64, output=8, batch_tokens=64)
    prompts = ['"\n' * 30, "large", "\x01", "overflow"]
    lengths = dict(zip(prompts, [40, 42, 4, 60], strict=True))
    cases = jobs(plan, "subject", {})
    for item, prompt in zip(cases, prompts, strict=True):
        item["case"]["prompt"] = prompt
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))

    def size(items):
        return len(encode({"op": "count", "messages": [s.messages for s in items]}))

    # Match the frame boundary exactly, including escaped bytes and delimiters.
    limit = size([session(plan, "subject", j) for j in cases[:2]])
    monkeypatch.setattr(count_groups, "PAGE_LIMIT", limit)
    scopes = []
    install(
        monkeypatch,
        lambda engine, req: scopes.extend(a["scope"] for a in req["add"]),
        render=lambda messages: [1] * lengths[messages[-1]["content"]],
    )

    def bounded(sessions, rows):
        assert size(sessions) <= limit

    sizes = count_log(monkeypatch, bounded)
    journal = tmp_path / "journal"
    result = collect(path, trust, key, journal, "subject")
    # One isolated confirmation for the non-generated overflow response.
    assert sizes == [2, 2, 1]
    assert scopes == [digest(["subject", cases[i]["id"]]) for i in (0, 2, 1)]
    assert result["complete"] and result["scheduler"]["peak_reserved_tokens"] == 60
    assert read(journal / "subject-000003.json")["body"]["rows"][0]["stop"] == "context"


def test_cancel_unstarted_items_between_frames(tmp_path, monkeypatch):
    from invarlock.workflows import count_groups

    path, trust, key = plan_for(tmp_path, "analysis", 3, 3)
    plan = read(path)
    slots = [j["id"] for j in jobs(plan, "subject", {})]
    monkeypatch.setattr(count_groups, "_MAX_COUNTS", 2)
    control = tmp_path / "control"
    doc = {"plan": read(trust)["plan"], "role": "subject", "cancel": [], "drain": False}
    control.write_bytes(encode(doc))
    install(monkeypatch)
    counted = []

    def cancel(sessions, rows):
        counted.extend(s.identifier for s in sessions)
        control.write_bytes(encode({**doc, "cancel": slots[1:4]}))

    sizes = count_log(monkeypatch, cancel)
    journal = tmp_path / "journal"
    result = collect(path, trust, key, journal, "subject", control=control)
    assert sizes == [2, 2] and counted == slots[:2] + slots[4:]
    assert result["records"] == 3 and not result["complete"]
    assert not any((journal / f"subject-{i:06d}.1.start").exists() for i in (1, 2, 3))


@pytest.mark.parametrize("reason", ["cancelled", "timeout"])
@pytest.mark.parametrize("swapped", [False, True])
def test_count_wait_inside_session_deadline(tmp_path, monkeypatch, reason, swapped):
    path, trust, key = plan_for(tmp_path, scenarios=2, width=2)
    control = tmp_path / "control"
    doc = {"plan": read(trust)["plan"], "role": "subject", "cancel": [], "drain": False}
    control.write_bytes(encode(doc))
    now = [0]
    monkeypatch.setattr(
        continuous, "time", SimpleNamespace(monotonic_ns=lambda: now[0] * 1_000_000_000)
    )
    machines = install(
        monkeypatch,
        simultaneous(tmp_path, []),
        render=lambda messages: [int(digest(messages)[7:14], 16)],
    )

    def stop(sessions, rows):
        # The first read is shared. The second reveals different values.
        if len(sessions) == 2 and len(sessions[0].events) == 2:
            assert rows[0]["rendered"] != rows[1]["rendered"]
            if swapped:
                rows.reverse()
            cancel = [s.identifier for s in sessions]
            if reason == "timeout":
                now[0] += 301
                cancel = []
            control.write_bytes(encode({**doc, "drain": True, "cancel": cancel}))

    sizes = count_log(monkeypatch, stop)
    journal = tmp_path / "journal"
    if swapped:
        with pytest.raises(ValueError, match="count differs from grouped result"):
            collect(path, trust, key, journal, "subject", control=control)
        assert sizes == [4, 2, 2, 1] and len(machines[0].adds) == 4
        assert not list(journal.glob("*.json"))
        assert len(list(journal.glob("*.start"))) == 2
        return
    result = collect(path, trust, key, journal, "subject", control=control)
    assert sizes == [4, 2, 2, 1, 1] and len(machines[0].adds) == 4
    assert not result["complete"] and result["records"] == 2
    for f in journal.glob("*.json"):
        row = read(f)["body"]["rows"][0]
        assert row["stop"] == reason and not row["writes"]


@pytest.mark.parametrize("reason", ["cancelled", "timeout"])
@pytest.mark.parametrize("changed", [False, True])
def test_live_abort_checks_prompt_count(tmp_path, monkeypatch, reason, changed):
    path, trust, key = plan_for(tmp_path, "analysis", 1, 2)
    control = tmp_path / "control"
    doc = {"plan": read(trust)["plan"], "role": "subject", "cancel": [], "drain": False}
    control.write_bytes(encode(doc))
    now = [0]
    monkeypatch.setattr(
        continuous, "time", SimpleNamespace(monotonic_ns=lambda: now[0])
    )

    def interrupt(engine, req):
        if not engine.steps:
            # The second slot finishes first. The first remains live.
            if reason == "cancelled":
                doc["cancel"] = ["analysis/t0-case0/v0"]
                control.write_bytes(encode(doc))
            else:
                now[0] = 301_000_000_000

    def alter(sessions, rows):
        if changed and len(sessions) == 2:
            # Same rendered token digest, incorrect length.
            rows[0]["input_tokens"] += 1

    machines = install(monkeypatch, interrupt)
    count_log(monkeypatch, alter)
    journal = tmp_path / "journal"
    first = journal / "subject-000000.json"
    if changed:
        with pytest.raises(ValueError, match="count differs"):
            collect(path, trust, key, journal, "subject", control=control)
        assert not first.exists()
        assert (journal / "subject-000000.1.start").exists()
    else:
        assert collect(path, trust, key, journal, "subject", control=control)[
            "complete"
        ]
        assert read(first)["body"]["rows"][0]["stop"] == reason
    assert machines[0].aborts == [[machines[0].adds[0][0]]]
