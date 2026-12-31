"""Hosted transport concurrency inside a single signed collection page."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import pytest

from invarlock import workflows
from invarlock.workflows import hosted, hosted_transport, hosted_wire, schedule, storage
from invarlock.workflows.contracts import authenticate, digest, read, sha256_digest
from tests.workflows import test_hosted_journey as journey

request_files = journey.request_files


def _check_admission(files: journey.RequestFiles):
    path, trust, _, journal = files
    plan = read(path)
    marker = journal / "subject-000000.1.start"
    assert list(journal.glob("*.start")) == [marker]
    attempt = authenticate(read(marker), read(trust)["signer"])
    assert attempt["attempt"] == 1 and attempt["plan"] == digest(plan)
    assert attempt["binding"] == digest(
        {
            "format": storage.REPLIES,
            "plan": digest(plan),
            "role": "subject",
            "index": 0,
            "jobs": digest(schedule.jobs(plan, "subject", {})[:2]),
            "receipt": hosted.receipt(plan["subject"]),
        }
    )
    return attempt


@pytest.mark.parametrize("failure", ["missing usage", "duplicate completion"])
def test_failed_cohort_drains_before_return_and_cannot_restart(
    request_files: journey.RequestFiles, monkeypatch, failure
):
    path, _, _, journal = request_files
    permit = journey._permit(path, "subject")
    duplicate = failure == "duplicate completion"
    exchanges = journey._install_service(
        monkeypatch,
        fail_at=None if duplicate else 1,
        repeat_at=2 if duplicate else None,
    )
    respond = hosted_transport.post
    fixed_done, peer_started, release_peer = Event(), Event(), Event()
    calls = []

    def post(service, body, **limits):
        assert (journal / "subject-000000.1.start").exists()
        messages = json.loads(body)["messages"]
        calls.append(body)
        if messages[1]["content"].startswith("Count"):
            assert peer_started.wait(5)
            response = respond(service, body, **limits)
            fixed_done.set()
            return response
        peer_started.set()
        assert release_peer.wait(5)
        return respond(service, body, **limits)

    monkeypatch.setattr(hosted_transport, "post", post)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            workflows.collect, *request_files, "subject", service=permit
        )
        try:
            assert fixed_done.wait(5)
            _check_admission(request_files)
            # The first reply may already be invalid. The peer is still in flight.
            with pytest.raises(TimeoutError):
                future.result(timeout=0.1)
        finally:
            release_peer.set()
        error = "repeated service completion" if duplicate else "invalid service usage"
        with pytest.raises(ValueError, match=error):
            future.result(timeout=5)

    assert len(calls) == len(exchanges) == 2
    plan = read(path)
    assert sorted(calls) == sorted(
        hosted_wire.request(
            plan["subject"], schedule.session(plan, "subject", job).messages
        )
        for job in schedule.jobs(plan, "subject", {})[:2]
    )
    assert not list(journal.glob("*.json"))
    before = journey._snapshot(journal)
    with pytest.raises(ValueError, match="uncertain admission|retry allowance"):
        workflows.collect(*request_files, "subject", service=permit)
    assert len(calls) == 2 and journey._snapshot(journal) == before


@pytest.mark.parametrize("tight", [True, False], ids=["serialized", "parallel"])
def test_active_reserve_rechecked_after_tool_turns_and_replayed_in_plan_order(
    request_files: journey.RequestFiles, monkeypatch, tight
):
    path, trust, _, journal = request_files
    plan = read(path)
    plan["workflows"].reverse()  # The two tool variants share one admission.
    model = plan["subject"]
    jobs = schedule.jobs(plan, "subject", {})
    opening = schedule.session(plan, "subject", jobs[0]).messages
    reserve = hosted_wire.admission(model, opening)["input_tokens"] + model["output"]
    if tight:
        model.update(batch_tokens=2 * reserve, context=2 * reserve)
    journey._save(path, trust, plan)
    permit = journey._permit(path, "subject")
    exchanges = journey._install_service(monkeypatch)
    respond = hosted_transport.post
    pair = Barrier(2, timeout=5)
    blue_done = Event()
    turns = []

    def post(service, body, **limits):
        messages = json.loads(body)["messages"]
        turns.append(len(messages))
        if len(messages) == 2 or not tight:
            pair.wait()
        if len(messages) == 4 and not tight:
            # Finish the second variant first, despite the canonical plan order.
            if json.loads(messages[-1]["content"])["observation"] == "blue":
                response = respond(service, body, **limits)
                blue_done.set()
                return response
            assert blue_done.wait(5)
        return respond(service, body, **limits)

    monkeypatch.setattr(hosted_transport, "post", post)
    partial = workflows.collect(
        *request_files, "subject", service=permit, max_batches=1
    )
    assert not partial["complete"] and partial["records"] == 2
    assert partial["attempts"]["subject"] == {"batches": 1, "unresolved": 0}
    assert turns == ([2, 2, 4, 6, 4, 6] if tight else [2, 2, 4, 4, 6, 6])
    attempt = _check_admission(request_files)
    page = authenticate(read(journal / "subject-000000.json"), read(trust)["signer"])
    assert page["attempts"] == [
        {"attempt": 1, "started_ns": attempt["started_ns"], "status": "completed"}
    ]
    assert [r["id"] for r in page["rows"]] == [j["id"] for j in jobs[:2]]
    for row, value in zip(page["rows"], ("red", "blue"), strict=True):
        replies = row["replies"]
        assert json.loads(replies[1]["text"])["value"] == value
        for reply in replies:
            body, result, _ = exchanges.pop(reply["service"]["response"])
            assert reply["rendered"] == sha256_digest(body)
            assert reply["service"]["completion_id"] == digest(result["id"])
    assert not exchanges
    frozen = journey._snapshot(journal)
    monkeypatch.setattr(hosted_transport, "post", respond)
    replay = workflows.collect(*request_files, "subject", service=permit, max_batches=1)
    assert replay["complete"] and replay["records"] == 3
    assert replay["attempts"]["subject"] == {"batches": 2, "unresolved": 0}
    (last,) = exchanges.values()
    assert last[0] == hosted_wire.request(
        model, schedule.session(plan, "subject", jobs[2]).messages
    )
    assert frozen.items() <= journey._snapshot(journal).items()
