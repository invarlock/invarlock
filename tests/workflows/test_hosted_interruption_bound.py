"""An interrupted service cohort must fit the original checkpoint reservation."""

import json
import socket
from base64 import b64decode

import pytest

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.workflows import hosted_transport, schedule, storage, volumes
from invarlock.workflows.contracts import authenticate, digest, encode, read
from tests.workflows.test_hosted_interruption import _response
from tests.workflows.test_hosted_journey import _offline, _permit, _save
from tests.workflows.test_hosted_preflight import _service
from tests.workflows.test_volumes import volumes as packaging


@pytest.mark.parametrize("earlier_fault", [False, True])
def test_duplicate_on_last_turn_of_full_service_page(
    tmp_path, monkeypatch, earlier_fault
):
    monkeypatch.setattr(socket.socket, "connect", _offline)
    monkeypatch.setattr(socket, "getaddrinfo", _offline)
    monkeypatch.setattr(hosted_transport, "check_access", lambda _: None)
    width = 16 if earlier_fault else 2
    path, trust, key = generate(
        tmp_path, selection=["actions"], variants=width, batch_size=width, compact=True
    )
    plan = read(path)
    plan["limits"].update(attempts=1, unresolved="stop", turns=64, calls=63)
    model = plan["subject"]
    _service(model)
    model.update(context=65536, batch_tokens=width * 65536)
    model["settings"]["max_request_bytes"] = 65536
    model["artifact"] = digest(model["settings"])
    (workflow,) = plan["workflows"]
    (scenario,) = workflow["scenarios"]
    workflow["id"] = "w" * 96
    scenario["id"] = "s" * 96
    for i, variant in enumerate(scenario["variants"]):
        variant.update(id=f"v{i:095d}", prompt=f"{i} Read the requested value.")
    jobs = schedule.jobs(plan, "subject", {})
    assert all(len(j["id"]) == 290 for j in jobs)
    bound = storage.reserve(plan, "subject", jobs)
    plan["packaging"] = packaging(2 * bound)
    assert list(schedule.pages(plan, "subject", jobs)) == [jobs]
    plan["limits"]["journal_bytes"] = storage.project(plan)["projected_journal_bytes"]
    _save(path, trust, plan)
    permit = _permit(path, "subject", max_calls=64 * width)

    # Force Base64 with a padded quantum on each turn, filling each good slot.
    call = '{"call":"get","key":"requested"}'.rjust(125, "\t")
    answer = "\0" * (plan["limits"]["bytes"] - 63 * len(call))
    assert answer
    rejected = {width - 1: "rejected"}
    if earlier_fault:
        rejected.update({1: "invalid_response", 2: "rejected", 3: "rejected"})

    def post(service, body, **kwargs):
        messages = json.loads(body)["messages"]
        slot = int(messages[1]["content"].split()[0])
        turn = len(messages) // 2
        text, finish = call, "stop"
        if turn == 64:
            text = "discarded-service-text" if slot in rejected else answer
            if slot == width - 1:
                slot = 0  # Duplicate the first completion in this cohort.
            elif slot == 1:
                finish = "content_filter"
            elif slot == 3:
                text = text.ljust(len(answer) + 1)
        result = json.loads(_response(text, finish))
        result["id"] = f"raw-completion-{turn}-{slot}".ljust(256, "x")
        if turn == 64 and slot == 2:
            usage = result["usage"]
            tokens = len(body) + model["settings"]["input_overhead"] + 1
            usage.update(
                prompt_tokens=tokens, total_tokens=tokens + usage["completion_tokens"]
            )
        return encode(result)

    monkeypatch.setattr(hosted_transport, "post", post)
    journal = tmp_path / "journal"
    error = (
        "invalid assistant completion"
        if earlier_fault
        else "repeated service completion"
    )
    with pytest.raises(ValueError, match=error):
        workflows.collect(path, trust, key, journal, "subject", service=permit)
    assert not list(journal.glob("*.json"))
    interrupted = journal / "subject-000000.interrupted"
    raw = interrupted.read_bytes()
    assert len(raw) <= bound == volumes.page_limit(plan)
    assert b"raw-completion-" not in raw
    entries = authenticate(read(interrupted), read(trust)["signer"])["entries"]
    assert len(entries) == 64 * width
    for index, entry in enumerate(entries):
        turn, slot = divmod(index, width)
        assert entry["id"] == jobs[slot]["id"] and entry["turn"] == turn + 1
        if turn == 63 and slot in rejected:
            assert entry["status"] == rejected[slot] and entry["reply"] is None
        else:
            assert entry["status"] == "observed"
            expected = call if turn < 63 else answer
            assert (
                b64decode(entry["reply"]["text_b64"], validate=True)
                == expected.encode()
            )
    assert b"discarded-service-text" not in raw
