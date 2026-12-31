"""A faulted service page retains observations without becoming a checkpoint."""

import socket

import pytest

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.workflows import hosted_transport, hosted_wire
from invarlock.workflows.contracts import (
    authenticate,
    cases,
    digest,
    encode,
    read,
    sha256_digest,
)
from invarlock.workflows.providers import DockerWorker
from invarlock.workflows.sessions import opening, tool_messages
from tests.workflows.test_hosted_journey import _offline, _permit, _save, _snapshot
from tests.workflows.test_hosted_preflight import _service


def _response(text, finish):
    return encode(
        {
            "object": "chat.completion",
            "model": "example-model",
            "id": "raw-completion-id",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish,
                    "message": {"role": "assistant", "content": text},
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
        }
    )


@pytest.mark.parametrize("fault", ["transport_error", "invalid_response"])
@pytest.mark.parametrize("position", ["first", "last", "continuation"])
def test_fault_preserves_other_observations(tmp_path, monkeypatch, position, fault):
    monkeypatch.setattr(socket.socket, "connect", _offline)
    monkeypatch.setattr(socket, "getaddrinfo", _offline)
    monkeypatch.setattr(DockerWorker, "__init__", _offline)
    monkeypatch.setattr(hosted_transport, "check_access", lambda _: None)
    interactive = position == "continuation"
    path, trust, key = generate(
        tmp_path,
        selection=["actions" if interactive else "intake"],
        variants=1 if interactive else 2,
        batch_size=2,
        compact=True,
    )
    plan = read(path)
    plan["limits"].update(attempts=1, unresolved="stop")
    model = plan["subject"]
    _service(model)
    # Preserve a wrong answer just as faithfully as a useful intermediate call.
    text = '{"call":"get","key":"requested"}' if interactive else "{}"
    requests = []
    for slot, _, _, variant in cases(plan):
        variant["prompt"] = f"Complete task {variant['id']}."
        messages = opening(plan["template"], variant)
        requests.append((slot, 1, hosted_wire.request(model, messages)))
        if interactive:
            effect = {"ok": True, "observation": variant["initial"]["requested"]}
            messages.extend(tool_messages(text, effect))
            requests.append((slot, 2, hosted_wire.request(model, messages)))
    _save(path, trust, plan)
    permit = _permit(path, "subject")
    journal = tmp_path / "journal"
    files = path, trust, key, journal
    workflows.collect(*files, "baseline")
    failed = 0 if position == "first" else 1
    returned = _response(text, "stop")
    sent = []

    def post(service, body, **kwargs):
        sent.append(body)
        if body != requests[failed][2]:
            return returned
        if fault == "transport_error":
            raise ValueError("hosted service request failed or expired")
        return _response("filtered-private-content", "content_filter")

    monkeypatch.setattr(hosted_transport, "post", post)
    with pytest.raises(ValueError):
        workflows.collect(*files, "subject", service=permit)
    assert sorted(sent) == sorted(wire for _, _, wire in requests)
    assert not (journal / "subject-000000.json").exists()
    signer = read(trust)["signer"]
    start = authenticate(read(journal / "subject-000000.1.start"), signer)
    interrupted = journal / "subject-000000.interrupted"
    assert list(journal.glob("*.interrupted")) == [interrupted]
    raw = interrupted.read_bytes()
    assert b"filtered-private-content" not in raw and b"raw-completion-id" not in raw
    body = authenticate(read(interrupted), signer)
    entries = body["entries"]
    assert body == {
        "format": "invarlock/hosted-interruption-v1",
        "plan": digest(plan),
        "binding": start["binding"],
        "attempt": 1,
        "started_ns": start["started_ns"],
        "ended_ns": body["ended_ns"],
        "entries": entries,
        "signing_key_fingerprint": signer,
    }
    assert type(body["ended_ns"]) is int and body["ended_ns"] >= start["started_ns"]
    assert len(entries) == 2
    by_turn = {(entry["id"], entry["turn"]): entry for entry in entries}
    for i, (slot, turn, wire) in enumerate(requests):
        entry = by_turn[slot, turn]
        rendered = sha256_digest(wire)
        reply = None
        if i != failed:
            elapsed = entry["reply"]["elapsed_ms"]
            assert type(elapsed) is int and elapsed >= 0
            reply = {
                "rendered": rendered,
                "text": text,
                "finish": "stop",
                "input_tokens": 20,
                "output_tokens": 8,
                "elapsed_ms": elapsed,
                "service": {
                    "response": sha256_digest(returned),
                    "completion_id": digest("raw-completion-id"),
                },
            }
        assert entry == {
            "id": slot,
            "turn": turn,
            "rendered": rendered,
            "status": fault if i == failed else "observed",
            "reply": reply,
        }

    frozen = _snapshot(journal)
    monkeypatch.setattr(hosted_transport, "check_access", _offline)
    monkeypatch.setattr(hosted_transport, "post", _offline)
    with pytest.raises(ValueError):
        workflows.collect(*files, "subject", service=permit)
    evidence = tmp_path / "evidence"
    with pytest.raises((OSError, ValueError)):
        workflows.publish(*files, evidence)
    assert not evidence.exists() and _snapshot(journal) == frozen
