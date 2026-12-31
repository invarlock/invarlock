"""Signed serial tool calls and interruption with an offline chat substitute."""

import json

import pytest

from invarlock import workflows
from invarlock.evidence_pack_publication import _load_private_key
from invarlock.workflows import hosted, hosted_transport, schedule, storage
from invarlock.workflows.contracts import (
    authenticate,
    digest,
    encode,
    read,
    sha256_digest,
    signed_bytes,
)
from tests.workflows import test_hosted_journey as journey
from tests.workflows.test_hosted_native import (
    FUNCTIONS,
    OPEN,
    RESULT,
    completion,
    native,
)

request_files = journey.request_files


@pytest.fixture
def files(request_files):
    path, trust, _, _ = request_files
    plan = read(path)
    plan.update(template="", baseline=native(), subject=native())
    plan["workflows"].pop(0)
    variants = plan["workflows"][0]["scenarios"][0]["variants"]
    variants.pop()
    case = variants[0]
    rule = {
        "name": "inspect",
        "arguments": {},
        "when": {},
        "set": {"checked": "yes"},
        "observation": {"available": True},
    }
    case.update(
        prompt=OPEN[0]["content"],
        initial={"checked": "no"},
        tools={
            "functions": FUNCTIONS,
            "simulator": {"kind": "table-v1", "rules": [rule]},
        },
    )
    case["grade"].update(goal=rule["set"], required_writes=["checked"])
    journey._save(path, trust, plan)
    return request_files


def _extend_metadata(files):
    path, trust, _, _ = files
    plan = read(path)
    plan["limits"]["bytes"] = 4096
    for side in ("baseline", "subject"):
        model = plan[side]
        model["settings"].update(
            max_call_metadata_bytes=2048,
            max_response_bytes=4096,
            max_request_bytes=4096,
        )
        model.update(
            artifact=digest(model["settings"]), context=4096, batch_tokens=4096
        )
    journey._save(path, trust, plan)


def _service(
    monkeypatch, *, interrupt=False, text_only=False, denied=False, preamble=None
):
    requests = []

    def post(service, body, **kwargs):
        requests.append(body)
        wire = json.loads(body)
        assert service == "openrouter" and wire["tools"] == FUNCTIONS
        assert b"checked" not in body and b"simulator" not in body
        messages = wire["messages"]
        result = completion()
        result["id"] = f"reply-{len(requests)}"
        assistant = result["choices"][0]["message"]
        assistant["content"] = preamble
        if denied:
            call = assistant["tool_calls"][0]["function"]
            call["arguments"] = '{"extra":1}'
        if messages != OPEN:
            tool = (
                {**RESULT, "content": '{"error":"invalid_call"}'} if denied else RESULT
            )
            assert messages == [*OPEN, assistant, tool]
            if interrupt:
                raise ValueError("lost connection")
        if text_only or messages != OPEN:
            text = '{"call":"inspect","arguments":{}}' if text_only else "done"
            result["choices"][0].update(
                finish_reason="stop", message={"role": "assistant", "content": text}
            )
        return encode(result)

    monkeypatch.setattr(hosted_transport, "check_access", lambda _: None)
    monkeypatch.setattr(hosted_transport, "post", post)
    return requests


@pytest.mark.parametrize(
    "preamble", [None, "Checking the record.\n" * 72], ids=["legacy", "extended"]
)
def test_native_tool_replay_binds_call_to_next_request(
    files, tmp_path, monkeypatch, preamble
):
    if preamble:
        _extend_metadata(files)
    path, trust, key, journal = files
    info = workflows.preflight(path, trust)
    with monkeypatch.context() as mp:
        requests = _service(mp, preamble=preamble)
        for side in ("baseline", "subject"):
            permit = journey._permit(path, side)
            assert workflows.collect(*files, side, service=permit)["complete"]
    assert len(requests) == 4
    assert info["deployments"]["subject"]["opening_request_bytes"] == len(requests[2])
    bundle = tmp_path / "bundle"
    result = workflows.publish(*files, bundle)
    review, _, records = workflows.verify_records(bundle, trust)
    assert review == result and review["verified"] and review["policy_result"] == "pass"
    (row,) = records["subject"].values()
    assert row["answer"] == "done" and row["writes"] == ["checked"]
    call, final = row["events"]
    assert call["reply"]["finish"] == "tool_calls" and call["reply"]["text"] == "{  }"
    assert call["reply"]["service"]["call"] == {
        "id": "call_1",
        "name": "inspect",
        "content": preamble,
    }
    assert final["history"] == digest(json.loads(requests[-1])["messages"])
    assert final["reply"]["rendered"] == sha256_digest(requests[-1])

    page = journal / "subject-000000.json"
    body = read(page)["body"]
    body["rows"][0]["replies"][0]["service"]["call"]["id"] = "changed"
    page.write_bytes(signed_bytes(body, _load_private_key(key)))
    with pytest.raises(ValueError, match="request differs from history"):
        workflows.collect(*files, "subject", service=permit)


@pytest.mark.parametrize(
    "text_only", [True, False], ids=["plain-json", "denied-arguments"]
)
def test_only_an_authorized_native_call_can_change_state(files, monkeypatch, text_only):
    path, trust, _, journal = files
    requests = _service(monkeypatch, text_only=text_only, denied=not text_only)
    workflows.collect(*files, "subject", service=journey._permit(path, "subject"))
    assert len(requests) == (1 if text_only else 2)
    page = authenticate(read(journal / "subject-000000.json"), read(trust)["signer"])
    plan = read(path)
    (job,) = schedule.jobs(plan, "subject", {})
    row = storage.expand(schedule.session(plan, "subject", job), page["rows"][0])
    assert row["state"] == {"checked": "no"} and row["writes"] == []
    assert row["invalid"] is not text_only
    if text_only:
        assert row["answer"] == '{"call":"inspect","arguments":{}}'


@pytest.mark.parametrize(
    "preamble", [None, "Checking the record.\n" * 72], ids=["legacy", "extended"]
)
def test_interrupted_native_followup_keeps_first_observation(
    files, monkeypatch, preamble
):
    if preamble:
        _extend_metadata(files)
    path, trust, _, journal = files
    permit = journey._permit(path, "subject")
    with monkeypatch.context() as mp:
        requests = _service(mp, interrupt=True, preamble=preamble)
        with pytest.raises(ValueError, match="lost connection"):
            workflows.collect(*files, "subject", service=permit)
    assert len(requests) == 2 and not list(journal.glob("*.json"))
    interrupted = read(journal / "subject-000000.interrupted")
    first, last = authenticate(interrupted, read(trust)["signer"])["entries"]
    assert first["status"] == "observed" and first["reply"]["text"] == "{  }"
    original = completion()
    original["choices"][0]["message"]["content"] = preamble
    assert first["reply"]["service"] == {
        "call": {"id": "call_1", "name": "inspect", "content": preamble},
        "response": sha256_digest(encode({**original, "id": "reply-1"})),
        "completion_id": digest("reply-1"),
    }
    assert last["status"] == "transport_error" and last["reply"] is None
    assert last["rendered"] == sha256_digest(requests[-1])
    with pytest.raises(ValueError, match="uncertain admission"):
        workflows.collect(*files, "subject", service=permit)


@pytest.mark.parametrize("drain", [False, True])
def test_visible_tool_content_counts_toward_session_budget(files, drain):
    plan = read(files[0])
    model = plan["subject"]
    (job,) = schedule.jobs(plan, "subject", {})
    s = schedule.session(plan, "subject", job)
    message = completion()
    assistant = message["choices"][0]["message"]
    assistant.update(content="Checking…")
    assistant["tool_calls"][0].update(index=0)
    wire = hosted.hosted_wire.request(model, s.messages, s.declarations)
    reply = hosted.observed_reply(model, encode(message), sha256_digest(wire), 10)
    s.limits["bytes"] = len("Checking…{  }".encode()) - 1
    with pytest.raises(ValueError, match="reserve"):
        hosted.Hosted(model)._consume(s, reply, {}, drain=drain)
    assert s.state == {"checked": "no"}
    s = schedule.session(plan, "subject", job)
    s.limits["bytes"] += 1
    hosted.Hosted(model)._consume(s, reply, {}, drain=drain)
    if not drain:
        assert s.messages[-2] == assistant and s.answer is None
        assert s.size == s.limits["bytes"]
