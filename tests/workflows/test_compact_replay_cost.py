"""Verify compact traces without repeatedly serializing unchanged inputs."""

from base64 import b64encode
from copy import deepcopy

import pytest

from invarlock.evidence_pack_contract import EvidencePackError
from invarlock.workflows import sessions, storage
from invarlock.workflows.contracts import digest, encode

OPENING = 'read "colour" 🌈\n' * 1024
READ = '{"call":"get","key":"colour"}'


def start(prompt=OPENING, tools=True, provider="synthetic", identifier="case"):
    return sessions.Session(
        identifier,
        {
            "initial": {"colour": "blue"},
            "tools": {"read": ["colour"], "write": []} if tools else {},
        },
        [{"role": "user", "content": prompt}],
        {"generated": 128, "seconds": 5, "bytes": 65536, "calls": 9, "turns": 10},
        {
            "provider": provider,
            "settings": {"scheduler": "continuous-v1"},
            "context": 65536,
            "output": 12,
        },
        role="subject",
    )


def reply(session, text):
    rendered = digest(session.messages)
    return {
        "text": text,
        "rendered": rendered,
        "input_tokens": sum(2 + len(m["content"].split()) for m in session.messages),
        "output_tokens": len(text.split()),
        "finish": "stop" if text else "infrastructure",
        "elapsed_ms": 1,
        "request_id": digest([session.scope, len(session.events), rendered, rendered]),
    }


@pytest.mark.parametrize(
    "answer", ["blue", "", "\0" * 32768], ids=["answer", "failure", "escaped"]
)
def test_replay_binds_opening_once_and_does_not_reserialize_compact_rows(
    monkeypatch, answer
):
    session = start()
    for text in [READ] * 7 + [answer]:
        session.apply(reply(session, text))
    record = session.record()
    wire = storage.pack(record)
    seen = []

    def track(value, **kwargs):
        if isinstance(value, dict) and "replies" in value:
            pytest.fail("re-encoded an entire compact row")
        if isinstance(value, list) and value and isinstance(value[0], dict):
            if value[0].get("content") == OPENING:
                seen.append(len(value))
        return encode(value, **kwargs)

    monkeypatch.setattr(storage, "encode", track)
    monkeypatch.setattr(sessions, "encode", track)
    monkeypatch.setattr("invarlock.workflows.contracts.encode", track)
    assert encode(storage.expand(start(), wire)) == encode(record)
    assert seen == [1]


@pytest.mark.parametrize("provider", ["synthetic", "vllm_offline"])
def test_mutating_a_bound_message_invalidates_pending_response(provider):
    session = start(provider=provider)
    session.apply(reply(session, READ))
    session.apply(reply(session, READ))
    pending = reply(session, "blue")
    assert session.request_id(pending["rendered"]) == pending["request_id"]
    session.messages[0]["content"] = "changed"
    with pytest.raises(ValueError, match="request identity differs"):
        session.apply(pending)
    pending = reply(session, "blue")
    session.messages[1]["role"] = "user"
    with pytest.raises(ValueError, match="request identity differs"):
        session.apply(pending)
    session.apply(reply(session, "blue"))
    assert session.events[-1]["history"] == digest(session.messages)


@pytest.mark.parametrize(
    "text",
    ["", "a", '"', "\0", "字", "a" * 511, "\n" * 512],
    ids=["empty", "ascii", "quote", "nul", "unicode", "small", "large"],
)
def test_exact_compact_encoding_and_witness_presence(text):
    session = start("prompt", tools=False)
    session.apply(reply(session, text))
    row = session.record()
    wire = storage.pack(row)
    raw = wire["replies"][0]
    spelling = b64encode(text.encode()).decode()
    if len(encode(text)) <= len(spelling) + 2:
        assert raw["text"] == text
        alternate = {**raw, "text_b64": spelling}
        del alternate["text"]
    else:
        assert raw["text_b64"] == spelling
        alternate = {**raw, "text": text}
        del alternate["text_b64"]
    assert encode(storage.expand(start("prompt", False), wire)) == encode(row)
    for change in (
        {"id": "other"},
        {"witnesses": [None]},
        {"trace": digest([])},
        {"replies": [alternate]},
        {"replies": [{**raw, "elapsed_ms": True}]},
    ):
        with pytest.raises(ValueError):
            storage.expand(start("prompt", False), {**wire, **change})


def test_no_tool_protocol_does_not_parse_model_output(monkeypatch):
    session = start("prompt", tools=False)
    text = '{"call": "get", "key": "colour"}'
    monkeypatch.setattr(
        sessions, "parse", lambda _: pytest.fail("parsed non-tool output")
    )
    session.apply(reply(session, text))
    assert session.record()["answer"] == text


def test_copy_and_nonstandard_message_rebind_only_the_current_session():
    session = start()
    session.apply(reply(session, READ))
    other = deepcopy(session)
    pending = reply(session, "blue")
    other.messages[-1]["observation"] = {"rows": [1]}
    for value in (True, -0.0, 0.0):
        old = reply(other, "blue")
        other.messages[-1]["observation"]["rows"][0] = value
        with pytest.raises(ValueError, match="request identity differs"):
            other.apply(old)
    other.apply(reply(other, "blue"))
    session.apply(pending)
    assert other.events[-1]["history"] == digest(other.messages)
    assert session.events[-1]["history"] != other.events[-1]["history"]


@pytest.mark.parametrize("original,changed", [(1, True), (1, 1.0), (0.0, -0.0)])
@pytest.mark.parametrize("text", ["ok", "a" * 512], ids=["short", "long"])
def test_nonstandard_ids_still_require_exact_bytes(original, changed, text):
    session = start(identifier=original)
    session.apply(reply(session, text))
    wire = storage.pack(session.record())
    with pytest.raises(ValueError, match="compact session trace differs from replay"):
        storage.expand(start(identifier=original), {**wire, "id": changed})


@pytest.mark.parametrize("field", ["id", "trace"])
def test_noncanonical_wire_identity_reports_encoding_error(field):
    session = start()
    session.apply(reply(session, "answer"))
    wire = storage.pack(session.record())
    with pytest.raises(EvidencePackError, match="not canonical JSON"):
        storage.expand(start(), {**wire, field: "\ud800"})


@pytest.mark.parametrize(
    "message", [{}, {"content": True}, {"content": -0.0}, {"content": None}, None]
)
def test_nonstandard_opening_uses_canonical_request_identity(message):
    session = start(provider="vllm_offline")
    session.messages.append(message)
    rendered = digest("rendered")
    expected = digest([session.scope, 0, digest(session.messages), rendered])
    assert session.request_id(rendered) == expected


def test_large_final_answer_encoded_at_most_once_per_trace(monkeypatch):
    text = '{"answer": "blue 🌐"}'.ljust(8192)
    session = start("prompt", tools=False)
    session.apply(reply(session, text))
    record = session.record()
    expected = digest(record)
    seen = []

    def observe(value, **kwargs):
        raw = encode(value, **kwargs)
        seen.extend([1] * raw.count("blue 🌐".encode()))
        return raw

    monkeypatch.setattr(storage, "encode", observe)
    monkeypatch.setattr("invarlock.workflows.contracts.encode", observe)
    wire = storage.pack(record)
    assert wire["trace"] == expected
    assert len(seen) <= 1
    seen.clear()
    assert storage.expand(start("prompt", False), wire) == record
    assert len(seen) <= 1


@pytest.mark.parametrize(
    "answer",
    ['{"text":null}'.ljust(8192), "\0" * 4096, '🌐\\"' * 1024 + "\n"],
    ids=["json", "controls", "utf8"],
)
@pytest.mark.parametrize("collision", [False, True])
def test_large_final_trace_matches_full_canonical_record(answer, collision):
    def fresh():
        session = start("prompt")
        session.state["nested"] = [-0.0, 1, True, {"text": None if collision else 1}]
        return session

    session = fresh()
    for text in (READ, answer):
        session.apply(reply(session, text))
    record = session.record()
    before = encode(record)
    expected = {
        "id": record["id"],
        "trace": digest(record),
        "replies": [storage._reply(event["reply"]) for event in record["events"]],
    }
    assert encode(storage.pack(record)) == encode(expected)
    assert encode(record) == before
    assert encode(storage.expand(fresh(), expected)) == before
    changed = fresh()
    changed.state["nested"][0] = 0.0
    with pytest.raises(ValueError, match="compact session trace differs"):
        storage.expand(changed, expected)

    record["answer"] += "other"
    assert storage.pack(record)["trace"] == digest(record)
