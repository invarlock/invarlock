"""Signed workflow collection with a local substitute for the HTTP boundary."""

import json
import os
import socket
from itertools import count
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.workflows import hosted_transport, schedule, storage
from invarlock.workflows.contracts import (
    SIDES,
    Doc,
    authenticate,
    digest,
    encode,
    read,
    sha256_digest,
    signed,
)
from invarlock.workflows.providers import DockerWorker

type RequestFiles = tuple[Path, Path, Path, Path]


def _offline(*args, **kwargs):
    pytest.fail("unexpected provider or network access")


def _save(path: Path, trust: Path, plan: Doc) -> None:
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))


def _snapshot(journal: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in journal.iterdir()}


@pytest.fixture
def request_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RequestFiles:
    monkeypatch.setattr(socket.socket, "connect", _offline)
    monkeypatch.setattr(socket, "getaddrinfo", _offline)
    monkeypatch.setattr(DockerWorker, "__init__", _offline)
    monkeypatch.setattr(hosted_transport, "post", _offline)
    monkeypatch.setattr(hosted_transport, "check_access", _offline)
    path, trust, key = generate(
        tmp_path, selection=["intake", "actions"], compact=True, batch_size=1
    )
    plan = read(path)
    plan["limits"].update(attempts=1, unresolved="stop", turns=3, calls=2)
    fixed, tools = (w["scenarios"][0] for w in plan["workflows"])
    fixed["variants"].pop()
    fixed["variants"][0].update(
        prompt="Count the letters in ox. Return a JSON object with count.",
        grade={"kind": "structured", "expected": {"count": 2}, "unordered": []},
        reference="Hidden scoring note",
    )
    for variant, value in zip(tools["variants"], ("red", "blue"), strict=True):
        variant["prompt"] = "Copy requested to confirmed, then reply done."
        variant["initial"]["requested"] = value
        variant["grade"]["goal"] = {"requested": value, "confirmed": value}
    for role, service in zip(SIDES, ("openai", "openrouter"), strict=True):
        (tmp_path / f"{role}.json").unlink()
        settings = {
            "profile": "chat-completions-v1",
            "service": service,
            "request_model": "example-chat",
            "response_model": "example-chat-1",
            "route": "example" if service == "openrouter" else None,
            "response_provider": "Example" if service == "openrouter" else None,
            "reasoning": None,
            "input_overhead": 64,
            "max_request_bytes": 4096,
            "max_response_bytes": 2048,
            "timeout_seconds": 10,
        }
        plan[role].update(
            provider="hosted_chat",
            artifact=digest(settings),
            settings=settings,
            context=4096,
            output=128,
            batch_tokens=8192,
            seed=0,
            batch_size=2 if role == "subject" else 1,
        )
    _save(path, trust, plan)
    return path, trust, key, tmp_path / "journal"


def _permit(path: Path, role: str, **overrides: object) -> Path:
    permit = {
        "format": "invarlock/workflow-service-permit-v1",
        "plan": digest(read(path)),
        "side": role,
        "max_calls": 7,  # One fixed reply plus two sessions with two calls and a final reply.
    }
    target = path.parent / f"{role}-permit.json"
    target.write_bytes(encode({**permit, **overrides}))
    return target


@pytest.mark.parametrize(
    "change",
    [
        None,
        {"side": "subject"},
        {"plan": digest("other")},
        {"max_calls": 6},
        {"max_calls": True},
        {"extra": 1},
    ],
)
def test_reject_missing_or_wrong_permit_before_dispatch(
    request_files: RequestFiles, change
):
    path, _, _, journal = request_files
    permit = None if change is None else _permit(path, "baseline", **change)
    with pytest.raises(ValueError):
        workflows.collect(*request_files, "baseline", service=permit)
    assert not list(journal.glob("*.start"))


@pytest.mark.parametrize("limit", ["wire", "context"])
def test_last_opening_checked_before_first_request(request_files: RequestFiles, limit):
    path, trust, _, journal = request_files
    plan = read(path)
    last = plan["workflows"][-1]["scenarios"][-1]["variants"][-1]
    model = plan["baseline"]
    if limit == "wire":
        last["prompt"] += "z" * model["settings"]["max_request_bytes"]
        error = "request exceeds byte limit"
    else:
        size = workflows.preflight(path, trust)["deployments"]["baseline"]["largest"]
        model["context"] = size + model["output"]
        last["prompt"] += "!"
        error = "opening exceeds context"
    _save(path, trust, plan)
    with pytest.raises(ValueError, match=error):
        workflows.collect(*request_files, "baseline", service=_permit(path, "baseline"))
    assert not list(journal.glob("*.start"))


def _reply(messages: list[Doc], regress: bool) -> str:
    if len(messages) == 2:
        if messages[1]["content"].startswith("Count"):
            return '{"count":2}'
        return '{"call":"get","key":"requested"}'
    result = json.loads(messages[-1]["content"])
    assert result["ok"]
    if len(messages) == 4:
        color = result["observation"]
        if regress and color == "blue":
            color = "red"
        return json.dumps({"call": "set", "key": "confirmed", "value": color})
    assert len(messages) == 6 and result["observation"] is None
    return "done"


def _install_service(monkeypatch, *, regress=False, fail_at=None, repeat_at=None):
    exchanges: dict[str, tuple[bytes, Doc, str]] = {}
    allowed: set[str] = set()
    sequence = count(1)

    def post(
        service: str, body: bytes, *, timeout_seconds: float, max_response_bytes: int
    ) -> bytes:
        assert service in allowed
        assert 0 < timeout_seconds <= 10 and max_response_bytes == 2048
        wire = json.loads(body)
        assert "seed" not in wire and wire["model"] == "example-chat"
        assert b"Hidden scoring note" not in body
        messages = wire["messages"]
        assert all(set(m) == {"role", "content"} for m in messages)
        if len(messages) == 2:
            assert b"red" not in body and b"blue" not in body
        text = _reply(messages, regress and service == "openrouter")
        ordinal = next(sequence)
        result: Doc = {
            "object": "chat.completion",
            "id": f"example-{ordinal - 1 if ordinal == repeat_at else ordinal}",
            "model": "example-chat-1",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": text},
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 12,
                "total_tokens": 112,
            },
        }
        if service == "openrouter":
            result["provider"] = "Example"
        if ordinal == fail_at:
            del result["usage"]
        raw = encode(result, newline=False)
        exchanges[sha256_digest(raw)] = (body, result, service)
        return raw

    monkeypatch.setattr(hosted_transport, "check_access", allowed.add)
    monkeypatch.setattr(hosted_transport, "post", post)
    return exchanges


@pytest.mark.parametrize("decision", ["pass", "regression"])
def test_hosted_journey(request_files: RequestFiles, tmp_path, monkeypatch, decision):
    path, trust, key, journal = request_files
    info = workflows.preflight(path, trust)
    assert info["sessions"] == 6
    assert info["tool_variants"] == 2
    assert all(info["deployments"][role]["max_calls"] == 7 for role in SIDES)
    assert not journal.exists()
    with monkeypatch.context() as mp:
        exchanges = _install_service(mp, regress=decision == "regression")
        baseline = _permit(path, "baseline")
        partial = workflows.collect(
            *request_files, "baseline", service=baseline, max_batches=1
        )
        assert not partial["complete"] and partial["records"] == len(exchanges) == 1
        saved = journal / "baseline-000000.json"
        first = saved.read_bytes()
        resumed = workflows.collect(*request_files, "baseline", service=baseline)
        assert resumed["complete"] and resumed["records"] == 3
        assert len(exchanges) == 7 and saved.read_bytes() == first
        subject = _permit(path, "subject")
        assert workflows.collect(*request_files, "subject", service=subject)["complete"]
        assert len(exchanges) == 14

    # Keep the collector's signing key but remove the service environment.
    frozen = _snapshot(journal)
    with monkeypatch.context() as mp:
        mp.setattr(os, "environ", {})
        for side, permit in zip(SIDES, (baseline, subject), strict=True):
            restored = workflows.collect(*request_files, side, service=permit)
            assert restored["complete"] and restored["records"] == 3
    assert _snapshot(journal) == frozen

    # An offline recipient has neither collection permissions nor signing material.
    evidence = tmp_path / "evidence"
    result = workflows.publish(*request_files, evidence)
    for resource in (path, key, baseline, subject):
        resource.unlink()
    assert result == workflows.verify(evidence, trust)
    profile, plan, records = workflows.verify_records(evidence, trust)
    assert profile == result
    assert result["verified"] and result["policy_result"] == decision
    assert result["owner_decision"] is result["billed_cost"] is None
    fixed, tools = result["workflows"]
    assert fixed["policy_result"] == "pass"
    assert tools["policy_result"] == decision
    blue = tools["variants"][1]["id"]
    assert tools["critical_regressions"] == ([blue] if decision == "regression" else [])
    assert records["subject"][blue]["answer"] == "done"
    assert records["subject"][blue]["state"]["confirmed"] == (
        "blue" if decision == "pass" else "red"
    )
    for side in SIDES:
        model = plan[side]
        settings = model["settings"]
        assert result["providers"][side] == {
            "model": digest(model),
            "service": digest(settings),
            "profile": settings["profile"],
        }
        counts = tools["counts"][side]
        assert counts["turns"] == 6 and counts["attempts"] == 2
        assert counts["input_tokens"] == 600 and counts["output_tokens"] == 72
        estimate = 0
        for row in records[side].values():
            for event in row["events"]:
                reply = event["reply"]
                meta = reply["service"]
                body, observed, service = exchanges.pop(meta["response"])
                assert service == settings["service"]
                assert meta["completion_id"] == digest(observed["id"])
                assert reply["rendered"] == sha256_digest(body)
                assert event["history"] == digest(json.loads(body)["messages"])
                if event["turn"] == 0:
                    estimate += len(body) + settings["input_overhead"]
        assert info["deployments"][side]["input_tokens"] == estimate
    assert not exchanges
    html, insights = tmp_path / "report.html", tmp_path / "report.json"
    assert (
        workflows.render_report(evidence, trust, html=html, insights=insights) == result
    )
    assert read(insights) == result and decision in html.read_text()


def test_later_context_limit_withholds_request_and_grade(
    request_files: RequestFiles, tmp_path, monkeypatch
):
    path, trust, _, _ = request_files
    plan = read(path)
    opening = workflows.preflight(path, trust)["deployments"]["subject"]["largest"]
    plan["subject"]["context"] = opening + plan["subject"]["output"]
    _save(path, trust, plan)
    assert (
        workflows.preflight(path, trust)["deployments"]["subject"]["context_headroom"]
        == 0
    )
    with monkeypatch.context() as mp:
        exchanges = _install_service(mp)
        for side in SIDES:
            workflows.collect(*request_files, side, service=_permit(path, side))
        assert len(exchanges) == 7 + 3
    evidence = tmp_path / "bundle"
    result = workflows.publish(*request_files, evidence)
    assert result["verified"] and result["policy_result"] == "insufficient_evidence"
    tools = result["workflows"][1]
    counts = tools["counts"]["subject"]
    assert counts["graded"] == 0 and counts["missing"] == 2
    assert counts["input_tokens"] == 200 and counts["output_tokens"] == 24
    assert counts["service_withheld_turns"] == 2
    _, _, records = workflows.verify_records(evidence, trust)
    assert tools["unresolved"] == [v["id"] for v in tools["variants"]]
    for slot in tools["unresolved"]:
        row = records["subject"][slot]
        assert row["stop"] == "context" and row["answer"] is None
        assert row["events"][-1]["reply"]["service"] is None


def test_missing_usage_leaves_signed_unresolved_attempt(
    request_files: RequestFiles, monkeypatch
):
    path, trust, _, journal = request_files
    permit = _permit(path, "baseline")
    with monkeypatch.context() as mp:
        exchanges = _install_service(mp, fail_at=3)
        with pytest.raises(ValueError):
            workflows.collect(*request_files, "baseline", service=permit)
        assert len(exchanges) == 3
    marker = journal / "baseline-000001.1.start"
    attempt = authenticate(read(marker), read(trust)["signer"])
    assert attempt["plan"] == digest(read(path)) and attempt["attempt"] == 1
    assert not (journal / "baseline-000001.json").exists()
    before = _snapshot(journal)
    with pytest.raises(ValueError, match="uncertain admission|retry allowance"):
        workflows.collect(*request_files, "baseline", service=permit)
    with pytest.raises(ValueError, match="inconsistent deployment journal"):
        workflows.collect(*request_files, "subject", service=_permit(path, "subject"))
    assert before == _snapshot(journal)


@pytest.mark.parametrize("repeat_at", [2, 3], ids=["previous-page", "previous-turn"])
def test_reused_completion_stops_collection(
    request_files: RequestFiles, monkeypatch, repeat_at
):
    path, _, _, journal = request_files
    permit = _permit(path, "baseline")
    exchanges = _install_service(monkeypatch, repeat_at=repeat_at)
    workflows.collect(*request_files, "baseline", service=permit, max_batches=1)
    with pytest.raises(ValueError, match="repeated service completion"):
        workflows.collect(*request_files, "baseline", service=permit)
    assert len(exchanges) == repeat_at
    assert (journal / "baseline-000001.1.start").exists()
    assert not (journal / "baseline-000001.json").exists()
    assert not (journal / "baseline-000002.1.start").exists()


@pytest.mark.parametrize("same_service", [True, False])
def test_completion_identity_scope_across_sides(
    request_files: RequestFiles, monkeypatch, same_service
):
    path, trust, _, _ = request_files
    plan = read(path)
    if same_service:
        plan["subject"] = {**plan["baseline"], "model": "alternate"}
    plan["subject"]["batch_size"] = 1
    _save(path, trust, plan)

    # Each new substitute issues the same first completion ID.
    def first_page(side):
        _install_service(monkeypatch)
        return workflows.collect(
            *request_files, side, service=_permit(path, side), max_batches=1
        )

    assert first_page("baseline")["records"] == 1
    if same_service:
        with pytest.raises(ValueError, match="repeated service completion"):
            first_page("subject")
    else:
        assert first_page("subject")["records"] == 1


@pytest.mark.parametrize("change", ["history", "service", "completion", "usage"])
def test_replay_rejects_resigned_reply(
    request_files: RequestFiles, monkeypatch, change
):
    path, _, key, journal = request_files
    permit = _permit(path, "baseline")
    with monkeypatch.context() as mp:
        _install_service(mp)
        workflows.collect(*request_files, "baseline", service=permit)
    page = journal / "baseline-000001.json"
    body = read(page)["body"]
    sibling = read(journal / "baseline-000002.json")["body"]
    plan = read(path)
    job = schedule.jobs(plan, "baseline", {})[1]
    session = schedule.session(plan, "baseline", job)
    row = storage.expand(session, body["rows"][0])
    reply = row["events"][1]["reply"]
    if change == "history":
        other = sibling["rows"][0]["replies"]
        assert row["events"][0]["reply"]["rendered"] == other[0]["rendered"]
        assert reply["rendered"] != other[1]["rendered"]
        reply["rendered"] = other[1]["rendered"]
    elif change == "service":
        del reply["service"]["completion_id"]
    elif change == "completion":
        prior = read(journal / "baseline-000000.json")["body"]["rows"][0]
        reply["service"]["completion_id"] = prior["replies"][0]["service"][
            "completion_id"
        ]
    else:
        reply["input_tokens"] = 0
    # Recompute both the trace commitment and signature to isolate semantic checks.
    body["rows"][0] = storage.pack(row)
    signer = load_pem_private_key(key.read_bytes(), password=None)
    assert isinstance(signer, Ed25519PrivateKey)
    page.write_bytes(encode(signed(body, signer)))
    with pytest.raises(ValueError):
        workflows.collect(*request_files, "baseline", service=permit)
