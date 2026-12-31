"""The same active chat request must be reconstructed by an offline recipient."""

import pytest

from invarlock.workflows import hosted_wire
from invarlock.workflows.contracts import digest
from invarlock.workflows.providers import providers, receipt_check, worker
from invarlock.workflows.sessions import Session
from tests.workflows.test_hosted_wire import _model


def _session():
    return Session(
        "case",
        {"initial": {}, "tools": {"get": ["value"], "set": []}},
        [{"role": "user", "content": "Read the value."}],
        {"turns": 3, "calls": 2, "generated": 96, "seconds": 2, "bytes": 1024},
        _model(),
        role="baseline",
    )


def _reply(session):
    return {
        **hosted_wire.admission(session.model, session.messages),
        "text": '{"call":"get","key":"value"}',
        "finish": "stop",
        "input_tokens": 7,
        "output_tokens": 3,
        "elapsed_ms": 2000,
        "service": {"response": digest("response"), "completion_id": digest("id")},
    }


@pytest.mark.parametrize(
    "patch",
    [
        {"service": None},
        {"service": {"completion_id": digest("id"), "response": True}},
        {"rendered": digest("another request")},
        {"input_tokens": 0},
        {"input_tokens": 1000},
        {"output_tokens": 0},
        {"text": "  "},
        {"text": "a" * 1025},
        {"finish": "context"},
        {
            "service": {
                "response": digest("x"),
                "completion_id": digest("id"),
                "extra": 1,
            }
        },
    ],
)
def test_inconsistent_hosted_turn(patch):
    session = _session()
    with pytest.raises(ValueError):
        session.apply({**_reply(session), **patch})


def test_last_millisecond_cannot_start_a_tool_or_another_request():
    session = _session()
    session.apply(_reply(session))
    assert session.stop == "timeout" and not session.writes
    assert len(session.messages) == 1
    other = _session()
    other.replay(session.record())


def test_count_only_engine_cannot_generate(tmp_path):
    session = _session()
    with worker(
        session.model, tmp_path, "baseline", session.limits, preflight=True
    ) as engine:
        assert engine.call([session], "count") == [
            hosted_wire.admission(session.model, session.messages)
        ]
        receipt_check(session.model, engine.receipt)
        with pytest.raises(ValueError):
            receipt_check(
                session.model, {**engine.receipt, "service": digest("changed")}
            )
        with pytest.raises(ValueError):
            engine.call([session], "generate")
    assert {p["provider"] for p in providers()} >= {
        "hosted_chat",
        "synthetic",
        "vllm_offline",
    }
