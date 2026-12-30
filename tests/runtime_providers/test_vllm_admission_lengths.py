"""Bind rendered input lengths before dispatch on upgraded continuous pipes."""

from contextlib import nullcontext
from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace

import pytest

from invarlock.runtime_providers import vllm_offline as offline
from invarlock.workflows import continuous
from invarlock.workflows.contracts import digest, encode
from invarlock.workflows.sessions import Session
from tests.runtime_providers.test_vllm_quiet_pipe import _wire
from tests.runtime_providers.test_vllm_wide_pipe import _model, _Simulated


@pytest.mark.parametrize(
    "updates",
    [
        {"prompt_lengths": "unknown"},
        {"prompt_lengths": None},
        {"prompt_lengths": "admission-v1", "preflight": True},
        {"prompt_lengths": "admission-v1", "model": {"settings": {}}},
        {"other": "unexpected"},
        {"preflight": 0},
    ],
)
def test_invalid_negotiation_stops_before_loading_engine(monkeypatch, updates):
    startup = {"model": _model(2), "preflight": False, **updates}
    incoming = BytesIO(encode(startup))
    outgoing = BytesIO()
    monkeypatch.setattr(
        offline,
        "os",
        SimpleNamespace(
            dup=lambda x: x,
            dup2=lambda *_: None,
            fdopen=lambda *_: nullcontext(outgoing),
        ),
    )
    monkeypatch.setattr(
        offline, "sys", SimpleNamespace(stdin=SimpleNamespace(buffer=incoming))
    )
    monkeypatch.setattr(
        offline,
        "OfflineEngine",
        lambda *a, **kw: pytest.fail("engine loaded for malformed startup"),
    )
    with pytest.raises(ValueError):
        offline.main()
    assert not outgoing.getvalue()


@pytest.mark.parametrize("width", [2, 65])
@pytest.mark.parametrize("offer", [False, True])
def test_negotiated_admission_preserves_tick_reply(monkeypatch, width, offer):
    model = _model(width)
    worker = _Simulated(model, tokenize_only=False)
    # The count response may be wrong. Only the frozen admission is authoritative.
    worker.render = lambda messages: [1] * int(messages[0]["content"])
    worker.stepper.engine.step = lambda: []
    startup = {"model": model, "preflight": False}
    if offer:
        startup["prompt_lengths"] = "admission-v1"
    adds = [
        {
            "id": digest(n),
            "scope": digest(["scope", n]),
            "messages": [{"role": "user", "content": str(n)}],
            "rendered": digest([1] * n),
        }
        for n in (2, 3)
    ]
    if offer:
        for n, job in zip((2, 3), adds, strict=True):
            job["admitted"] = digest([job.pop("rendered"), n])
    keys = [j["id"] for j in reversed(adds)]
    frames = [
        startup,
        {"op": "tick", "add": adds, "cancel": []},
        {"op": "tick", "add": [], "cancel": keys},
    ]
    buf = BytesIO(b"".join(map(encode, frames)))
    out = BytesIO()
    monkeypatch.setattr(offline, "OfflineEngine", lambda *a, **kw: worker)
    monkeypatch.setattr(
        offline,
        "os",
        SimpleNamespace(
            dup=lambda x: x, dup2=lambda *_: None, fdopen=lambda *_: nullcontext(out)
        ),
    )
    monkeypatch.setattr(
        offline, "sys", SimpleNamespace(stdin=SimpleNamespace(buffer=buf))
    )
    offline.main()
    receipt = worker.receipt
    if width > 64:
        receipt = {"tick_transport": "base64-v1", "receipt": receipt}
    result = {"active": [], "cancelled": keys, "done": []}
    if offer:
        receipt = {"startup": receipt, "prompt_lengths": "admission-v1"}
    active = {"active": keys[::-1], "cancelled": [], "done": []}
    assert out.getvalue() == b"".join(map(encode, [receipt, active, result]))


@pytest.mark.parametrize(
    "mode",
    ["valid", "legacy", "order", "unknown", "extra"],
)
def test_live_abort_negotiation_and_binding(mode):
    model = _model(65)
    limits = {"seconds": 60, "generated": 32, "bytes": 4096}
    slots = [
        Session(
            str(i),
            {"tools": {}, "initial": {}},
            [{"role": "user", "content": str(i)}],
            limits,
            model,
            role="subject",
        )
        for i in (1, 2)
    ]
    counts = [{"rendered": digest([1] * i), "input_tokens": i} for i in (1, 2)]
    keys = [s.request_id(c["rendered"]) for s, c in zip(slots, counts, strict=True)]
    receipt = {"tick_transport": "base64-v1", "receipt": {}}
    startup = {"startup": receipt, "prompt_lengths": "admission-v1"}
    if mode == "unknown":
        startup["prompt_lengths"] = "admission-v2"
    if mode == "legacy":
        startup = receipt
    active = {"active": keys, "done": [], "cancelled": []}
    end = {"active": [], "done": [], "cancelled": keys}
    if mode == "order":
        end["cancelled"] = keys[::-1]
    if mode == "extra":
        startup["other"] = 1
    frames = [startup, counts, active, end]
    if mode == "legacy":
        frames.extend([[c] for c in counts])
    controls = continuous.Controls(None, "", "subject", set())
    polls = iter([(False, set()), (True, {"1", "2"})])
    controls.poll = lambda: next(polls)
    finished = []
    valid = mode in ("valid", "legacy")
    with _wire(list(map(encode, frames))) as client:
        with nullcontext() if valid else pytest.raises(ValueError):
            assert client.exchange({"model": model, "preflight": False}) == receipt
            exchange = client.exchange

            def check_frame(frame):
                if frame.get("add"):
                    legacy = deepcopy(frame)
                    for job, row in zip(legacy["add"], counts, strict=True):
                        if mode != "legacy":
                            assert job.pop("admitted") == digest(
                                [row["rendered"], row["input_tokens"]]
                            )
                            job["rendered"] = row["rendered"]
                        assert job["rendered"] == row["rendered"]
                    assert len(encode(frame)) == len(encode(legacy))
                return exchange(frame)

            client.exchange = check_frame
            continuous.run(
                client, model, slots, controls, lambda _: None, finished.append, limits
            )
    assert [s.stop for s in finished] == (["cancelled", "cancelled"] if valid else [])


@pytest.mark.parametrize(
    "fault", ["length", "digest", "legacy", "both", "swap", "unrequested"]
)
def test_bad_admission_cannot_apply_other_adds_or_cancel(fault):
    worker = _Simulated(_model(3), tokenize_only=False)
    worker.stepper.engine.step = lambda: []
    worker._check_input_tokens = True

    def job(i):
        return {
            "id": digest(i),
            "scope": digest(["case", i]),
            "messages": [{"role": "user", "content": str(i)}],
            "admitted": digest([digest([i]), 1]),
        }

    live = job(0)
    worker.run({"op": "tick", "add": [live], "cancel": []})
    a, b = job(1), job(2)
    if fault == "length":
        b["admitted"] = digest([digest([2]), 2])
    elif fault == "digest":
        b["admitted"] = digest([digest([42]), 1])
    elif fault == "legacy":
        del b["admitted"]
        b["rendered"] = digest([2])
    elif fault == "both":
        b["rendered"] = digest([2])
    elif fault == "swap":
        a["admitted"], b["admitted"] = b["admitted"], a["admitted"]
    else:
        worker._check_input_tokens = False
    try:
        with pytest.raises(ValueError):
            worker.run({"op": "tick", "add": [a, b], "cancel": [live["id"]]})
        assert list(worker.stepper.engine.pending) == [live["id"]]
        assert worker.stepper.seen == {live["id"]}
    finally:
        worker.close()


@pytest.mark.parametrize(
    "frame",
    [
        None,
        {"startup": None, "prompt_lengths": "admission-v1"},
        {"startup": [], "prompt_lengths": "admission-v1"},
    ],
)
def test_non_object_judge_receipt_fails_before_admission(tmp_path, monkeypatch, frame):
    import subprocess

    from invarlock.workflows import collect
    from invarlock.workflows.providers import DockerWorker
    from tests.workflows.test_continuous import invoke, setup_plan

    path, trust, key = setup_plan(tmp_path, "writing", 1, "judge")
    journal = tmp_path / "journal"
    for role in ("baseline", "subject"):
        collect(path, trust, key, journal, role)
    (tmp_path / "judge").mkdir()
    closed = []
    with _wire([encode(frame)]) as client:
        monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: client.process)
        monkeypatch.setattr(
            DockerWorker, "close", lambda self, force: closed.append(force)
        )
        result = invoke(
            "evaluate",
            path,
            "--workflow-trust",
            trust,
            "--signing-key",
            key,
            "--workflow-stage",
            "judge",
            code=2,
        )
    assert result == {"verified": False, "error": "invalid workflow worker receipt"}
    assert closed == [True]
    assert not list(journal.glob("judge-*"))
