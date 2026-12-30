"""Size admissions without encoding a second copy of the current transcript."""

import pytest

from invarlock.workflows import collect, continuous, expectations
from invarlock.workflows.contracts import digest, encode, read
from invarlock.workflows.schedule import jobs, session
from tests.workflows.test_continuous import install, setup_plan
from tests.workflows.test_continuous_count_groups import simultaneous


def test_continuous_collection_reuses_history_bytes_for_admission(
    tmp_path, monkeypatch
):
    path, trust, key = setup_plan(tmp_path, "actions", count=1)
    plan = read(path)
    for job in jobs(plan, "subject", {}):
        job["case"]["prompt"] += ' 🌱"\n' * 512
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    ticks = []
    install(monkeypatch, simultaneous(tmp_path, ticks))

    def track(value, **kwargs):
        if value.get("messages"):
            pytest.fail("serialized the complete worker job just to size it")
        return encode(value, **kwargs)

    monkeypatch.setattr(continuous, "encode", track)
    result = collect(path, trust, key, tmp_path / "work", "subject")
    assert result["complete"] and len(ticks) > 1
    assert result["records"] == 2


@pytest.mark.parametrize("kind", ["analysis", "actions"])
def test_admission_size_and_key_follow_the_exact_messages(tmp_path, kind):
    path, _, _ = setup_plan(tmp_path, kind, count=1)
    plan = read(path)
    s = session(plan, "subject", jobs(plan, "subject", {})[0])
    rendered = digest([42])

    def check():
        key, size = s.admission(rendered)
        assert size == len(encode(s.messages, newline=False))
        assert key == digest([s.scope, len(s.events), digest(s.messages), rendered])
        return key

    first = check()
    s.messages.extend(
        [
            {"role": "assistant", "content": "\x00" * 1200},
            {"role": "user", "content": '雪"\\'},
        ]
    )
    second = check()
    assert first != second
    s.messages[0]["content"] = "changed"
    assert check() != second
    with pytest.raises(ValueError, match="request identity differs"):
        s.apply(
            {
                "request_id": second,
                "rendered": rendered,
                "input_tokens": 128,
                "output_tokens": 1,
                "text": "done",
                "finish": "stop",
                "elapsed_ms": 1,
            }
        )


def test_admission_preserves_exclusive_worker_frame_limit(tmp_path, monkeypatch):
    path, trust, key = setup_plan(tmp_path, "analysis", count=1)
    plan = read(path)
    requests = jobs(plan, "subject", {})
    for job in requests:
        job["case"]["prompt"] = '雪"\0' * 1024
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    first = session(plan, "subject", requests[0])
    rendered = digest([5])
    job = {
        "id": first.request_id(rendered),
        "scope": first.scope,
        "rendered": rendered,
        "messages": first.messages,
    }
    limit = len(encode(job)) + 4096
    machines = install(monkeypatch, render=lambda _: [5])
    monkeypatch.setattr(continuous, "PAGE_LIMIT", limit)
    with pytest.raises(ValueError, match="session exceeds worker frame"):
        collect(path, trust, key, tmp_path / "tight", "subject")
    assert not machines[0].adds
    monkeypatch.setattr(continuous, "PAGE_LIMIT", limit + 1)
    result = collect(path, trust, key, tmp_path / "fit", "subject")
    assert result["complete"] and result["records"] == 2
