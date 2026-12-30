"""Count requests may share a frame without changing durable session boundaries."""

from types import SimpleNamespace

import pytest

from invarlock.workflows import expectations, preflight, schedule
from invarlock.workflows.contracts import encode, read
from invarlock.workflows.providers import DockerWorker
from tests.workflows.test_continuous import install, invoke, setup_plan


def test_continuous_preflight_counts_in_order_even_at_cap_one(tmp_path, monkeypatch):
    path, trust, _ = setup_plan(tmp_path, "analysis", count=33)
    plan = read(path)
    plan["subject"]["batch_size"] = 1
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    items = schedule.jobs(plan, "subject", {})
    assert list(schedule.pages(plan, "subject", items)) == [[item] for item in items]

    machines = install(
        monkeypatch,
        render=lambda messages: [1 for m in messages for _ in m["content"].split()],
    )
    calls = []
    original = DockerWorker.call

    def observe(self, sessions, op):
        assert op == "count"
        calls.append([s.identifier for s in sessions])
        return original(self, sessions, op)

    monkeypatch.setattr(DockerWorker, "call", observe)
    result = invoke("evaluate", path, "--workflow-trust", trust, "--preflight")
    ids = [i["id"] for i in items]
    assert calls == [ids[:64], ids[64:]]
    subject = result["deployments"]["subject"]
    assert subject["checkpoint_unit"] == "session"
    assert subject["above_16384"] == 1
    calls.clear()
    monkeypatch.setattr(
        schedule, "count_groups", lambda sessions: ([s] for s in sessions)
    )
    assert result == preflight(path, trust)
    assert calls == [[i] for i in ids]
    assert not machines


@pytest.mark.parametrize("failure", ["missing", "malformed", "overflow"])
def test_preflight_rejects_one_bad_count_before_next_group(
    tmp_path, monkeypatch, failure
):
    path, trust, _ = setup_plan(tmp_path, "analysis", count=33)
    install(monkeypatch)
    original = DockerWorker.call
    sizes = []

    def invalid(self, sessions, op):
        sizes.append(len(sessions))
        counts = original(self, sessions, op)
        if failure == "missing":
            return counts[:-1]
        counts[1]["input_tokens"] = True if failure == "malformed" else 32768
        return counts

    monkeypatch.setattr(DockerWorker, "call", invalid)
    error = (
        "context at analysis/t0-case0/v1" if failure == "overflow" else "token count"
    )
    with pytest.raises(ValueError, match=error):
        preflight(path, trust)
    assert sizes == [64]


def test_grouping_uses_exact_utf8_frame_and_inclusive_limit(monkeypatch):
    from invarlock.workflows import count_groups

    def item(text):
        return SimpleNamespace(messages=[{"role": "user", "content": text}])

    a, b = item('café\n"\\'), item("雪\x00")
    limit = len(encode({"op": "count", "messages": [a.messages, b.messages]}))
    groups = count_groups.count_groups
    monkeypatch.setattr(count_groups, "PAGE_LIMIT", limit)
    assert list(groups([a, b, a])) == [[a, b], [a]]
    monkeypatch.setattr(count_groups, "PAGE_LIMIT", limit - 1)
    assert list(groups([a, b])) == [[a], [b]]
    with pytest.raises(ValueError, match="worker input exceeds frame limit"):
        list(groups([item("x" * limit)]))


def test_grouping_does_not_exhaust_the_session_iterator():
    from invarlock.workflows.count_groups import count_groups

    def sessions():
        for _ in range(64):
            yield SimpleNamespace(messages=[])
        pytest.fail("started the next group before the consumer asked")

    assert len(next(count_groups(sessions()))) == 64
    assert list(count_groups([])) == []
