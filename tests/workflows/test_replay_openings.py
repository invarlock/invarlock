"""A fixed input can repeat without sharing worker observations or authority."""

from copy import deepcopy

import pytest

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.workflows import collection, schedule, sessions
from invarlock.workflows.contracts import digest, encode, read
from tests.workflows.test_history_replay_cost import reply, start


@pytest.mark.parametrize("compact", [False, True])
def test_fresh_review_reuses_only_fixed_history(tmp_path, monkeypatch, compact):
    plan, trust, key = generate(
        tmp_path, selection=["writing"], scenarios=1, compact=compact
    )
    journal = tmp_path / "journal"
    for role in ("baseline", "subject", "judge"):
        assert workflows.collect(plan, trust, key, journal, role)["complete"]
    package = tmp_path / "evidence"
    expected = workflows.publish(plan, trust, key, journal, package)
    messages = sessions.opening(
        read(plan)["template"],
        read(plan)["workflows"][0]["scenarios"][0]["variants"][0],
    )
    seen = []

    def observe(value):
        if value == messages:
            seen.append(1)
        return digest(value)

    monkeypatch.setattr(sessions, "digest", observe)
    for _ in range(2):
        assert encode(workflows.verify(package, trust)) == encode(expected)
    assert len(seen) == 2


def test_fixed_replay_binds_current_messages_and_reply():
    cache = sessions.ReplayOpenings(1)
    session = start("synthetic")
    session.tools = {}
    session.replay_openings = cache
    answer = reply(session, "amber")
    for key in ("content", "role"):
        changed = deepcopy(session)
        changed.replay_openings = cache
        changed.messages[0][key] += " amended"
        with pytest.raises(ValueError, match="session request identity differs"):
            changed.apply(answer)
    assert cache.bind(session.messages, False) == (digest(session.messages), None)
    with pytest.raises(ValueError, match="simulated token"):
        session.apply(dict(answer, input_tokens=1))
    session.apply(answer)
    assert session.record()["answer"] == "amber"
    for value in (True, 1, -0.0, 0.0):
        session.messages[0]["extra"] = value
        assert cache.bind(session.messages, True) == (digest(session.messages), None)


@pytest.fixture(params=[False, True])
def frozen_judge(tmp_path, request):
    plan, trust, key = generate(
        tmp_path, selection=["writing"], batch_size=1, compact=request.param
    )
    journal = tmp_path / "journal"
    for role in ("baseline", "subject", "judge"):
        assert workflows.collect(plan, trust, key, journal, role)["complete"]
    store = collection.Store(read(plan), read(trust), journal, journal=True)
    assert store.stage("baseline") and store.stage("subject")
    return store


def test_journal_binds_only_adjacent_judge_openings(frozen_judge, monkeypatch):
    store = frozen_judge
    seen = []

    def observe(value):
        result = digest(value)
        if (
            isinstance(value, list)
            and value
            and isinstance(value[0], dict)
            and "content" in value[0]
        ):
            seen.append(result)
        return result

    monkeypatch.setattr(sessions, "digest", observe)
    for _ in range(2):
        seen.clear()
        assert store.stage("judge")
        rows = store.records["judge"]
        assert list(rows) == [
            job["id"] for job in schedule.jobs(store.plan, "judge", store.records)
        ]
        # Two variants, each with four identical openings in separate signed pages.
        histories = [row["events"][0]["history"] for row in rows.values()]
        assert len(rows) == 8 and histories == [histories[0]] * 4 + [histories[4]] * 4
        assert seen == [histories[0], histories[4]]


def test_journal_still_checks_every_judge_trial(frozen_judge, monkeypatch):
    store = frozen_judge
    assert store.stage("judge")
    jobs = schedule.jobs(store.plan, "judge", store.records)[:2]
    rows = [
        {
            k: v
            for k, v in store.records["judge"][j["id"]].items()
            if k not in ("shard", "attempts")
        }
        for j in jobs
    ]

    def validate():
        collection._validate(
            store.plan,
            "judge",
            jobs,
            rows,
            {},
            store.trust["plan"],
            openings=store._judge,
        )

    for key in ("answer", "question", "reference", "rubric"):
        with monkeypatch.context() as change:
            change.setitem(jobs[1]["prompt"], key, jobs[1]["prompt"][key] + "!")
            with pytest.raises(ValueError, match="history mismatch"):
                validate()
    with monkeypatch.context() as change:
        change.setitem(rows[1], "id", rows[0]["id"])
        with pytest.raises(ValueError, match="misordered case"):
            validate()
    with monkeypatch.context() as change:
        change.setitem(rows[1]["events"][0]["reply"], "input_tokens", 0)
        with pytest.raises(ValueError, match="simulated token"):
            validate()
    with monkeypatch.context() as change:
        change.setitem(rows[1], "answer", "counterfeit")
        with pytest.raises(ValueError, match="session trace differs"):
            validate()
    validate()


def test_journal_reauthenticates_identical_judge_inputs(frozen_judge, monkeypatch):
    store = frozen_judge
    assert store.stage("judge")
    for key, replacement in (("seed", 42), ("revision", "other")):
        with monkeypatch.context() as change:
            change.setitem(store.plan["judge"], key, replacement)
            with pytest.raises(ValueError, match="provider receipt"):
                store.stage("judge")
    with monkeypatch.context() as change:
        change.setitem(store.plan["subject"], "revision", "other")
        change.setitem(store.trust, "plan", digest(store.plan))
        with pytest.raises(ValueError, match="checkpoint inputs differ"):
            store.stage("judge")
    for suffix in (".1.start", ".json"):
        path = store.root / ("judge-000001" + suffix)
        original = path.read_bytes()
        path.write_bytes((store.root / ("judge-000000" + suffix)).read_bytes())
        with pytest.raises(
            ValueError, match="admission and checkpoint differ|checkpoint inputs differ"
        ):
            store.stage("judge")
        path.write_bytes(original)
    assert store.stage("judge")
