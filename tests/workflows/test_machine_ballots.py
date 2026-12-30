"""External machine trials stay bound to an approved masked assignment."""

from copy import deepcopy

import pytest

from examples.workflow_review.criteria import CRITERIA, signer
from invarlock.evidence_pack_publication import _load_private_key
from invarlock.workflows import ratings
from invarlock.workflows.contracts import digest, encode, read, signed


def member(who):
    return {
        "signer": who,
        "model": "reviewer",
        **{k: digest(k) for k in ("revision", "runtime", "settings", "template")},
    }


def trial(status="graded", decision=1):
    return {
        "status": status,
        "response": None if status == "infrastructure" else digest("retained response"),
        "decision": decision,
    }


def item():
    return {
        "question": "How many?",
        "reference": "Four.",
        "answer": "4",
        "rubric": "Use the reference.",
    }


def assignment(who):
    return {
        "format": "invarlock/masked-machine-tasks-v1",
        "reviewer": who,
        "machine": member(who),
        "items": {digest("token"): item()},
    }


def sign(tasks, key, trials, output):
    ratings.machine_ballot(
        tasks,
        key,
        trials,
        output,
        expected_tasks=digest(tasks),
        expected_machine=digest(tasks["machine"]),
    )


def test_reject_changed_answer_with_earlier_approval(tmp_path):
    key, output = tmp_path / "key", tmp_path / "ballot"
    task = assignment(signer(key))
    token = next(iter(task["items"]))
    approved = digest(task)
    task["items"][token]["answer"] = "5"
    with pytest.raises(ValueError):
        ratings.machine_ballot(
            task,
            key,
            {token: trial()},
            output,
            expected_tasks=approved,
            expected_machine=digest(task["machine"]),
        )
    assert not output.exists()


def test_machine_task_and_authenticated_scalar_trial(tmp_path):
    key, output = tmp_path / "key", tmp_path / "ballot"
    who = signer(key)
    job = {"id": "events/order/a/subject/0", "reviewer": who, "prompt": item()}
    panel = {"format": "invarlock/machine-panel-v1", "members": [member(who)]}
    approved = digest("approved")
    token = digest([approved, job["id"], job["prompt"]])
    tasks = ratings.assignments(approved, [job], panel=panel)
    task = tasks[who]
    assert task == assignment(who) | {"items": {token: item()}}
    assert b"".join(ratings.task_chunks(task)) == encode(task)
    trials = {token: trial(decision=0.125)}
    sign(task, key, trials, output)
    original = independently_signed(key, task, trials)
    assert original == read(output)
    assert ratings.decisions(tasks, {who: original}) == trials
    tampered = deepcopy(original)
    tampered["body"]["trials"][token]["response"] = digest("other")
    with pytest.raises(ValueError):
        ratings.decisions(tasks, {who: tampered})


def independently_signed(key, task, trials, **overrides):
    return signed(
        {
            "format": "invarlock/machine-ballot-v1",
            "tasks": digest(task),
            "machine": digest(task["machine"]),
            "trials": trials,
            **overrides,
        },
        _load_private_key(key),
    )


def rejected_both(tmp_path, key, who, task, trials, *, wire=None):
    """An otherwise valid signature cannot excuse a malformed observation."""
    output = tmp_path / "unsigned"
    with pytest.raises(ValueError):
        sign(task, key, trials, output)
    assert not output.exists()
    submitted = independently_signed(key, task, trials if wire is None else wire)
    with pytest.raises(ValueError):
        ratings.decisions({who: task}, {who: submitted})


def test_independent_machine_approval_and_reviewer_required(tmp_path):
    key, output = tmp_path / "key", tmp_path / "ballot"
    who = signer(key)
    task = assignment(who)
    trials = {digest("token"): trial()}
    with pytest.raises(ValueError, match="approval"):
        ratings.machine_ballot(
            task,
            key,
            trials,
            output,
            expected_tasks=digest(task),
            expected_machine=digest(dict(member(who), settings=digest("changed"))),
        )
    other = tmp_path / "other"
    signer(other)
    with pytest.raises(ValueError, match="assignment"):
        sign(task, other, trials, output)
    assert not output.exists()
    with pytest.raises(ValueError, match="signer"):
        ratings.decisions({who: task}, {who: independently_signed(other, task, trials)})
    for overrides in (
        {"format": "invarlock/workflow-ballot-v1"},
        {"machine": digest("different")},
        {"tasks": digest("different")},
        {"note": "unapproved"},
    ):
        submitted = independently_signed(key, task, trials, **overrides)
        with pytest.raises(ValueError):
            ratings.decisions({who: task}, {who: submitted})


def test_mode_separation_and_unique_assignment_tokens(tmp_path):
    key, other = tmp_path / "one", tmp_path / "two"
    a, b = signer(key), signer(other)
    task = assignment(a)
    token = digest("token")
    human = ratings.task_header(a)
    human["items"][token] = item()
    with pytest.raises(ValueError):
        ratings.ballot(task, key, {token: 1}, tmp_path / "human")
    with pytest.raises(ValueError):
        ratings.machine_ballot(
            human,
            key,
            {token: trial()},
            tmp_path / "machine",
            expected_tasks=digest(human),
            expected_machine=digest(member(a)),
        )
    tasks = {a: task, b: assignment(b)}
    ballots = {
        who: independently_signed(k, tasks[who], {token: trial()})
        for who, k in [(a, key), (b, other)]
    }
    with pytest.raises(ValueError, match="duplicate machine"):
        ratings.decisions(tasks, ballots)
    with pytest.raises(ValueError, match="mixed"):
        ratings.decisions({a: human, b: tasks[b]}, ballots)


def test_task_order_missing_answer_and_pinned_repetition():
    who, other = digest("one"), digest("two")
    panel = {
        "format": "invarlock/machine-panel-v1",
        "members": [member(who), member(other)],
    }
    plan = digest("approved")
    prompt = dict(item(), reference="a" * 1024)
    jobs = [
        {"id": f"events/order/a/{side}/{rep}", "reviewer": reviewer, "prompt": prompt}
        for side in ["subject", "baseline"]
        for rep, reviewer in enumerate([who, other])
    ]
    jobs.append(
        {
            **jobs[0],
            "id": "events/order/b/subject/0",
            "prompt": dict(prompt, answer=None),
        }
    )
    tasks = ratings.assignments(plan, jobs, panel=panel)
    reverse = ratings.assignments(plan, list(reversed(jobs)), panel=panel)
    assert tasks == reverse
    for reviewer, task in tasks.items():
        tokens = sorted(
            digest([plan, j["id"], prompt])
            for j in jobs[:-1]
            if j["reviewer"] == reviewer
        )
        assert list(task["items"]) == list(reverse[reviewer]["items"]) == tokens
        assert task == assignment(reviewer) | {"items": dict.fromkeys(tokens, prompt)}
    with pytest.raises(ValueError, match="duplicate"):
        ratings.assignments(plan, jobs + [jobs[0]], panel=panel)
    with pytest.raises(ValueError, match="unassigned"):
        ratings.assignments(
            plan, [dict(jobs[0], reviewer=digest("missing"))], panel=panel
        )


def test_closed_items_and_assignment_inventory(tmp_path):
    key = tmp_path / "key"
    who = signer(key)
    token = digest("token")
    task = assignment(who)
    trials = {token: trial()}
    for invalid in (
        [],
        {},
        {digest("other"): trial()},
        {**trials, digest("more"): trial()},
    ):
        rejected_both(tmp_path, key, who, task, invalid)
    for changed in (
        dict(task, role="primary"),
        dict(task, reviewer=digest("other")),
        dict(task, machine=member(digest("other"))),
        dict(task, machine=dict(member(who), template=digest("template") + "\n")),
        dict(task, machine=dict(member(who), sibling="other")),
        dict(task, format="invarlock/masked-tasks-v1"),
        dict(task, items={}),
        dict(task, items={token + "\n": item()}),
        dict(task, items={token: dict(item(), side="subject")}),
        dict(task, items={token: dict(item(), answer=None)}),
    ):
        rejected_both(
            tmp_path, key, who, changed, dict.fromkeys(changed["items"], trial())
        )


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        {},
        dict(trial(), details="private"),
        trial("unsupported"),
        trial("abstained", 0),
        trial("graded", None),
        trial("malformed", 1),
        trial("infrastructure", 0),
        trial(decision=True),
        trial(decision=False),
        trial(decision=1.01),
        trial(decision=-0.01),
        trial(decision="1"),
        trial(decision=[]),
        dict(trial(), response=None),
        dict(trial("malformed", None), response=None),
        dict(trial("abstained", None), response=None),
        dict(trial("infrastructure", None), response=digest("not returned")),
        dict(trial(), response=digest("response") + "\n"),
        dict(trial(), response=digest("response").upper()),
        dict(trial(), response=True),
    ],
)
def test_strict_machine_trial_on_sign_and_replay(tmp_path, invalid):
    key = tmp_path / "key"
    who = signer(key)
    rejected_both(tmp_path, key, who, assignment(who), {digest("token"): invalid})


def test_mixed_criteria_and_scalar_observations(tmp_path):
    key, output = tmp_path / "key", tmp_path / "ballot"
    who = signer(key)
    task = assignment(who)
    criteria = dict(item(), criteria=CRITERIA)
    trials = {digest("token"): trial("abstained", None)}
    expected = trials.copy()
    for status, marks, rating in [
        ("graded", ["pass", "pass"], 1),
        ("graded", ["abstain", "fail"], 0),
        ("abstained", ["pass", "abstain"], None),
        ("abstained", ["abstain", "abstain"], None),
        ("malformed", None, None),
        ("infrastructure", None, None),
    ]:
        token = digest([status, marks])
        task["items"][token] = criteria
        named = None if marks is None else {"returns": marks[1], "shipments": marks[0]}
        trials[token] = trial(status, named)
        expected[token] = trial(status, marks)
        observed = ratings.observation(marks)
        assert observed["answer"] == encode({"rating": rating}).decode()
        assert observed.get("marks") == marks
    sign(task, key, trials, output)
    ballot = read(output)
    assert ballot["body"]["trials"] == expected
    assert ratings.decisions({who: task}, {who: ballot}) == expected
    assert b"retained response" not in output.read_bytes()
    with pytest.raises(ValueError):
        sign(task, key, expected, tmp_path / "unnamed")
    with pytest.raises(ValueError):
        ratings.decisions({who: task}, {who: independently_signed(key, task, trials)})


def test_inconclusive_criteria_and_unavailable_trials(tmp_path):
    key = tmp_path / "key"
    who = signer(key)
    task = assignment(who)
    token = digest("token")
    task["items"][token]["criteria"] = CRITERIA
    for status, marks in [
        ("graded", ["pass", "abstain"]),
        ("abstained", ["fail", "abstain"]),
        ("abstained", ["pass", "pass"]),
        ("abstained", None),
        ("graded", ["pass"]),
        ("graded", ["pass", 1]),
        ("malformed", ["fail", "pass"]),
        ("infrastructure", ["pass", "pass"]),
    ]:
        named = (
            None
            if marks is None
            else dict(zip(("shipments", "returns"), marks, strict=False))
        )
        rejected_both(
            tmp_path,
            key,
            who,
            task,
            {token: trial(status, named)},
            wire={token: trial(status, marks)},
        )
    for malformed in (
        [],
        [CRITERIA[0]] * 2,
        [dict(CRITERIA[0], requirement=" ")],
        CRITERIA * 9,
    ):
        task["items"][token]["criteria"] = malformed
        rejected_both(tmp_path, key, who, task, {token: trial("infrastructure", None)})


def test_bounded_machine_ballot_read_and_replay(tmp_path, monkeypatch):
    from invarlock.workflows.storage import (
        machine_ballot_bytes,
        machine_ballots_page_bytes,
    )

    key = tmp_path / "key"
    who = signer(key)
    task = assignment(who)
    tasks = {who: task}
    path = tmp_path / f"ballot-{who[7:]}.json"
    sign(task, key, {digest("token"): trial()}, path)
    ballot = read(path)
    limit = machine_ballot_bytes(1)
    path.write_bytes(encode(ballot).ljust(limit, b" "))
    assert ratings.ballots(tmp_path, tasks) == {who: ballot}
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="byte limit"):
        ratings.ballots(tmp_path, tasks)
    with pytest.raises(ValueError, match="reviewer limit"):
        ratings.decisions(tasks, {who: dict(ballot, extra="x" * limit)})
    monkeypatch.setattr(ratings, "PAGE_LIMIT", machine_ballots_page_bytes(1, 1) - 1)
    with pytest.raises(ValueError, match="page limit"):
        ratings.ballots(tmp_path, tasks)
    with pytest.raises(ValueError, match="page limit"):
        ratings.decisions(tasks, {who: ballot})


def test_detached_items_must_be_an_object_on_signing_and_replay(tmp_path):
    key = tmp_path / "key"
    who = signer(key)
    task = assignment(who)
    del task["items"]
    for changed in (task, dict(task, items=None), dict(task, items=[])):
        rejected_both(tmp_path, key, who, changed, {})


def test_reviewer_checks_page_budget_before_publication(tmp_path, monkeypatch):
    from invarlock.workflows.storage import machine_ballots_page_bytes

    key, output = tmp_path / "key", tmp_path / "ballot"
    task = assignment(signer(key))
    monkeypatch.setattr(ratings, "PAGE_LIMIT", machine_ballots_page_bytes(1, 1) - 1)
    with pytest.raises(ValueError, match="page limit"):
        sign(task, key, {digest("token"): trial()}, output)
    assert not output.exists()
