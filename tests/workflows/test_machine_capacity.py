"""Reserve external machine votes before a deployment or reviewer starts."""

import pytest

from invarlock import workflows
from invarlock.evidence_pack_publication import _load_private_key
from invarlock.workflows import ratings, schedule, storage
from invarlock.workflows.contracts import SIDES, cases, digest, encode, read, signed
from tests.workflows.test_criterion_review import panel
from tests.workflows.test_volumes import repin, volumes


def _machines(people):
    return {
        "format": "invarlock/machine-panel-v1",
        "members": [
            {
                "signer": signer,
                "model": "m" * (96 - i),
                **{
                    name: digest(name)
                    for name in ("revision", "runtime", "settings", "template")
                },
            }
            for i, signer in enumerate(people)
        ],
    }


def _tasks(plan):
    records = {
        side: {
            slot: {"answer": "\0" * plan["limits"]["bytes"]} for slot, *_ in cases(plan)
        }
        for side in SIDES
    }
    return ratings.assignments(
        digest(plan), schedule.jobs(plan, "judge", records), panel=plan["machine_panel"]
    )


def test_one_signed_ballot_page_must_fit_before_collection(tmp_path):
    path, _, key, people = panel(tmp_path)
    plan = read(path)
    plan["packaging"] = volumes(65536)
    plan["limits"]["bytes"] = 64
    workflow = plan["workflows"][0]
    scenario = workflow["scenarios"][0]
    variant = scenario["variants"][0]
    variant["prompt"] = "Summarize."
    variant["criteria"] = [
        dict(variant["criteria"][0], id=f"check_{n}") for n in range(16)
    ]
    workflow["scenarios"] = [dict(scenario, id=f"case-{n}") for n in range(14)]
    # The historical human projection fits exactly. A machine trial also
    # binds a response digest and status, even when all criteria abstain.
    human = storage.project(plan)
    assert human["storage_warning"] is None
    plan["machine_panel"] = _machines(people)
    assert storage.project(plan)["storage_warning"]
    tasks = _tasks(plan)
    for member in plan["machine_panel"]["members"]:
        reviewer = member["signer"]
        task = tasks[reviewer]
        trials = {
            token: {
                "status": "abstained",
                "response": digest(token),
                "decision": {
                    criterion["id"]: "abstain" for criterion in item["criteria"]
                },
            }
            for token, item in task["items"].items()
        }
        output = tmp_path / f"ballot-{reviewer[7:]}.json"
        ratings.machine_ballot(
            task,
            people[reviewer][0],
            trials,
            output,
            expected_tasks=digest(task),
            expected_machine=digest(member),
        )
        assert len(trials) == 28
        assert output.stat().st_size <= storage.machine_ballot_bytes(28)
    ballots = ratings.ballots(tmp_path, tasks)
    votes = ratings.decisions(tasks, ballots)
    assert len(votes) == 84
    # One member and its separator in the canonical trials map.
    token = next(iter(votes))
    assert len(encode({token: votes[token]})) - 2 == 355
    assert storage.machine_ballot_bytes(1) - storage.machine_ballot_bytes(0) == 384
    page = signed({"plan": digest(plan), "ballots": ballots}, _load_private_key(key))
    assert 32768 < len(encode(page)) <= storage.machine_ballots_page_bytes(84, 3)
    plan["packaging"] = volumes(131072)
    projection = storage.project(plan)
    assert projection["storage_warning"] is None
    assert (
        projection["projected_journal_bytes"] - human["projected_journal_bytes"]
        == 84 * (384 - 256) + 3 * 75
    )


@pytest.mark.parametrize("partitioned", [False, True])
def test_machine_journal_admission_and_native_vote(tmp_path, partitioned):
    path, trust, key, people = panel(tmp_path)
    plan = read(path)
    plan["machine_panel"] = _machines(people)
    if partitioned:
        plan["packaging"] = volumes()
    signer = next(iter(people))
    row = {
        "id": "/".join(["x" * 96] * 3 + ["baseline", "32"]),
        "reviewer": signer,
        "machine_status": "abstained",
        "response": digest("response"),
        **ratings.observation(["abstain"] * 16),
    }
    assert len(encode(row)) == 712
    assert len(encode(row)) <= storage.row_bytes(plan, "judge", row) == 1024
    reserved = storage.project(plan)["projected_journal_bytes"]
    plan["limits"]["journal_bytes"] = reserved - 1
    repin(path, trust, plan)
    assert workflows.storage_requirements(path, trust)["storage_warning"]
    with pytest.raises(ValueError, match="insufficient volume reservation"):
        workflows.preflight(path, trust)
    journal = tmp_path / "journal"
    with pytest.raises(ValueError, match="insufficient volume reservation"):
        workflows.collect(path, trust, key, journal, "baseline")
    assert not journal.exists()
    plan["limits"]["journal_bytes"] = reserved
    repin(path, trust, plan)
    assert workflows.preflight(path, trust)["storage_warning"] is None
    result = workflows.collect(path, trust, key, journal, "baseline")
    assert result["complete"] and result["journal_bytes"] <= reserved


def test_machine_task_header_counted_once_across_workflows(tmp_path, monkeypatch):
    path, trust, _, people = panel(tmp_path, mixed=True)
    plan = read(path)
    plan["limits"]["bytes"] = 64
    plan["machine_panel"] = _machines(people)
    plan["workflows"][1]["rating"].update(
        reviewers=list(people)[:1], repetitions=1, adjudicator=None
    )
    repin(path, trust, plan)
    tasks = _tasks(plan)
    sizes = [len(encode(t)) for t in tasks.values()]
    assert len(sizes) == 3
    result = workflows.storage_requirements(path, trust)["masked_tasks"]
    assert result == {
        "files": 3,
        "projected_bytes": sum(sizes),
        "largest_file_bytes": max(sizes),
        "warning": None,
    }
    monkeypatch.setattr(storage, "PLAN_LIMIT", max(sizes) - 1)
    preflight = workflows.preflight(path, trust)
    assert preflight["masked_tasks"]["warning"]
    assert preflight["storage_warning"] is None
