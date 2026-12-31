from copy import deepcopy

import pytest

from examples.workflow_review import criteria as sample
from invarlock.evidence_pack_publication import _load_private_key
from invarlock.workflows import collect, expectations, publish, ratings, verify
from invarlock.workflows.contracts import digest, encode, read, signed, validate
from tests.workflows.test_criterion_review import CRITERIA, masked, panel


def ballots(root, people, tasks, mark="pass"):
    submitted = {}
    for who, (key, _sk) in people.items():
        task = tasks[who]
        decisions = {
            k: (
                {row["id"]: mark for row in item["criteria"]}
                if "criteria" in item
                else 1
            )
            for k, item in task["items"].items()
        }
        path = root / ("ballot-" + who[7:] + ".json")
        ratings.ballot(task, key, decisions, path)
        submitted[who] = read(path)
    return submitted


def test_submitted_type_checked(tmp_path):
    path, trust, key, people, work, tasks = masked(tmp_path)
    ballots(tmp_path, people, tasks)
    collect(path, trust, key, work, "judge")
    page = work / "ballots.json"
    body = read(page)["body"]
    body["ballots"] = list(body["ballots"])
    page.write_bytes(encode(signed(body, _load_private_key(key))))
    with pytest.raises(ValueError):
        collect(path, trust, key, work, "judge")


@pytest.mark.parametrize(
    "defect", ["token", "question", "answer", "reference", "rubric", "empty"]
)
def test_malformed_detached_task_cannot_be_signed(tmp_path, defect):
    reviewer = sample.signer(tmp_path / "key")
    token = digest("token")
    item = {
        "question": "Q",
        "reference": "R",
        "rubric": "G",
        "answer": "A",
        "criteria": CRITERIA,
    }
    task = {
        "format": "invarlock/masked-tasks-v2",
        "reviewer": reviewer,
        "items": {token: item},
    }
    score = {"scope": "pass", "grounding": "pass"}
    if defect == "token":
        token = "subject/example"
        task["items"] = {token: item}
    elif defect == "empty":
        task["format"] = "invarlock/masked-tasks-v1"
        task["items"] = {}
    elif defect == "answer":
        item["answer"] = None
    else:
        item[defect] = {"model": "subject"}
    with pytest.raises(ValueError):
        ratings.ballot(
            task,
            tmp_path / "key",
            dict.fromkeys(task["items"], score),
            tmp_path / "output",
        )


def test_mixed_downgrade_does_not_replay(tmp_path):
    path, trust, key, people, work, tasks = masked(tmp_path, mixed=True)
    changed = deepcopy(tasks)
    for t in changed.values():
        for item in t["items"].values():
            if item.pop("criteria", None):
                break
    submitted = ballots(tmp_path, people, changed)
    with pytest.raises(ValueError, match="masked assignment"):
        ratings.decisions(tasks, submitted)
    with pytest.raises(ValueError, match="masked assignment"):
        collect(path, trust, key, work, "judge")


def test_frozen_decision_still_checked(tmp_path):
    path, trust, key, people, work, tasks = masked(tmp_path, mixed=True)
    ballots(tmp_path, people, tasks)
    collect(path, trust, key, work, "judge")
    page = work / "judge-000000.json"
    data = read(page)["body"]
    row = next(r for r in data["rows"] if "marks" in r)
    row["marks"][0] = "fail"
    page.write_bytes(encode(signed(data, _load_private_key(key))))
    with pytest.raises(ValueError, match="reviewer record mismatch"):
        collect(path, trust, key, work, "judge")


def test_role_and_collector_separation(tmp_path):
    path, trust, key, people = panel(tmp_path)
    signer = read(trust)["signer"]
    original = read(path)
    for defect in ("overlap", "collector", "duplicated", "adj"):
        plan = deepcopy(original)
        rating = plan["workflows"][0]["rating"]
        if defect == "overlap":
            rating["adjudicator"] = rating["reviewers"][0]
        if defect == "collector":
            rating["reviewers"][0] = signer
        if defect == "duplicated":
            rating["reviewers"][0] = rating["reviewers"][1]
        if defect == "adj":
            rating["adjudicator"] = signer
        with pytest.raises(ValueError):
            validate(plan, expectations(plan, signer))


def test_max_entries(tmp_path):
    key = tmp_path / "key"
    reviewer = sample.signer(key)
    criteria = [dict(CRITERIA[0], id="a" * 38 + f"{i:02}") for i in range(16)]
    item = {
        "question": "Q",
        "reference": "R",
        "rubric": "G",
        "answer": "A",
        "criteria": criteria,
    }
    items = {digest(i): item for i in range(16)}
    task = {"format": "invarlock/masked-tasks-v2", "reviewer": reviewer, "items": items}
    score = {c["id"]: "abstain" for c in criteria}
    ratings.ballot(task, key, dict.fromkeys(items, score), tmp_path / "output")
    doc = read(tmp_path / "output")
    observed = ratings.decisions({reviewer: task}, {reviewer: doc})
    assert all(v == ["abstain"] * 16 for v in observed.values())
    row = {
        "id": "/".join(["a" * 96] * 3) + "/baseline/32",
        "reviewer": reviewer,
        **ratings.observation(next(iter(observed.values()))),
    }
    size = len(encode(row))
    entry = len(encode({next(iter(items)): next(iter(observed.values()))}))
    envelope = len(encode({reviewer: doc}))
    assert size <= 1024 and entry <= 256 and envelope <= 1024 + 16 * 256


def test_independent_v1_replay(tmp_path):
    path, trust, key, people = panel(tmp_path)
    plan = read(path)
    plan["format"] = "invarlock/workflow-plan-v1"
    w = plan["workflows"][0]
    del w["rating"]["method"]
    del w["scenarios"][0]["variants"][0]["criteria"]
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    path.write_bytes(encode(plan))
    journal = tmp_path / "journal"
    for phase in ("baseline", "subject", "mask"):
        collect(path, trust, key, journal, phase)
    for who, (_private, sk) in people.items():
        task = read(tmp_path / f"tasks-{who[7:]}.json")
        assert task["format"] == "invarlock/masked-tasks-v1"
        ballot = signed(
            {
                "format": "invarlock/workflow-ballot-v1",
                "tasks": digest(task),
                "decisions": dict.fromkeys(task["items"], 1),
            },
            sk,
        )
        (tmp_path / f"ballot-{who[7:]}.json").write_bytes(encode(ballot))
    for phase in ("checks", "judge"):
        collect(path, trust, key, journal, phase)
    result = publish(path, trust, key, journal, tmp_path / "pack")
    assert (
        result["policy_result"] == "pass" and verify(tmp_path / "pack", trust) == result
    )


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_detached_answer_uses_session_byte_ceiling(tmp_path, version):
    key = tmp_path / "key"
    reviewer = sample.signer(key)
    token = digest("token")
    item = {
        "question": "Q",
        "reference": "R",
        "rubric": "G",
        "answer": "é" * 524288,
    }
    score = 1
    if version == "v2":
        item["criteria"] = CRITERIA
        score = {"scope": "pass", "grounding": "pass"}
    task = {
        "format": f"invarlock/masked-tasks-{version}",
        "reviewer": reviewer,
        "items": {token: item},
    }
    ratings.ballot(task, key, {token: score}, tmp_path / "valid")
    item["answer"] += "!"
    with pytest.raises(ValueError, match="invalid masked prompt"):
        ratings.ballot(task, key, {token: score}, tmp_path / "oversized")
    assert not (tmp_path / "oversized").exists()
