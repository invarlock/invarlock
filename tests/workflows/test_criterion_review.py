"""A reviewer must grade every predeclared obligation on the frozen answer."""

import copy

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from examples.workflow_review.generate import generate
from invarlock.evidence_pack_integrity import public_key_fingerprint
from invarlock.workflows import collect, expectations, ratings, verify
from invarlock.workflows.contracts import digest, read, signed, validate
from invarlock.workflows.report import report
from tests.workflows.test_session_boundaries import approve, run

CRITERIA = [
    {
        "id": "grounding",
        "requirement": "Support the delivery statement.",
        "evidence": "Exhibit A reports deliveries, not purchases.",
    },
    {
        "id": "scope",
        "requirement": "Respect the limits of the source.",
        "evidence": "No returns were reported. The actual number is unknown.",
    },
]


def panel(root, *, mixed=False):
    names = ["synthesis", "writing"] if mixed else ["synthesis"]
    path, trust, key = generate(root, selection=names, variants=1, compact=True)
    plan = read(path)
    plan["judge"] = None
    people = {}
    for n in range(3):
        sk = Ed25519PrivateKey.generate()
        reviewer = public_key_fingerprint(sk.public_key())
        file = root / f"reader-{n}"
        file.write_bytes(
            sk.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
        people[reviewer] = (file, sk)
    for w in plan["workflows"]:
        w["rating"].update(reviewers=list(people)[:2], adjudicator=list(people)[2])
    w = plan["workflows"][0]
    w["rating"]["method"] = "all-required-v1"
    v = w["scenarios"][0]["variants"][0]
    v["criteria"] = copy.deepcopy(CRITERIA)
    approve(path, trust, plan)
    return path, trust, key, people


def masked(root, *, mixed=False):
    path, trust, key, people = panel(root, mixed=mixed)
    work = root / "journal"
    for stage in ("baseline", "subject", "mask"):
        collect(path, trust, key, work, stage)
    tasks = {person: read(root / f"tasks-{person[7:]}.json") for person in people}
    return path, trust, key, people, work, tasks


def test_reject_signed_criterion_downgrade():
    # A scalar accepted for a criterion item would bypass mandatory obligations.
    person = Ed25519PrivateKey.generate()
    reviewer = public_key_fingerprint(person.public_key())
    task = {
        "format": "invarlock/masked-tasks-v2",
        "reviewer": reviewer,
        "items": {
            digest("item"): {
                "question": "Q",
                "reference": "R",
                "answer": "A",
                "rubric": "G",
                "criteria": CRITERIA,
            }
        },
    }
    submitted = signed(
        {
            "format": "invarlock/workflow-ballot-v1",
            "tasks": digest(task),
            "decisions": {digest("item"): 1},
        },
        person,
    )
    with pytest.raises(ValueError):
        ratings.decisions({reviewer: task}, {reviewer: submitted})


def test_criterion_contract_rejections(tmp_path):
    path, trust, _, _ = panel(tmp_path)
    original = read(path)
    validate(original, read(trust))
    for defect in (
        "legacy",
        "absent",
        "duplicate",
        "unscheduled",
        "lower",
        "empty",
        "extra",
        "model",
        "bad id",
        "unknown",
        "oversized",
        "blank",
    ):
        plan = copy.deepcopy(original)
        w = plan["workflows"][0]
        v = w["scenarios"][0]["variants"][0]
        if defect == "legacy":
            plan["format"] = "invarlock/workflow-plan-v1"
        elif defect == "absent":
            del v["criteria"]
        elif defect == "duplicate":
            v["criteria"][0]["id"] = "scope"
        elif defect == "unscheduled":
            del w["rating"]["method"]
        elif defect == "lower":
            w["direction"] = "lower"
        elif defect == "empty":
            v["criteria"] = []
        elif defect == "extra":
            v["criteria"][0]["optional"] = True
        elif defect == "model":
            w["rating"].update(reviewers=[], adjudicator=None)
            plan["judge"] = plan["baseline"]
        elif defect == "bad id":
            v["criteria"][0]["id"] = "name\n"
        elif defect == "unknown":
            w["rating"]["method"] = "average"
        elif defect == "oversized":
            v["criteria"] = [dict(CRITERIA[0], id=f"item_{n}") for n in range(17)]
        else:
            v["criteria"][0]["evidence"] = "  "
        with pytest.raises(ValueError):
            validate(plan, expectations(plan, read(trust)["signer"]))
    original["workflows"][0]["scenarios"][0]["variants"][0]["criteria"].reverse()
    with pytest.raises(ValueError, match="inventory mismatch"):
        validate(original, read(trust))


def test_mixed_assignment_and_attributable_marks(tmp_path):
    path, trust, key, people, work, tasks = masked(tmp_path, mixed=True)
    for reviewer, task in tasks.items():
        assert task["format"] == "invarlock/masked-tasks-v2"
        assert len(task["items"]) == 4
        votes = {}
        for token, item in task["items"].items():
            if "criteria" in item:
                assert item["criteria"] == CRITERIA
                assert set(item) == {
                    "question",
                    "reference",
                    "rubric",
                    "answer",
                    "criteria",
                }
                votes[token] = {"scope": "pass", "grounding": "pass"}
            else:
                votes[token] = 1
        file, sk = people[reviewer]
        target = tmp_path / f"ballot-{reviewer[7:]}.json"
        subject = next(k for k in votes if isinstance(votes[k], dict))
        for bad in (
            None,
            1,
            {},
            ["pass", "pass"],
            {"scope": "pass"},
            {"scope": "pass", "grounding": True},
            {"scope": "pass", "grounding": "PASS"},
            {"scope": "pass", "grounding": "fail", "bonus": "pass"},
        ):
            with pytest.raises(ValueError):
                ratings.ballot(task, file, {**votes, subject: bad}, target)
            assert not target.exists()
        ratings.ballot(task, file, votes, target)
        doc = read(target)
        assert doc["body"]["format"] == "invarlock/workflow-ballot-v2"
        for bad in (1, None, ["pass"], ["pass", False], ["pass", "pass", "fail"]):
            body = copy.deepcopy(doc["body"])
            body["decisions"][subject] = bad
            with pytest.raises(ValueError):
                ratings.decisions({reviewer: task}, {reviewer: signed(body, sk)})
        altered = copy.deepcopy(task)
        altered["items"][subject]["criteria"][0]["evidence"] = "Different"
        with pytest.raises(ValueError):
            ratings.decisions({reviewer: altered}, {reviewer: doc})
    result = run(path, trust, key, work, tmp_path / "out")
    assert result["policy_result"] == "pass"
    assert "criterion_review" not in result["workflows"][1]["variants"][0]["subject"]


@pytest.mark.parametrize(
    "votes,expected,disputed",
    [
        (["pp", "pp", "ff"], 1, False),
        (["pf", "fp", "pp"], 0, False),
        (["fp", "fa", "pp"], 0, False),
        (["ap", "pp", "aa"], None, True),
        (["ap", "pp", "fp"], 0, True),
        (["fp", "pp", "pp"], 1, True),
    ],
)
def test_required_marks_keep_the_whole_answer_gate(tmp_path, votes, expected, disputed):
    path, trust, key, people, work, tasks = masked(tmp_path)
    states = {"p": "pass", "f": "fail", "a": "abstain"}
    for who, code in zip(people, votes, strict=True):
        task = tasks[who]
        decisions = dict.fromkeys(
            task["items"], {"grounding": states[code[0]], "scope": states[code[1]]}
        )
        ratings.ballot(
            task, people[who][0], decisions, tmp_path / f"ballot-{who[7:]}.json"
        )
    pack = tmp_path / "out"
    result = run(path, trust, key, work, pack)
    assert verify(pack, trust) == result
    row = result["workflows"][0]["variants"][0]["subject"]
    assert row["mechanical"] == 1 and row["score"] == expected
    assert row["disputed"] is disputed
    marks = row["criterion_review"]
    assert marks["grounding"]["primary"] == [states[v[0]] for v in votes[:2]]
    assert marks["scope"]["adjudicator"] == states[votes[2][1]]
    assert marks["scope"]["disagreement"] is (votes[0][1] != votes[1][1])
    assert (
        result["policy_result"]
        == {1: "pass", 0: "regression", None: "insufficient_evidence"}[expected]
    )
    html = tmp_path / "review.html"
    report(pack, trust, html=html, explain=True)
    assert "grounding" in html.read_text()
