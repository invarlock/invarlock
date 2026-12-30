"""The task file and signed ballot must commit to exactly the same bytes."""

import pytest

from examples.workflow_review.criteria import signer
from invarlock.evidence_pack_publication import _load_private_key
from invarlock.workflows import ratings
from invarlock.workflows.contracts import digest, encode, read, signed
from tests.workflows.test_criterion_review import CRITERIA


@pytest.mark.parametrize("mixed", [False, True])
def test_streamed_tasks_preserve_exact_ballot_and_identity(
    tmp_path, monkeypatch, mixed
):
    key = tmp_path / "key"
    reviewer = signer(key)
    items = {}
    decisions = {}
    expected = {}
    for i in reversed(range(12)):
        token = digest(i)
        items[token] = {
            "question": 'Mention "items":{} and \\ then 東京 🧭.\n',
            "reference": "A\x00B\tC" * 3000,
            "rubric": "Follow the instructions.",
            "answer": "Réponse\r\n" + str(i),
        }
        if mixed and i % 2:
            items[token]["criteria"] = CRITERIA
            decisions[token] = {"scope": "pass", "grounding": "abstain"}
            expected[token] = ["abstain", "pass"]
        else:
            decisions[token] = expected[token] = 0.5 if i else None
    version = "v2" if mixed else "v1"
    task = {
        "items": items,
        "reviewer": reviewer,
        "format": f"invarlock/masked-tasks-{version}",
    }
    original = signed(
        {
            "format": f"invarlock/workflow-ballot-{version}",
            "tasks": digest(task),
            "decisions": expected,
        },
        _load_private_key(key),
    )

    def no_full_task(value):
        assert value is not task, "serialized the full assignment"
        return digest(value)

    monkeypatch.setattr(ratings, "digest", no_full_task)
    output = tmp_path / "ballot.json"
    ratings.ballot(task, key, decisions, output)
    assert output.read_bytes() == encode(original)
    assert ratings.decisions({reviewer: task}, {reviewer: read(output)}) == expected
    chunks = list(ratings.task_chunks(task))
    assert max(map(len, chunks)) <= 64 * 1024
    assert len(chunks) > 1 and b"".join(chunks) == encode(task)
    items[token]["answer"] += "!"
    with pytest.raises(ValueError, match="masked assignment"):
        ratings.decisions({reviewer: task}, {reviewer: original})


def test_streaming_preserves_duplicate_identity_checks(tmp_path):
    key = tmp_path / "key"
    reviewer = signer(key)
    token = digest("same")
    item = {
        "question": "Question",
        "reference": "",
        "answer": "Answer",
        "rubric": "Apply both criteria.",
        "criteria": [CRITERIA[0], CRITERIA[0]],
    }
    task = {
        "format": "invarlock/masked-tasks-v2",
        "reviewer": reviewer,
        "items": {token: item},
    }
    output = tmp_path / "ballot.json"
    with pytest.raises(ValueError, match="duplicate criterion"):
        ratings.ballot(task, key, {token: {"grounding": "pass"}}, output)
    assert not output.exists()

    raw = b"".join(ratings.task_chunks(task))
    pair = encode({token: item}, newline=False)[1:-1]
    path = tmp_path / "task.json"
    path.write_bytes(raw.replace(pair, pair + b"," + pair))
    with pytest.raises(ValueError, match="strict JSON"):
        read(path)


def test_streaming_keeps_canonical_encoding_errors(tmp_path):
    from invarlock.evidence_pack_contract import EvidencePackError

    key = tmp_path / "key"
    reviewer = signer(key)
    token = digest("same")
    item = {"question": "\ud800", "reference": "", "answer": "A", "rubric": "G"}
    task = {
        "format": "invarlock/masked-tasks-v1",
        "reviewer": reviewer,
        "items": {token: item},
    }
    output = tmp_path / "ballot.json"
    with pytest.raises(EvidencePackError, match="canonical JSON"):
        ratings.ballot(task, key, {token: None}, output)
    assert not output.exists()
