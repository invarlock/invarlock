"""A partial restore may combine valid pages into an impossible worker schedule."""

import pytest

from invarlock.workflows import collect, collection, expectations, publish, verify
from invarlock.workflows.contracts import encode, read
from tests.workflows.test_all_collection import _invoke
from tests.workflows.test_continuous import setup_plan
from tests.workflows.test_qualification_journey import _simulate


def _restored(tmp_path, monkeypatch, *, full):
    path, trust, key = setup_plan(tmp_path, "writing", 2)
    plan = read(path)
    plan["subject"]["batch_size"] = 4
    plan["subject"]["settings"].update(token_evidence="sha256-v1", stop_ids=[257])
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    journal, backup = tmp_path / "journal", tmp_path / "backup"
    assert collect(path, trust, key, journal, "baseline")["complete"]
    for root in (journal, backup):
        with monkeypatch.context() as mp:
            _simulate(mp, tmp_path, change_tokens=False)
            result = collect(path, trust, key, root, "subject")
            assert result["complete"] and result["scheduler"]["peak_requests"] == 4
    for entry in backup.iterdir():
        if full or entry.name.startswith("subject-000002."):
            (journal / entry.name).write_bytes(entry.read_bytes())
    return path, trust, key, journal


@pytest.mark.parametrize("stage", ["subject", "judge"])
def test_reject_conflicting_restored_cohorts(tmp_path, monkeypatch, stage):
    args = _restored(tmp_path, monkeypatch, full=False)
    before = {p.name: p.read_bytes() for p in args[-1].iterdir()}

    def unexpected(*args, **kwargs):
        pytest.fail("dispatch after conflicting cohort restoration")

    monkeypatch.setattr(collection, "worker", unexpected)
    with pytest.raises(ValueError, match="admission cohort shared across workers"):
        collect(*args, stage)
    assert before == {p.name: p.read_bytes() for p in args[-1].iterdir()}


def test_consistent_restored_cohort(tmp_path, monkeypatch):
    args = _restored(tmp_path, monkeypatch, full=True)
    assert collect(*args, "subject")["complete"]
    assert collect(*args, "judge")["records"] == 16
    out = tmp_path / "review"
    assert publish(*args, out) == verify(out, args[1])


@pytest.mark.parametrize("when", ["cached", "partial", "mixed"])
def test_restore_before_grading_or_resuming(tmp_path, monkeypatch, when):
    path, trust, key = setup_plan(tmp_path, "writing", 4)
    plan = read(path)
    plan["subject"]["batch_size"] = 8
    plan["subject"]["settings"].update(token_evidence="sha256-v1", stop_ids=[257])
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    args = path, trust, key
    journal = tmp_path / "journal"
    backup = tmp_path / "backup"
    with monkeypatch.context() as mp:
        _simulate(mp, tmp_path, change_tokens=False)
        assert collect(*args, backup, "subject")["complete"]

    def restore():
        for suffix in (".1.start", ".json"):
            name = "subject-000002" + suffix
            (journal / name).write_bytes((backup / name).read_bytes())

    if when == "partial":
        with monkeypatch.context() as mp:
            _simulate(mp, tmp_path, change_tokens=False)
            assert collect(*args, journal, "subject")["complete"]
        restore()
        (journal / "subject-000007.json").unlink()
        before = {f.name: f.read_bytes() for f in journal.iterdir()}
        machines = _simulate(monkeypatch, tmp_path, change_tokens=False)
        with pytest.raises(ValueError, match="admission cohort shared across workers"):
            collect(*args, journal, "subject")
        assert not machines
        assert {f.name: f.read_bytes() for f in journal.iterdir()} == before
    else:
        _simulate(monkeypatch, tmp_path, change_tokens=False)
        original = collection.Store.stage

        def disturb(self, role, **kwargs):
            outcome = original(self, role, **kwargs)
            if role == "subject" and kwargs.get("execute") and when == "cached":
                restore()
            return outcome

        monkeypatch.setattr(collection.Store, "stage", disturb)
        status, outcome = _invoke(args)
        if when == "cached":
            assert (
                status == 2
                and outcome["verified"] is False
                and "cohort" in outcome["error"]
            )
            assert not list(journal.glob("judge-*"))
        else:
            assert status == 0 and outcome["verified"]
