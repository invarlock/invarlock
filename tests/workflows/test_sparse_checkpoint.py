"""Continuous collection binds admitted jobs and rechecks every retained page."""

from invarlock.workflows import collection
from tests.workflows.test_continuous import install, setup_plan


def test_partial_continuous_replay_binds_only_present_jobs(tmp_path, monkeypatch):
    args = setup_plan(tmp_path / "fixture", "analysis")
    machines = install(monkeypatch)
    journal = tmp_path / "journal"
    bound = set()
    base = collection.Store._base

    def count(self, role, index, *args):
        bound.add(index)
        return base(self, role, index, *args)

    monkeypatch.setattr(collection.Store, "_base", count)
    for seen in (1, 2):
        bound.clear()
        result = collection.collect(*args, journal, "subject", max_batches=1)
        assert result["records"] == seen and not result["complete"]
        assert bound == set(range(seen))
    assert collection.collect(*args, journal, "subject")["complete"]
    assert bound == set(range(6)) and len(machines) == 3
