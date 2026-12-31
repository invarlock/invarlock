"""Freeze continuation admission policy across interrupted and completed runs."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from invarlock.workflows import collect, expectations, publish, verify
from invarlock.workflows.contracts import encode, read
from tests.workflows.test_continuous import install, setup_plan


def _set_policy(path, trust, enabled):
    plan = read(path)
    if enabled:
        plan["continuation_priority"] = "reserve-v1"
    else:
        plan.pop("continuation_priority", None)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))


def _snapshot(journal):
    return {p.name: p.read_bytes() for p in journal.iterdir()}


@pytest.mark.parametrize("enabled", [False, True], ids=["legacy", "reserve"])
def test_interrupted_policy_change_before_worker(tmp_path, monkeypatch, enabled):
    with TemporaryDirectory(dir=tmp_path) as scratch:
        root = Path(scratch)
        path, trust, key = setup_plan(root, "analysis", 1)
        _set_policy(path, trust, enabled)
        approved = read(trust)
        journal = root / "journal"

        def interrupt(engine, request):
            if request["add"]:
                engine.fail_at = 1

        machines = install(monkeypatch, interrupt)
        with pytest.raises(OSError, match="lost engine"):
            collect(path, trust, key, journal, "subject")
        initial = _snapshot(journal)
        assert len(machines) == 1
        assert initial and all(name.endswith(".1.start") for name in initial)

        resumed = install(monkeypatch)
        _set_policy(path, trust, not enabled)
        assert read(trust)["plan"] != approved["plan"]
        assert read(trust)["inventory"] == approved["inventory"]
        with pytest.raises(ValueError, match="different journal plan"):
            collect(path, trust, key, journal, "subject")
        assert not resumed and _snapshot(journal) == initial

        _set_policy(path, trust, enabled)
        assert read(trust) == approved
        result = collect(path, trust, key, journal, "subject")
        assert result["complete"] and result["records"] == 2
        assert len(resumed) == 1
        assert result["attempts"]["subject"] == {
            "batches": 2 + len(initial),
            "unresolved": len(initial),
        }
        assert all(
            (journal / name).read_bytes() == raw for name, raw in initial.items()
        )
        collect(path, trust, key, journal, "baseline")
        out = root / "published"
        assert publish(path, trust, key, journal, out) == verify(out, trust)


def test_completed_legacy_replay_never_opens_worker(tmp_path, monkeypatch):
    with TemporaryDirectory(dir=tmp_path) as scratch:
        root = Path(scratch)
        path, trust, key = setup_plan(root, "analysis", 1)
        assert "continuation_priority" not in read(path)
        journal = root / "journal"
        initial = install(monkeypatch)
        for role in ("baseline", "subject"):
            assert collect(path, trust, key, journal, role)["complete"]
        assert len(initial) == 1
        frozen = _snapshot(journal)
        expected = publish(path, trust, key, journal, root / "original")

        later = install(monkeypatch)
        result = collect(path, trust, key, journal, "subject")
        assert result["complete"] and result["records"] == 2
        out = root / "replayed"
        assert publish(path, trust, key, journal, out) == verify(out, trust) == expected
        assert _snapshot(out) == _snapshot(root / "original")
        assert not later and _snapshot(journal) == frozen
