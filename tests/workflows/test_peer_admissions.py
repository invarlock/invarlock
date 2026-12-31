"""A sequential deployment must not spend work beside an impossible peer history."""

import shutil

import pytest

from examples.workflow_review.generate import generate
from invarlock.workflows import collect, collection
from tests.workflows.test_continuous import install, setup_plan


def _refuse(args, role, monkeypatch):
    journal = args[-1]
    before = {p.name: p.read_bytes() for p in journal.iterdir()}

    def unexpected(*args, **kwargs):
        pytest.fail("opened the next worker beside inconsistent peer admissions")

    monkeypatch.setattr(collection, "worker", unexpected)
    with pytest.raises(ValueError, match="deployment"):
        collect(*args, role)
    assert before == {p.name: p.read_bytes() for p in journal.iterdir()}


@pytest.mark.parametrize(
    "damage",
    [
        "gap",
        "two-pending",
        "late-start",
        "stale-page",
        "stale-retry",
        "attempt-overflow",
        "extra-batch",
        "deleted-retry",
        "swapped-pages",
        "wrong-first-start",
        "pending-swap",
    ],
)
def test_impossible_fixed_peer_stops_new_worker(tmp_path, monkeypatch, damage):
    args = (
        *generate(tmp_path, selection=["analysis"], scenarios=4, batch_size=2),
        tmp_path / "journal",
    )
    journal = args[-1]
    assert collect(*args, "baseline")["complete"]
    first = journal / "baseline-000003.1.start"
    second = journal / "baseline-000003.2.start"
    last = journal / "baseline-000003.json"
    if damage == "gap":
        for path in journal.glob("baseline-000001.*"):
            path.unlink()
    elif damage in ("two-pending", "late-start"):
        last.unlink()
        (journal / "baseline-000002.json").unlink()
        if damage == "late-start":
            (journal / "baseline-000002.1.start").unlink()
    elif damage == "extra-batch":
        # Within the number of cases, outside the smaller number of pages.
        shutil.copyfile(first, journal / "baseline-000004.1.start")
    elif damage == "swapped-pages":
        shutil.copyfile(journal / "baseline-000001.json", last)
    elif damage in ("wrong-first-start", "pending-swap"):
        if damage == "pending-swap":
            last.unlink()
        shutil.copyfile(journal / "baseline-000001.1.start", first)
    else:
        original = last.read_bytes()
        last.unlink()
        assert collect(*args, "baseline")["complete"]
        if damage == "stale-page":
            last.write_bytes(original)
        elif damage == "deleted-retry":
            second.unlink()
        elif damage == "stale-retry":
            # Two independent retries with the same approved plan and signer.
            earlier = second.read_bytes()
            second.unlink()
            last.unlink()
            assert collect(*args, "baseline")["complete"]
            assert second.read_bytes() != earlier
            second.write_bytes(earlier)
        else:
            last.unlink()
            shutil.copyfile(second, journal / "baseline-000003.3.start")
    _refuse(args, "subject", monkeypatch)


def test_valid_retried_peer_and_size_split_pages(tmp_path):
    # The byte bound can legitimately split a batch before its count limit.
    args = (
        *generate(
            tmp_path,
            selection=["analysis"],
            scenarios=5,
            batch_size=16,
            session_bytes=2**20,
        ),
        tmp_path / "journal",
    )
    journal = args[-1]
    assert collect(*args, "baseline")["complete"]
    assert (journal / "baseline-000001.json").exists()
    (journal / "baseline-000001.json").unlink()
    result = collect(*args, "baseline")
    assert result["attempts"]["baseline"]["unresolved"] == 1
    assert collect(*args, "subject")["complete"]


def test_continuous_peer_can_finish_beyond_a_gap(tmp_path, monkeypatch):
    args = (*setup_plan(tmp_path, "analysis"), tmp_path / "journal")
    journal = args[-1]

    def interrupt(engine, req):
        if engine.steps == 1:
            engine.fail_at = 2

    install(monkeypatch, interrupt)
    with pytest.raises(OSError, match="lost engine"):
        collect(*args, "subject")
    assert not (journal / "subject-000000.json").exists()
    assert (journal / "subject-000001.json").exists()
    assert collect(*args, "baseline")["complete"]


def test_continuous_peer_index_must_be_in_plan(tmp_path, monkeypatch):
    args = (*setup_plan(tmp_path, "analysis"), tmp_path / "journal")
    install(monkeypatch)
    assert collect(*args, "subject", max_batches=1)["records"] == 1
    journal = args[-1]
    shutil.copyfile(
        journal / "subject-000000.1.start", journal / "subject-000006.1.start"
    )
    _refuse(args, "baseline", monkeypatch)


def test_fixed_peer_with_only_its_next_page_interrupted(tmp_path, monkeypatch):
    args = (
        *generate(tmp_path, selection=["analysis"], scenarios=3, batch_size=2),
        tmp_path / "journal",
    )
    assert not collect(*args, "baseline", max_batches=1)["complete"]

    def lost(*args, **kwargs):
        raise InterruptedError("simulated loss after durable admission")

    with monkeypatch.context() as patch:
        patch.setattr(collection, "_producer", lost)
        with pytest.raises(InterruptedError):
            collect(*args, "baseline")
    marker = args[-1] / "baseline-000001.1.start"
    saved = marker.read_bytes()
    assert collect(*args, "subject")["complete"]
    assert marker.read_bytes() == saved
    assert collect(*args, "baseline")["attempts"]["baseline"]["unresolved"] == 1
