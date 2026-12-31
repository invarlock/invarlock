"""A partially restored journal must stop before starting the other deployment."""

import pytest

from examples.workflow_review.generate import generate
from invarlock.workflows import collect, collection, expectations
from invarlock.workflows.contracts import encode, read


def _interrupted(tmp_path, monkeypatch, *, prefix=False, twice=False):
    args = (
        *generate(tmp_path, selection=["actions"], scenarios=2, batch_size=1),
        tmp_path / "journal",
    )
    if prefix:
        assert not collect(*args, "baseline", max_batches=1)["complete"]

    def lost(*args, **kwargs):
        raise InterruptedError("simulated process loss after admission")

    with monkeypatch.context() as patch:
        patch.setattr(collection, "_producer", lost)
        for _ in range(2 if twice else 1):
            with pytest.raises(InterruptedError):
                collect(*args, "baseline")
    return args


@pytest.mark.parametrize(
    "damage",
    [
        "surviving-retry",
        "missing-first",
        "anonymous-start",
        "anonymous-page",
        "orphan-page",
    ],
)
def test_other_side_rejects_orphaned_journal_entries(tmp_path, monkeypatch, damage):
    args = _interrupted(
        tmp_path,
        monkeypatch,
        prefix=damage != "surviving-retry",
        twice=damage == "surviving-retry",
    )
    path, trust, _, journal = args
    first = journal / "baseline-000000.1.start"
    page = journal / "baseline-000000.json"
    if damage == "surviving-retry":
        first.unlink()
        assert (journal / "baseline-000000.2.start").is_file()
        plan = read(path)
        plan["run_id"] = "different-plan"
        path.write_bytes(encode(plan))
        trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    elif damage == "missing-first":
        # The next page still has a valid first admission for this plan.
        first.unlink()
        assert page.is_file() and (journal / "baseline-000001.1.start").is_file()
    elif damage == "anonymous-start":
        (journal / "detached.1.start").write_bytes(first.read_bytes())
    elif damage == "anonymous-page":
        (journal / "detached.json").write_bytes(page.read_bytes())
    else:
        (journal / "baseline-000002.json").write_bytes(page.read_bytes())

    def unexpected(*args, **kwargs):
        pytest.fail("worker reached with orphaned entries from another stage")

    monkeypatch.setattr(collection, "worker", unexpected)
    before = {p.name: p.read_bytes() for p in journal.iterdir()}
    with pytest.raises((ValueError, OSError)):
        collect(*args, "subject")
    assert before == {p.name: p.read_bytes() for p in journal.iterdir()}


@pytest.mark.parametrize("prefix", [False, True])
def test_other_side_accepts_valid_interrupted_deployment(tmp_path, monkeypatch, prefix):
    args = _interrupted(tmp_path, monkeypatch, prefix=prefix)
    journal = args[-1]
    before = {p.name: p.read_bytes() for p in journal.iterdir()}
    assert collect(*args, "subject")["complete"]
    assert all((journal / name).read_bytes() == data for name, data in before.items())
    result = collect(*args, "baseline")
    assert result["complete"] and result["records"] == 4
    assert result["attempts"]["baseline"] == {"batches": 5, "unresolved": 1}
