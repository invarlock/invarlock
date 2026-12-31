"""A fixed batch may have interrupted attempts only for the next page."""

import pytest

from examples.workflow_review.generate import generate
from invarlock.workflows import collect, collection


def _interrupt(*args, **kwargs):
    raise InterruptedError("simulated process loss after admission")


@pytest.mark.parametrize("damage", ["gap", "lost-page", "stale", "past-end"])
def test_refuse_inconsistent_fixed_batch_attempts(tmp_path, monkeypatch, damage):
    args = (
        *generate(tmp_path, selection=["actions"], scenarios=2, batch_size=1),
        tmp_path / "journal",
        "baseline",
    )
    journal = args[-2]
    assert not collect(*args, max_batches=1)["complete"]
    if damage in ("gap", "lost-page"):
        with monkeypatch.context() as patch:
            patch.setattr(collection, "_producer", _interrupt)
            for _ in range(2 if damage == "gap" else 1):
                with pytest.raises(InterruptedError):
                    collect(*args)
        if damage == "gap":
            # A surviving signed second start proves we cannot reset to one.
            (journal / "baseline-000001.1.start").unlink()
        else:
            # Starts for two pages cannot both be pending in a fixed batch.
            (journal / "baseline-000000.json").unlink()
    else:
        if damage == "past-end":
            assert collect(*args)["complete"]
        (journal / "baseline-000000.2.start").write_bytes(
            (journal / "baseline-000000.1.start").read_bytes()
        )

    def unexpected(*args, **kwargs):
        pytest.fail("worker launched with inconsistent fixed-batch admissions")

    monkeypatch.setattr(collection, "worker", unexpected)
    before = {p.name: p.read_bytes() for p in journal.iterdir()}
    with pytest.raises(ValueError, match="admissions"):
        collect(*args)
    assert before == {p.name: p.read_bytes() for p in journal.iterdir()}


def test_retry_only_interrupted_next_page(tmp_path, monkeypatch):
    args = (
        *generate(tmp_path, selection=["actions"], scenarios=2, batch_size=1),
        tmp_path / "journal",
        "baseline",
    )
    assert not collect(*args, max_batches=1)["complete"]
    with monkeypatch.context() as patch:
        patch.setattr(collection, "_producer", _interrupt)
        with pytest.raises(InterruptedError):
            collect(*args)
    assert not collect(*args, max_batches=1)["complete"]
    result = collect(*args)
    assert result["complete"]
    assert result["attempts"]["baseline"] == {"batches": 5, "unresolved": 1}
    assert collect(*args) == result
