"""A dependent admission freezes the deployment results it was built from."""

import pytest

from examples.workflow_review.generate import generate
from invarlock.workflows import collect, collection, expectations
from invarlock.workflows.contracts import encode, read
from tests.workflows.test_continuous import install, setup_plan, use_simulated_engine
from tests.workflows.test_qualification_journey import _simulate


def _pause(root, monkeypatch, mode, stage):
    selection = ["writing"] if stage == "judge" else ["defect"]
    path, trust, key = generate(root, selection=selection, batch_size=1, compact=True)
    if mode == "continuous":
        plan = read(path)
        model = plan["subject"]
        use_simulated_engine(model)
        model["settings"].update(
            cache=False, token_evidence="sha256-v1", stop_ids=[257]
        )
        path.write_bytes(encode(plan))
        trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
        _simulate(monkeypatch, root, change_tokens=False)
    args = path, trust, key, root / "journal"
    assert collect(*args, "baseline")["complete"]
    assert not collect(*args, "subject", max_batches=1)["complete"]
    return args


def _snapshot(journal):
    return {p.name: p.read_bytes() for p in journal.iterdir()}


@pytest.mark.parametrize("mode", ["subject", "continuous"])
def test_interrupted_subject_can_retry_before_checks(tmp_path, monkeypatch, mode):
    args = _pause(tmp_path, monkeypatch, mode, "checks")
    journal = args[-1]
    write = collection.Store._write

    def interrupt(store, path, value):
        raw = write(store, path, value)
        if path.name == "subject-000001.1.start":
            raise OSError("interrupted after admission")
        return raw

    with monkeypatch.context() as mp:
        mp.setattr(collection.Store, "_write", interrupt)
        with pytest.raises(OSError, match="interrupted after admission"):
            collect(*args, "subject")
    prior = _snapshot(journal)
    assert "subject-000001.1.start" in prior and "subject-000001.json" not in prior
    result = collect(*args, "subject")
    assert result["complete"] and result["records"] == 2
    assert result["attempts"]["subject"] == {"batches": 3, "unresolved": 1}
    assert _snapshot(journal).items() >= prior.items()
    assert collect(*args, "checks")["complete"]


@pytest.mark.parametrize(
    ("mode", "stage"),
    [
        ("baseline", "checks"),
        ("subject", "checks"),
        ("continuous", "checks"),
        ("continuous", "checks-start"),
        ("continuous", "judge"),
    ],
)
@pytest.mark.parametrize("lost", ["checkpoint", "admission", "both"])
def test_dependent_resume_never_regenerates_missing_inputs(
    tmp_path, monkeypatch, mode, stage, lost
):
    args = _pause(tmp_path, monkeypatch, mode, stage)
    journal = args[-1]
    side = "baseline" if mode == "baseline" else "subject"
    assert collect(*args, "subject")["complete"]
    if stage == "checks-start":

        def interrupt(*args, **kwargs):
            raise OSError("interrupted before CPU results")

        with monkeypatch.context() as mp:
            mp.setattr(collection, "_check_rows", interrupt)
            with pytest.raises(OSError, match="interrupted before CPU results"):
                collect(*args, "checks")
        assert (journal / "checks-000000.1.start").exists()
        assert not (journal / "checks-000000.json").exists()
    else:
        assert collect(*args, stage)["complete"]

    def unexpected(*args, **kwargs):
        pytest.fail("deployment worker opened after downstream work")

    monkeypatch.setattr(collection, "worker", unexpected)
    intact = _snapshot(journal)
    assert collect(*args, side)["complete"]
    assert _snapshot(journal) == intact

    # Losing the final page leaves a contiguous prefix. Identical scripted
    # answers on retry would hide that the checks preceded their inputs.
    if lost != "admission":
        (journal / f"{side}-000001.json").unlink()
    if lost != "checkpoint":
        (journal / f"{side}-000001.1.start").unlink()
    partial = _snapshot(journal)
    with pytest.raises((ValueError, FileNotFoundError)):
        collect(*args, side)
    assert _snapshot(journal) == partial


@pytest.mark.parametrize("mode", ["continuous", "subject"])
@pytest.mark.parametrize("witness", ["ballots.json", "judge-000001.json"])
def test_lone_review_witness_still_freezes_answers(
    tmp_path, monkeypatch, mode, witness
):
    args = _pause(tmp_path, monkeypatch, mode, "judge")
    journal = args[-1]
    (journal / witness).write_bytes(b"{}")
    prior = _snapshot(journal)
    with pytest.raises(ValueError, match="after grading"):
        collect(*args, "subject")
    assert _snapshot(journal) == prior


@pytest.mark.parametrize("failure", ["corrupt", "stop", "exhausted"])
def test_interrupted_wave_rejected_before_engine_start(tmp_path, monkeypatch, failure):
    path, trust, key = setup_plan(tmp_path, "analysis")
    journal = tmp_path / "journal"
    plan = read(path)
    if failure == "stop":
        plan["limits"]["unresolved"] = "stop"
    if failure == "exhausted":
        plan["limits"]["attempts"] = 1
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))

    def lost(engine, req):
        raise OSError("lost after both admissions")

    install(monkeypatch, lost)
    with pytest.raises(OSError, match="lost after"):
        collect(path, trust, key, journal, "subject")
    second = journal / "subject-000001.1.start"
    assert second.is_file()
    if failure == "corrupt":
        second.write_bytes(b"{}")
    prior = _snapshot(journal)
    machines = install(monkeypatch)
    with pytest.raises(ValueError):
        collect(path, trust, key, journal, "subject")
    assert not machines
    assert _snapshot(journal) == prior
