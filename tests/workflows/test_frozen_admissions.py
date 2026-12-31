"""A grading request requires a consistent deployment journal on both sides."""

import pytest

from invarlock.workflows import collect, collection, expectations
from invarlock.workflows.contracts import encode, read
from tests.workflows.test_continuous import install, setup_plan


@pytest.mark.parametrize("side", ["baseline", "subject"])
@pytest.mark.parametrize("damage", ["restored-page", "orphan-page", "orphan-start"])
def test_reject_extra_deployment_work_before_judging(
    tmp_path, monkeypatch, side, damage
):
    path, trust, key = setup_plan(tmp_path, "writing", 4)
    plan = read(path)
    plan["subject"]["batch_size"] = 8
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    journal = tmp_path / "journal"
    args = path, trust, key, journal
    install(monkeypatch)
    for role in ("baseline", "subject"):
        assert collect(*args, role)["complete"]
    last = 7 if side == "subject" else 3
    page = journal / f"{side}-{last:06d}.json"
    if damage == "restored-page":
        # A partial restore hides a second, genuinely signed admission.
        first = page.read_bytes()
        page.unlink()
        assert collect(*args, side)["complete"]
        assert (journal / f"{side}-{last:06d}.2.start").exists()
        page.write_bytes(first)
    elif damage == "orphan-page":
        (journal / f"{side}-999999.json").write_bytes(page.read_bytes())
    else:
        marker = journal / f"{side}-{last:06d}.1.start"
        (journal / f"{side}-999999.1.start").write_bytes(marker.read_bytes())
    before = {f.name: f.read_bytes() for f in journal.iterdir()}

    def unexpected(*args, **kwargs):
        pytest.fail("judge dispatched on inconsistent deployment history")

    monkeypatch.setattr(collection, "worker", unexpected)
    with pytest.raises(ValueError, match="unexpected deployment"):
        collect(*args, "judge")
    assert before == {f.name: f.read_bytes() for f in journal.iterdir()}


def test_complete_two_attempt_history_can_be_judged(tmp_path, monkeypatch):
    path, trust, key = setup_plan(tmp_path, "writing", 2)
    journal = tmp_path / "journal"
    args = path, trust, key, journal
    install(monkeypatch)
    for role in ("baseline", "subject"):
        assert collect(*args, role)["complete"]
    (journal / "subject-000002.json").unlink()
    assert collect(*args, "subject")["complete"]
    result = collect(*args, "judge")
    assert result["complete"] and result["attempts"]["subject"]["unresolved"] == 1


@pytest.mark.parametrize("role", ["assess", "mask", "checks"])
def test_extra_deployment_admission_blocks_handoff(tmp_path, monkeypatch, role):
    from examples.workflow_review.criteria import signer
    from examples.workflow_review.generate import generate
    from invarlock.workflows import assessment_requests, attest
    from invarlock.workflows.contracts import digest
    from tests.workflows.test_continuous import invoke, use_simulated_engine

    path, trust, key = generate(
        tmp_path, selection=["intake", "writing"], variants=1, compact=True
    )
    assessor = tmp_path / "assessor"
    plan = read(path)
    plan["workflows"][0]["scenarios"][0]["variants"][0]["grade"] = {
        "kind": "assessment",
        "method": digest("rubric"),
        "material": digest("material"),
        "assessor": signer(assessor),
    }
    plan["workflows"][1]["rating"]["reviewers"] = [
        signer(tmp_path / name) for name in ("first", "second")
    ]
    plan["judge"] = None
    use_simulated_engine(plan["subject"])
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    journal = tmp_path / "journal"
    install(monkeypatch)
    for side in ("baseline", "subject"):
        assert collect(path, trust, key, journal, side)["complete"]
    requests = assessment_requests(path, trust, journal)
    assert len(requests) == 2
    for request in requests:
        attest(request, assessor, "passed", {"scripted": True}, tmp_path)
    output = tmp_path / "requests"
    options = ("--output", output) if role == "assess" else ("--signing-key", key)
    args = ("evaluate", path, "--workflow-trust", trust, "--workflow-stage", role)
    stale = journal / "subject-000001.2.start"
    stale.write_bytes((journal / "subject-000001.1.start").read_bytes())
    before = {f.name: f.read_bytes() for f in journal.iterdir()}
    error = invoke(*args, *options, code=2)
    assert error["verified"] is False and "unexpected deployment" in error["error"]
    assert not output.exists() and not list(tmp_path.glob("tasks-*"))
    assert before == {f.name: f.read_bytes() for f in journal.iterdir()}
    stale.unlink()
    assert invoke(*args, *options)


@pytest.mark.parametrize("suffix", [".1.start", ".json"])
def test_missing_signed_work_at_final_listing(tmp_path, monkeypatch, suffix):
    path, trust, key = setup_plan(tmp_path, "writing", 2)
    journal = tmp_path / "journal"
    args = path, trust, key, journal
    install(monkeypatch)
    for role in ("baseline", "subject"):
        assert collect(*args, role)["complete"]
    scan = collection.Store._journal_pages
    lost = journal / f"subject-000002{suffix}"

    def simulate_loss(self, role):
        if role == "subject":
            assert "subject-000002.json" in self.checkpoint_times
            assert "subject-000002.1.start" in self.admissions
            lost.unlink()
        return scan(self, role)

    monkeypatch.setattr(collection.Store, "_journal_pages", simulate_loss)
    with pytest.raises(ValueError, match="unexpected deployment"):
        collect(*args, "judge")
    assert not lost.exists() and not list(journal.glob("judge-*"))
