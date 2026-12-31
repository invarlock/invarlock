"""Only identical plan inputs share validation inside one CLI collection."""

import json

import pytest
from typer.testing import CliRunner

from examples.workflow_review.generate import generate
from invarlock.cli.app import app
from invarlock.workflows import collection, contracts, verify


def _invoke(args):
    plan, trust, key = args
    result = CliRunner().invoke(
        app,
        [
            "evaluate",
            str(plan),
            "--workflow-trust",
            str(trust),
            "--signing-key",
            str(key),
            "--json",
        ],
    )
    return result.exit_code, json.loads(result.output)


def test_default_collection_keeps_side_replays_and_independent_publication(
    tmp_path, monkeypatch
):
    args = generate(tmp_path, compact=True, typed_actions=True)
    validations = []
    replay = []
    check = contracts._schema
    original = collection._validate

    def schema():
        validations.append(1)
        return check()

    def observations(plan, role, *args, **kwargs):
        if role in contracts.SIDES and kwargs.get("packed"):
            replay.append(role)
        return original(plan, role, *args, **kwargs)

    monkeypatch.setattr(contracts, "_schema", schema)
    monkeypatch.setattr(collection, "_validate", observations)
    status, profile = _invoke(args)
    assert status == 0 and profile["verified"]
    # Preflight with collection, journal publication, staged-package verification.
    assert len(validations) == 3
    # Original signed page, independent publication and verification.
    assert replay == list(contracts.SIDES) * 3
    assert verify(tmp_path / "evidence", args[1]) == profile
    assert len(validations) == 4


@pytest.mark.parametrize("change", ["plan", "trust", "marker", "page", "key"])
def test_default_collection_rechecks_inputs_before_judge(tmp_path, monkeypatch, change):
    args = generate(tmp_path, selection=["writing", "repair"], compact=True)
    plan, trust, key = args
    journal = tmp_path / "journal"
    marker = journal / "baseline-000000.1.start"
    page = journal / "subject-000000.json"
    stage = collection.Store.stage
    target = {"plan": plan, "trust": trust, "marker": marker, "page": page, "key": key}[
        change
    ]
    before = []

    def disturb(self, role, **kwargs):
        result = stage(self, role, **kwargs)
        if role == "checks" and kwargs.get("execute"):
            before.append(target.read_bytes())
            target.write_bytes(b"{}")
        return result

    with monkeypatch.context() as mp:
        mp.setattr(collection.Store, "stage", disturb)
        status, result = _invoke(args)
    assert status == 2 and not result["verified"]
    assert before and not list(journal.glob("judge-*"))
    assert not (tmp_path / "evidence").exists()
    target.write_bytes(before[0])
    preserved = {p: p.read_bytes() for p in journal.iterdir()}
    status, result = _invoke(args)
    assert status == 0 and result["verified"]
    assert all(p.read_bytes() == raw for p, raw in preserved.items())


@pytest.mark.parametrize("position", [0, 1])
def test_reformatted_inputs_trigger_full_revalidation(tmp_path, monkeypatch, position):
    args = generate(tmp_path, selection=["analysis"])
    stage = collection.Store.stage
    calls = []
    check = contracts._schema

    def schema():
        calls.append(1)
        return check()

    def modify(self, role, **kwargs):
        result = stage(self, role, **kwargs)
        if role == "subject" and kwargs.get("execute"):
            target = args[position]
            target.write_bytes(target.read_bytes() + b" ")
            self.plan.clear()
            self.trust["plan"] = "mutated"
        return result

    monkeypatch.setattr(contracts, "_schema", schema)
    monkeypatch.setattr(collection.Store, "stage", modify)
    status, profile = _invoke(args)
    assert status == 0 and profile["verified"]
    assert len(calls) == 4


def test_changed_approved_plan_cannot_use_another_preflight(tmp_path, monkeypatch):
    args = generate(tmp_path, selection=["analysis"])
    check = collection._preflight

    def substitute(*positional, **keywords):
        result = check(*positional, **keywords)
        plan, trust, _ = args
        revised = contracts.read(plan)
        revised["template"] += " Revised"
        plan.write_bytes(contracts.encode(revised))
        trust.write_bytes(
            contracts.encode(
                contracts.expectations(revised, contracts.read(trust)["signer"])
            )
        )
        return result

    monkeypatch.setattr(collection, "_preflight", substitute)
    status, profile = _invoke(args)
    assert status == 2 and not profile["verified"]
    assert "changed after preflight" in profile["error"]
    assert not (tmp_path / "journal").exists()


def test_replaced_signer_and_key_stop_before_first_admission(tmp_path, monkeypatch):
    args = generate(tmp_path, selection=["analysis"])
    _, trust, key = args
    _, other, replacement = generate(tmp_path / "other", selection=["analysis"])
    assert contracts.read(trust)["plan"] == contracts.read(other)["plan"]
    check = collection._preflight

    def substitute(*positional, **keywords):
        result = check(*positional, **keywords)
        other.replace(trust)
        replacement.replace(key)
        return result

    monkeypatch.setattr(collection, "_preflight", substitute)
    status, profile = _invoke(args)
    assert status == 2 and not profile["verified"]
    assert "signer changed after preflight" in profile["error"]
    assert not (tmp_path / "journal").exists()


@pytest.mark.parametrize("position", [0, 1])
def test_first_stage_rechecks_replaced_files(tmp_path, monkeypatch, position):
    args = generate(tmp_path, selection=["analysis"])
    check = collection._preflight

    def substitute(*positional, **keywords):
        result = check(*positional, **keywords)
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"{}")
        replacement.replace(args[position])
        return result

    monkeypatch.setattr(collection, "_preflight", substitute)
    status, profile = _invoke(args)
    assert status == 2 and not profile["verified"]
    assert not (tmp_path / "journal").exists()


def test_combined_capacity_checked_again_before_each_role(tmp_path, monkeypatch):
    args = generate(tmp_path, selection=["analysis"], compact=True)
    check = collection._preflight
    capacity = collection.storage.check_collection_capacity
    roles = []

    def mutate(plan, trust, *rest):
        result = check(plan, trust, *rest)
        plan.clear()
        trust.clear()
        return result

    def limit(plan, role, size):
        roles.append(role)
        assert size == len(contracts.encode(plan))
        if role == "subject":
            raise ValueError("insufficient volume reservation")
        capacity(plan, role, size)

    monkeypatch.setattr(collection, "_preflight", mutate)
    monkeypatch.setattr(collection.storage, "check_collection_capacity", limit)
    status, profile = _invoke(args)
    assert status == 2 and "insufficient volume" in profile["error"]
    assert roles == ["baseline", "subject"]
    journal = tmp_path / "journal"
    assert list(journal.glob("baseline-*.json"))
    assert not list(journal.glob("subject-*"))


def test_replaced_complete_journal_cannot_replace_preflight_signer(
    tmp_path, monkeypatch
):
    from invarlock.cli import session_review

    args = generate(tmp_path, selection=["analysis"])
    other = generate(tmp_path / "other", selection=["analysis"])
    assert contracts.read(args[1])["plan"] == contracts.read(other[1])["plan"]
    assert _invoke(other)[0] == 0
    dispatch = session_review._collect_all

    def substitute(*positional, **keywords):
        result = dispatch(*positional, **keywords)
        for original, replacement in zip(args[1:], other[1:], strict=True):
            replacement.replace(original)
        journal = tmp_path / "journal"
        journal.rename(tmp_path / "first")
        (tmp_path / "other" / "journal").rename(journal)
        return result

    monkeypatch.setattr(session_review, "_collect_all", substitute)
    status, profile = _invoke(args)
    assert status == 2 and not profile["verified"]
    assert "changed after preflight" in profile["error"]
    assert not (tmp_path / "evidence").exists()


@pytest.mark.parametrize("target", ["baseline-000001.1.start", "subject-000001.json"])
def test_changed_noninitial_file_before_checks(tmp_path, monkeypatch, target):
    args = generate(
        tmp_path, selection=["writing", "repair"], batch_size=1, compact=True
    )
    journal = tmp_path / "journal"
    stage = collection.Store.stage

    def disturb(self, role, **kwargs):
        result = stage(self, role, **kwargs)
        if role == "subject" and kwargs.get("execute"):
            path = journal / target
            # Preserve length and alter only one signed byte.
            raw = path.read_bytes()
            path.write_bytes(raw.replace(b'"attempt":1', b'"attempt":2', 1))
        return result

    monkeypatch.setattr(collection.Store, "stage", disturb)
    status, result = _invoke(args)
    assert status == 2 and not result["verified"]
    assert not list(journal.glob("checks-*"))
    assert not list(journal.glob("judge-*"))


def test_grading_gets_only_freshly_bound_answers(tmp_path, monkeypatch):
    args = generate(tmp_path, selection=["writing", "repair"], compact=True)
    stage = collection.Store.stage
    checked = []
    original = collection._validate

    def corrupt_in_memory(self, role, **kwargs):
        result = stage(self, role, **kwargs)
        if role in contracts.SIDES and kwargs.get("execute"):
            for record in self.records[role].values():
                record["answer"] = "substituted"
        return result

    def inspect(plan, role, *args, **kwargs):
        if role in contracts.SIDES and kwargs.get("packed"):
            checked.append(role)
        return original(plan, role, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(collection.Store, "stage", corrupt_in_memory)
        mp.setattr(collection, "_validate", inspect)
        approved = collection._collect_all(*args, tmp_path / "journal")
    assert approved == (
        contracts.read(args[1])["plan"],
        contracts.read(args[1])["signer"],
    )
    assert checked == list(contracts.SIDES)
    status, profile = _invoke(args)
    assert status == 0 and profile["verified"]


@pytest.mark.parametrize("compact", [True, False])
def test_combined_and_separate_stages_write_identical_journals(
    tmp_path, monkeypatch, compact
):
    from types import SimpleNamespace

    args = generate(tmp_path, compact=compact, missing=True, batch_size=4)
    combined, separate = tmp_path / "all", tmp_path / "separate"
    for journal in (combined, separate):
        clock = iter(range(1700000000000000000, 1700000000000010000))
        monkeypatch.setattr(collection, "time", SimpleNamespace(time_ns=clock.__next__))
        if journal == combined:
            collection._collect_all(*args, journal)
        else:
            for role in contracts.ROLES:
                assert collection.collect(*args, journal, role)["complete"]
    assert {f.name: f.read_bytes() for f in combined.iterdir()} == {
        f.name: f.read_bytes() for f in separate.iterdir()
    }


def test_combined_collection_replays_large_receipts(tmp_path, monkeypatch):
    from tests.workflows.test_continuous import DockerWorker, install, setup_plan

    args = setup_plan(tmp_path, "analysis", count=1)
    install(monkeypatch)
    init = DockerWorker.__init__
    original = collection._validate
    replays = []

    def large_receipt(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if "torch" in self.receipt:
            self.receipt["torch"] = "x" * 16384

    def inspect(plan, role, *args, **kwargs):
        if role == "subject":
            replays.append(role)
        return original(plan, role, *args, **kwargs)

    monkeypatch.setattr(DockerWorker, "__init__", large_receipt)
    monkeypatch.setattr(collection, "_validate", inspect)
    collection._collect_all(*args, tmp_path / "journal")
    # Two subjects each go through generation, signed readback and both
    # dependent passes, even though their repeated receipt is unusually large.
    assert len(replays) == 8
