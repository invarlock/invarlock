"""Verification reuses only canonical bytes from this authenticated read."""

import pytest

from invarlock import captured_contracts, workflows
from invarlock.workflows import contracts, evidence
from tests.workflows.test_volumes import issue


@pytest.mark.parametrize("split", [False, True])
def test_verification_encodes_once_and_still_rechecks_export(
    tmp_path, split, monkeypatch
):
    _, trust, folder, profile = issue(tmp_path, split)
    path = folder / "plan.json"
    plan = contracts.read(path)
    raw = path.read_bytes()
    encoded = []
    reads = []
    encode = contracts.encode
    read = captured_contracts._read_at

    def track(value, **kwargs):
        if value == plan:
            encoded.append(1)
        return encode(value, **kwargs)

    def observe(parent, name, limit):
        if name == "plan.json":
            reads.append(1)
            if len(reads) == 4:
                # Change after parsing, just before the second bounded read.
                path.write_bytes(raw + b" ")
        return read(parent, name, limit)

    monkeypatch.setattr(captured_contracts, "_read_at", observe)
    monkeypatch.setattr(contracts, "encode", track)
    monkeypatch.setattr(evidence, "encode", track)
    assert workflows.verify(folder, trust) == profile
    assert len(reads) == 2 and len(encoded) == 1
    with pytest.raises(ValueError, match="noncanonical exported plan"):
        workflows.verify(folder, trust)
    assert len(reads) == 4 and len(encoded) == 2
    path.write_bytes(raw)
    assert workflows.verify(folder, trust) == profile
    assert len(reads) == 6 and len(encoded) == 3


@pytest.mark.parametrize("split", [False, True])
def test_publication_writes_its_own_validated_bytes(tmp_path, monkeypatch, split):
    plan, trust, first, profile = issue(tmp_path, split)
    key = tmp_path / "signing.pem"
    journal = tmp_path / "journal"
    canonical = plan.read_bytes()
    plan.write_bytes(canonical + b"  ")
    original = contracts.encode
    calls = []

    def observed(value, **kw):
        wire = original(value, **kw)
        if wire == canonical:
            calls.append(1)
        return wire

    monkeypatch.setattr(contracts, "encode", observed)
    monkeypatch.setattr(evidence, "encode", observed)
    other = tmp_path / "again"
    assert workflows.publish(plan, trust, key, journal, other) == profile
    # One fresh plan encoding while validating the source, one on staged replay.
    assert len(calls) == 2

    def contents(folder):
        return {
            p.relative_to(folder): p.read_bytes()
            for p in folder.rglob("*")
            if p.is_file()
        }

    assert contents(first) == contents(other)
    assert workflows.verify(other, trust) == profile
    assert len(calls) == 3


@pytest.mark.parametrize("failure", ["invalid-journal", "changed-stage"])
def test_early_plan_does_not_publish_on_error(tmp_path, monkeypatch, failure):
    plan, trust, _, _ = issue(tmp_path, False)
    out = tmp_path / "unpublished"
    journal = tmp_path / "journal"
    original = evidence._evaluate

    def disturb(*args, **kwargs):
        if kwargs.get("journal"):
            (staged,) = tmp_path.glob(".workflow-*/plan.json")
            if failure == "invalid-journal":
                raise ValueError("journal failed")
            staged.write_bytes(staged.read_bytes() + b" ")
        return original(*args, **kwargs)

    monkeypatch.setattr(evidence, "_evaluate", disturb)
    with pytest.raises(ValueError, match="journal failed|noncanonical exported plan"):
        workflows.publish(plan, trust, tmp_path / "signing.pem", journal, out)
    assert not out.exists() and not list(tmp_path.glob(".workflow-*"))
