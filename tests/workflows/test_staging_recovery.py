"""An interrupted private write must stop the next collection before dispatch."""

import errno
import json
import os

import pytest
from typer.testing import CliRunner

from examples.workflow_review.generate import generate
from invarlock.cli.app import app
from invarlock.workflows import collect, collection, verify


@pytest.mark.parametrize("phase", ["baseline", "all"])
@pytest.mark.parametrize("payload", [False, True])
def test_interrupted_journal_stage_preserves_attempts(
    tmp_path, monkeypatch, phase, payload
):
    args = generate(tmp_path, selection=["analysis"], scenarios=2, batch_size=1)
    plan, trust, key = args
    journal = tmp_path / "journal"
    assert not collect(*args, journal, "baseline", max_batches=1)["complete"]
    frozen = {p.name: p.read_bytes() for p in journal.iterdir()}
    stage = journal / (".invarlock-write-" + "a" * 32)
    stage.mkdir()
    if payload:
        (stage / "payload").write_bytes(b"unconfirmed")
    command = [
        "evaluate",
        str(plan),
        "--workflow-trust",
        str(trust),
        "--signing-key",
        str(key),
        "--json",
        "--workflow-stage",
    ]
    cli = CliRunner()

    def unexpected(*args, **kwargs):
        pytest.fail("worker started with an interrupted journal write")

    with monkeypatch.context() as patch:
        patch.setattr(collection, "_preflight", unexpected)
        patch.setattr(collection, "worker", unexpected)
        result = cli.invoke(app, [*command, phase])
    assert result.exit_code == 2
    assert "interrupted journal write" in json.loads(result.stdout)["error"]
    assert stage.name not in result.stdout
    assert stage.is_dir() and not (tmp_path / "evidence").exists()
    assert {p.name: p.read_bytes() for p in journal.iterdir() if p != stage} == frozen
    if payload:
        assert (stage / "payload").read_bytes() == b"unconfirmed"

    # An operator preserves the unrelated stage outside the journal.
    stage.rename(tmp_path / "retained")
    result = cli.invoke(app, [*command, "all"])
    assert result.exit_code == 0
    assert all((journal / n).read_bytes() == raw for n, raw in frozen.items())
    assert verify(tmp_path / "evidence", trust) == json.loads(result.stdout)


@pytest.mark.parametrize("failure", ["root", "intermediate"])
def test_journal_parent_sync_failure_before_dispatch(tmp_path, monkeypatch, failure):
    args = generate(tmp_path / "fixture", selection=["analysis"], batch_size=1)
    root = tmp_path / "store"
    root.mkdir()
    journal = root / "run" / "journal"
    parent = root if failure == "root" else journal.parent
    original = os.fsync
    syncs = []

    def sync(fd):
        if parent.exists() and os.path.samestat(os.fstat(fd), parent.stat()):
            syncs.append(fd)
            raise OSError(errno.EIO, "cannot sync journal parent")
        original(fd)

    def unexpected(*args, **kwargs):
        pytest.fail("worker opened before durable journal creation")

    with monkeypatch.context() as patch:
        patch.setattr(collection, "worker", unexpected)
        patch.setattr(os, "fsync", sync)
        for _ in range(2):
            with pytest.raises(OSError, match="cannot sync journal parent"):
                collect(*args, journal, "baseline")
    assert len(syncs) == 2
    assert not list(journal.glob("*.start"))
    assert not list(journal.glob("*.json"))
    assert not collect(*args, journal, "baseline", max_batches=1)["complete"]
    marker = next(journal.glob("*.start"))
    original_marker = marker.read_bytes()
    assert collect(*args, journal, "baseline")["complete"]
    assert marker.read_bytes() == original_marker


def test_journal_ancestor_symlink_refused_before_mkdir(tmp_path):
    args = generate(tmp_path / "fixture", selection=["analysis"], batch_size=1)
    target = tmp_path / "unrelated"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises((OSError, ValueError)):
        collect(*args, link / "run" / "journal", "baseline")
    assert not list(target.iterdir())


@pytest.mark.parametrize("active_write", [False, True])
def test_busy_journal_stops_before_all_preflight(tmp_path, monkeypatch, active_write):
    plan, trust, key = generate(tmp_path, selection=["analysis"], batch_size=1)
    journal = tmp_path / "journal"
    journal.mkdir()

    def no_preflight(*args, **kwargs):
        pytest.fail("busy journal reached preflight")

    monkeypatch.setattr(collection, "_preflight", no_preflight)
    with collection.locked_journal(journal):
        if active_write:
            (journal / (".invarlock-write-" + "a" * 32)).mkdir()
        with pytest.raises(BlockingIOError):
            collection._collect_all(plan, trust, key, journal)
