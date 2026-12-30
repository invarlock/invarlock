"""Exercise pinned journal replay, interrupted reads and publication."""

import errno
import json
import shutil

import pytest

from invarlock import captured_contracts as cap
from invarlock.evidence_pack_publication import _load_private_key
from invarlock.workflows import collect, publish, verify
from invarlock.workflows import collection as c
from invarlock.workflows import evidence as e
from invarlock.workflows.contracts import digest, read
from tests.workflows.test_continuous import install, setup_plan


@pytest.fixture
def panel(tmp_path, monkeypatch):
    p, t, k = setup_plan(tmp_path / "fixture", "analysis")
    j = tmp_path / "journal"
    machines = install(monkeypatch)
    collect(p, t, k, j, "baseline")
    assert collect(p, t, k, j, "subject")["complete"] and len(machines) == 1
    return p, t, k, j, machines


def test_initial_and_restart_share_only_verified_passes(panel, monkeypatch):
    p, t, k, j, machines = panel
    a = next(j.glob("subject-*.start"))
    a.write_text(json.dumps(read(a), indent=2))
    pins = []
    checks = []
    original = cap.pinned_directory
    auth = c.authenticate

    def pin(path, *, create=False):
        if path == j:
            pins.append(1)
        return original(path, create=create)

    def check(value, signer):
        body = auth(value, signer)
        checks.append("page" if "rows" in body else "admission")
        return body

    monkeypatch.setattr(cap, "pinned_directory", pin)
    monkeypatch.setattr(c, "authenticate", check)
    s = c.Store(read(p), read(t), j, journal=True)
    assert s.stage("subject")
    assert len(checks) == 12
    assert len(pins) == 1
    pins.clear()
    checks.clear()
    restart = c.Store(read(p), read(t), j, key=_load_private_key(k), resources=p.parent)
    assert restart.stage("subject", execute=True)
    assert restart.records == s.records and len(machines) == 1
    assert checks.count("page") == 12 == checks.count("admission")
    # Both passes still authenticate every checkpoint and admission independently.
    assert len(pins) == 2


def replace_journal(j):
    original = j.rename(j.with_name("original"))
    shutil.copytree(original, j)


@pytest.mark.parametrize("at_page", [1, 7])
def test_rebinding_at_either_streaming_pass(panel, monkeypatch, at_page):
    p, t, k, j, machines = panel
    original = c.authenticate
    auth_count = 0

    def substitute(value, signer):
        nonlocal auth_count
        body = original(value, signer)
        if "rows" in body:
            auth_count += 1
            if auth_count == at_page:
                replace_journal(j)
        return body

    monkeypatch.setattr(c, "authenticate", substitute)
    s = c.Store(read(p), read(t), j, key=_load_private_key(k), resources=p.parent)
    with pytest.raises(cap.CapturedIntegrityError, match="directory source"):
        s.stage("subject", execute=True)
    assert auth_count >= at_page and len(machines) == 1


def test_rebinding_after_exported_page(panel, monkeypatch, tmp_path):
    p, t, k, j, _ = panel
    original = e._stage_page
    out = tmp_path / "review"

    def write(directory, name, raw):
        original(directory, name, raw)
        if name == "baseline-000000.json":
            replace_journal(j)

    monkeypatch.setattr(e, "_stage_page", write)
    with pytest.raises(cap.CapturedIntegrityError, match="directory source"):
        publish(p, t, k, j, out)
    assert not out.exists() and not list(tmp_path.glob(".workflow-*"))


def test_staged_page_failure_and_independent_replay(panel, monkeypatch, tmp_path):
    p, t, k, j, _ = panel
    out = tmp_path / "review"
    write = e._stage_page

    def corrupt(directory, name, raw):
        write(directory, name, raw[:-1] + b" ")

    with monkeypatch.context() as m:
        m.setattr(e, "_stage_page", corrupt)
        with pytest.raises(ValueError, match="canonical"):
            publish(p, t, k, j, out)
    assert not out.exists() and not list(tmp_path.glob(".workflow-*"))

    with monkeypatch.context() as m:
        m.setattr(e.os, "write", lambda fd, data: len(data) - 1)
        with pytest.raises(OSError, match="short write"):
            publish(p, t, k, j, out)
    assert not out.exists() and not list(tmp_path.glob(".workflow-*"))
    assert publish(p, t, k, j, out) == verify(out, t)


@pytest.mark.parametrize("phase", ["admission", "page", "copy"])
def test_read_interruption_and_fresh_retry(panel, monkeypatch, tmp_path, phase):
    p, t, k, j, machines = panel
    out = tmp_path / "review"
    snapshot = {f.name: digest(f.read_bytes().hex()) for f in j.iterdir()}
    original = cap._read_at
    reached = False

    def held(parent, name, limit):
        nonlocal reached
        result = original(parent, name, limit)
        if (
            (phase == "copy" and name.endswith(".json"))
            or (phase == "admission" and name.endswith(".start"))
            or (phase == "page" and name.endswith(".json"))
        ):
            reached = True
            raise OSError(errno.EIO, "fixture interruption")
        return result

    with monkeypatch.context() as m:
        m.setattr(e if phase == "copy" else c, "_read_at", held)
        with pytest.raises(OSError, match="fixture interruption"):
            publish(p, t, k, j, out)
    assert reached and not out.exists() and not list(tmp_path.glob(".workflow-*"))
    assert snapshot == {f.name: digest(f.read_bytes().hex()) for f in j.iterdir()}
    assert publish(p, t, k, j, out) == verify(out, t)
    assert len(machines) == 1


@pytest.mark.parametrize("kind", ["missing", "malformed", "wrong-sibling", "symlink"])
def test_restart_changed_marker_after_first_pass(panel, monkeypatch, kind):
    p, t, k, j, machines = panel
    target = j / "subject-000001.1.start"
    other = j / "subject-000002.1.start"
    original = c.Store._continuous

    def disturb(self, *args):
        original(self, *args)
        target.unlink()
        if kind == "wrong-sibling":
            target.write_bytes(other.read_bytes())
        if kind == "malformed":
            target.write_bytes(b"{")
        if kind == "symlink":
            target.symlink_to(other)

    monkeypatch.setattr(c.Store, "_continuous", disturb)
    with pytest.raises((ValueError, OSError)):
        collect(p, t, k, j, "subject")
    assert len(machines) == 1


def test_interrupted_admission_resume_and_descriptor_fallback(
    panel, monkeypatch, tmp_path
):
    p, t, k, j, machines = panel
    manifest = read(p)
    trust = read(t)
    location = tmp_path / "volume"
    location.mkdir()
    entries = {}
    for page in j.glob("subject-*.json"):
        entries[page.name] = "volume"
        shutil.copyfile(page, location / page.name)
    for marker in j.glob("subject-*.start"):
        shutil.copyfile(marker, tmp_path / marker.name)
    staged = c.Store(manifest, trust, tmp_path, journal=True, locations=entries)
    assert staged.stage("subject")
    fresh = c.Store(manifest, trust, j, journal=True)
    assert fresh.stage("subject") and staged.records == fresh.records
    marker = next(tmp_path.glob("subject-*.start"))
    marker.write_bytes(b"{}")
    with pytest.raises(ValueError):
        c.Store(manifest, trust, tmp_path, journal=True, locations=entries).stage(
            "subject"
        )
    assert len(machines) == 1


@pytest.mark.parametrize("failure", ["stage", "parent"])
def test_publication_directory_sync_failure(panel, monkeypatch, tmp_path, failure):
    import os
    import stat

    p, t, k, j, machines = panel
    out = tmp_path / "review"
    original = os.fsync
    synced = []

    def sync(fd):
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode):
            names = os.listdir(fd)
            if "workflow.json" in names and all(not n.startswith(".") for n in names):
                assert not out.exists()
                synced.append("stage")
            elif os.path.samestat(info, tmp_path.stat()) and out.name in names:
                synced.append("parent")
            if synced and synced[-1] == failure:
                raise OSError(errno.EIO, "fixture sync failure")
        return original(fd)

    with monkeypatch.context() as m:
        m.setattr(os, "fsync", sync)
        with pytest.raises(OSError, match="sync"):
            publish(p, t, k, j, out)
    assert not list(tmp_path.glob(".workflow-*"))
    if failure == "stage":
        assert synced == ["stage"] and not out.exists()
        assert publish(p, t, k, j, out) == verify(out, t)
    else:
        assert synced == ["stage", "parent"]
        assert verify(out, t)["verified"]
        with pytest.raises(OSError, match="refusing to replace"):
            publish(p, t, k, j, out)
    assert len(machines) == 1
