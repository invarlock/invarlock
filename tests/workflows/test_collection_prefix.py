"""Ordinary batches recheck the signed prefix before dispatching more work."""

import shutil

import pytest

from examples.workflow_review.generate import generate, solution
from invarlock import captured_contracts
from invarlock.evidence_pack_publication import _load_private_key
from invarlock.workflows import collect, collection
from invarlock.workflows.contracts import read


@pytest.fixture
def paused(tmp_path):
    path, trust, key = generate(
        tmp_path, selection=["analysis"], scenarios=4, batch_size=1, compact=True
    )
    journal = tmp_path / "journal"
    args = path, trust, key, journal
    assert not collect(*args, "baseline", max_batches=3)["complete"]
    return args


def test_ordinary_resume_walks_only_the_needed_pages(paused, monkeypatch):
    path, trust, key, journal = paused
    original = {p: p.read_bytes() for p in journal.iterdir()}
    store = collection.Store(
        read(path),
        read(trust),
        journal,
        key=_load_private_key(key),
        resources=path.parent,
        maximum=1,
    )
    schedule = collection.pages
    authenticate = collection.authenticate
    pin = captured_contracts.pinned_directory
    groups, checks, pins = [], [], []

    def pages(*args):
        for group in schedule(*args):
            groups.append(group[0]["id"])
            yield group

    def checked(*args):
        body = authenticate(*args)
        checks.append("page" if "rows" in body else "marker")
        return body

    def pinned(directory, *, create=False):
        if directory == journal and not create:
            pins.append(len(checks))
        return pin(directory, create=create)

    monkeypatch.setattr(collection, "pages", pages)
    monkeypatch.setattr(collection, "authenticate", checked)
    monkeypatch.setattr(captured_contracts, "pinned_directory", pinned)
    assert not store.stage("baseline", execute=True)
    assert checks == ["page", "marker"] * 4
    assert all(p.read_bytes() == data for p, data in original.items())
    assert groups[:4] == list(store.records["baseline"])
    # Three retained pages, one new page and one lookahead for completion.
    assert len(groups) <= 5
    assert pins == [0, 6]


def test_ordinary_resume_rechecks_prefix_binding_before_worker(paused, monkeypatch):
    journal = paused[-1]
    authenticate = collection.authenticate

    def changed(*args):
        body = authenticate(*args)
        if body.get("index") == 1:
            original = journal.rename(journal.with_name("original"))
            shutil.copytree(original, journal)
        return body

    def unexpected(*args):
        pytest.fail("worker started on a replaced journal")

    monkeypatch.setattr(collection, "authenticate", changed)
    monkeypatch.setattr(collection, "worker", unexpected)
    with pytest.raises(
        captured_contracts.CapturedIntegrityError, match="directory source"
    ):
        collect(*paused, "baseline")
    assert not (journal / "baseline-000003.1.start").exists()


def test_ordinary_resume_rejects_prefix_beyond_last_page(paused):
    journal = paused[-1]
    assert collect(*paused, "baseline")["complete"]
    shutil.copyfile(journal / "baseline-000007.json", journal / "baseline-000008.json")
    with pytest.raises(ValueError, match="unexpected checkpoint"):
        collect(*paused, "baseline")


def test_function_checks_scan_for_project_resources_once(tmp_path, monkeypatch):
    from invarlock.workflows import software
    from invarlock.workflows.contracts import digest

    args = (
        *generate(
            tmp_path,
            selection=["repair"],
            scenarios=9,
            function_image=digest("synthetic runner"),
        ),
        tmp_path / "journal",
    )
    for role in ("baseline", "subject"):
        assert collect(*args, role)["complete"]

    lookups = []
    runs = []
    lookup = software.project_resources

    def resources(plan, root):
        lookups.append(root)
        return lookup(plan, root)

    def simulated(runner, language, source, x):
        runs.append(x)
        fault = source == solution(language, True)
        return {"status": "observed", "value": x + 1 + int(fault and x == 0)}

    monkeypatch.setattr(software, "project_resources", resources)
    monkeypatch.setattr(software, "_run", simulated)
    result = collect(*args, "checks")
    assert result["complete"] and result["records"] == 36
    assert result["attempts"]["checks"]["batches"] == 2
    assert runs and lookups == [tmp_path]
    runs.clear()
    assert collect(*args, "checks") == result
    assert not runs and lookups == [tmp_path]
