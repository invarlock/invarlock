"""Run independent checks concurrently without changing admission or replay."""

from threading import Barrier, Event, current_thread

import pytest

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.workflows import collection, software
from invarlock.workflows.contracts import SIDES, digest, encode, read


def _approve(path, trust, plan):
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))


def _sides(path, trust, key, journal):
    for side in SIDES:
        workflows.collect(path, trust, key, journal, side)


@pytest.mark.parametrize("workers", [True, False, 1.0, 0, -1, 17, "2", None])
def test_worker_count_is_bounded_before_admission(tmp_path, workers):
    with pytest.raises(ValueError, match="check workers"):
        workflows.collect(*([tmp_path] * 4), "checks", check_workers=workers)


@pytest.mark.parametrize("role", ["baseline", "subject", "judge", "mask"])
def test_no_extra_workers_on_other_roles(tmp_path, role):
    with pytest.raises(ValueError, match="checks"):
        workflows.collect(*([tmp_path] * 4), role, check_workers=2)


def test_same_invocations_and_canonical_rows_when_second_variant_finishes_first(
    tmp_path, monkeypatch
):
    image = digest("isolated CPU")
    path, trust, key = generate(tmp_path, selection=["repair"], function_image=image)
    owner = current_thread()
    barrier = Barrier(4, timeout=5)
    completed = Event()
    observed = []
    serial = True

    def run(runner, language, source, x):
        assert runner == image and language == "python"
        assert (current_thread() is owner) == serial
        observed.append((source, x))
        return {"status": "observed", "value": x + 1 + int(x == 0 and "if" in source)}

    original = software.observe

    def observe(rule, answer, runner, fixture):
        if not serial:
            assert (journal / "checks-000000.1.start").exists()
            barrier.wait()
            if not rule["faulty"]:
                assert completed.wait(5)
        result = original(rule, answer, runner, fixture)
        if not serial and rule["faulty"]:
            completed.set()
        return result

    sign = collection.signed_bytes

    def host_sign(*args):
        assert current_thread() is owner
        return sign(*args)

    monkeypatch.setattr(collection, "signed_bytes", host_sign)
    monkeypatch.setattr(software, "_run", run)
    monkeypatch.setattr(software, "observe", observe)
    first = tmp_path / "serial"
    _sides(path, trust, key, first)
    workflows.collect(path, trust, key, first, "checks")
    expected = observed.copy()
    observed.clear()
    serial = False
    journal = tmp_path / "parallel"
    _sides(path, trust, key, journal)
    result = workflows.collect(path, trust, key, journal, "checks", check_workers=4)
    assert result["complete"] and result["records"] == 4
    assert len(observed) == 18 and sorted(observed) == sorted(expected)
    filename = "checks-000000.json"
    rows = read(journal / filename)["body"]["rows"]
    assert rows == read(first / filename)["body"]["rows"]
    assert [r["id"].split("/")[-1] for r in rows] == [*SIDES, *SIDES]
    observed.clear()
    workflows.collect(path, trust, key, journal, "checks", check_workers=16)
    pack = tmp_path / "evidence"
    assert workflows.publish(path, trust, key, journal, pack) == workflows.verify(
        pack, trust
    )
    assert not observed


@pytest.mark.parametrize("retry", [False, True])
def test_failed_check_drains_started_tasks_and_preserves_attempt(
    tmp_path, monkeypatch, retry
):
    path, trust, key = generate(tmp_path, selection=["identification"], scenarios=3)
    if not retry:
        plan = read(path)
        plan["limits"]["unresolved"] = "stop"
        _approve(path, trust, plan)
    journal = tmp_path / "journal"
    _sides(path, trust, key, journal)
    barrier = Barrier(2, timeout=5)
    drained = Event()
    shutdown = Event()
    calls = []
    original = software.observe

    class ObservedPool(collection.ThreadPoolExecutor):
        def shutdown(self, *args, **kwargs):
            shutdown.set()
            super().shutdown(*args, **kwargs)

    def interrupt(*args):
        calls.append(args)
        if barrier.wait() == 0:
            raise OSError("lost test worker")
        try:
            assert shutdown.wait(5)
            return original(*args)
        finally:
            drained.set()

    with monkeypatch.context() as patch:
        patch.setattr(collection, "ThreadPoolExecutor", ObservedPool)
        patch.setattr(software, "observe", interrupt)
        with pytest.raises(OSError, match="lost test worker"):
            workflows.collect(path, trust, key, journal, "checks", check_workers=2)
    assert len(calls) == 2 and drained.is_set()
    assert (journal / "checks-000000.1.start").exists()
    assert not list(journal.glob("checks-*.json"))
    if not retry:
        with pytest.raises(ValueError, match="uncertain"):
            workflows.collect(path, trust, key, journal, "checks", check_workers=2)
        return
    result = workflows.collect(path, trust, key, journal, "checks", check_workers=2)
    assert result["attempts"]["checks"] == {"batches": 2, "unresolved": 1}
    observed = read(journal / "checks-000000.json")["body"]
    assert [v["status"] for v in observed["attempts"]] == ["unresolved", "completed"]
    assert len(observed["rows"]) == 12


def test_external_observations_stay_outside_workers(tmp_path, monkeypatch):
    path, trust, key = generate(tmp_path, selection=["repair", "intake"], compact=True)
    _, pin, assessor = generate(tmp_path / "assessor", selection=["intake"])
    plan = read(path)
    for v in plan["workflows"][1]["scenarios"][0]["variants"]:
        v["grade"] = {
            "kind": "assessment",
            "method": digest("method"),
            "material": digest(v["id"]),
            "assessor": read(pin)["signer"],
        }
    _approve(path, trust, plan)
    journal = tmp_path / "journal"
    _sides(path, trust, key, journal)
    original = software.observe
    calls = []

    def observe(rule, *args):
        calls.append(rule["kind"])
        return original(rule, *args)

    monkeypatch.setattr(software, "observe", observe)
    with pytest.raises((OSError, ValueError)):
        workflows.collect(path, trust, key, journal, "checks", check_workers=4)
    assert not calls and not list(journal.glob("checks-*"))
    for request in workflows.assessment_requests(path, trust, journal):
        workflows.attest(request, assessor, "execute", {}, tmp_path)
    result = workflows.collect(path, trust, key, journal, "checks", check_workers=4)
    assert result["records"] == 8 and calls == ["repair"] * 4
    pack = tmp_path / "review"
    result = workflows.publish(path, trust, key, journal, pack)
    assert workflows.verify(pack, trust) == result
    assert result["workflows"][1]["variants"][0]["subject"]["score"] is None


def test_failed_first_dispatch_does_not_fill_queue(tmp_path, monkeypatch):
    path, trust, key = generate(tmp_path, selection=["repair"])
    journal = tmp_path / "journal"
    _sides(path, trust, key, journal)
    calls = []

    class ImmediateFailure(collection.ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            task = super().submit(*args, **kwargs)
            assert isinstance(task.exception(timeout=5), TimeoutError)
            return task

    def failure(*args):
        calls.append(args)
        raise TimeoutError("runner timeout")

    monkeypatch.setattr(collection, "ThreadPoolExecutor", ImmediateFailure)
    monkeypatch.setattr(software, "observe", failure)
    with pytest.raises(TimeoutError, match="runner timeout"):
        workflows.collect(path, trust, key, journal, "checks", check_workers=16)
    assert len(calls) == 1


def test_worker_limit_does_not_change_pages_or_redo_completed_checks(
    tmp_path, monkeypatch
):
    path, trust, key = generate(tmp_path, selection=["repair"], scenarios=9)
    journal = tmp_path / "journal"
    _sides(path, trust, key, journal)
    original = software.observe
    calls = []

    def observe(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(software, "observe", observe)
    page = workflows.collect(
        path, trust, key, journal, "checks", check_workers=16, max_batches=1
    )
    assert not page["complete"] and page["records"] == len(calls) == 32
    assert not (journal / "checks-000001.1.start").exists()
    saved = journal / "checks-000000.json"
    initial = saved.read_bytes()
    rest = workflows.collect(path, trust, key, journal, "checks", check_workers=2)
    assert rest["complete"] and rest["records"] == len(calls) == 36
    assert saved.read_bytes() == initial
    saved.write_bytes(b"{}")
    with pytest.raises(ValueError):
        workflows.collect(path, trust, key, journal, "checks", check_workers=2)
    assert len(calls) == 36
