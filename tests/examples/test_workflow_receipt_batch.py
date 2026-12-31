"""Replay independently approved receipts, preserving each policy outcome."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import pytest

from examples.workflow_review import verify_batch
from examples.workflow_review.generate import generate
from invarlock import workflows


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def batch(tmp_path):
    packages = tmp_path / "packages"
    expectations = tmp_path / "approved"
    expectations.mkdir()
    _, identity, key = generate(tmp_path / "reviewer", selection=["intake"])
    verifier = json.loads(identity.read_bytes())["signer"]
    jobs = []
    for name, options in (("z", {"reject": True}), ("a", {}), ("x", {"missing": True})):
        root = tmp_path / name
        plan, trust, signer = generate(root, selection=["intake"], **options)
        approved = expectations / f"{name}.json"
        copyfile(trust, approved)
        folder = packages / name
        evidence = folder / "evidence"
        for role in ("baseline", "subject"):
            workflows.collect(plan, trust, signer, root / "journal", role)
        review = workflows.publish(plan, trust, signer, root / "journal", evidence)
        receipt = folder / "receipt.json"
        workflows.verify(
            evidence,
            approved,
            receipt=receipt,
            verifier_signing_key=key,
            verifier_identity="recipient",
        )
        jobs.append(
            {
                "id": name,
                "review": review["review"],
                "trust_sha256": pin(approved),
                "receipt_sha256": pin(receipt),
                "verifier_identity": "recipient",
                "verifier_fingerprint": verifier,
            }
        )
    manifest = tmp_path / "jobs.json"
    manifest.write_text(json.dumps({"jobs": jobs}))
    return manifest, pin(manifest), packages, expectations


def command(batch):
    manifest, digest, packages, expectations = batch
    return [
        sys.executable,
        Path(verify_batch.__file__),
        manifest,
        "--sha256",
        digest,
        "--packages",
        packages,
        "--expectations",
        expectations,
        "--workers",
        "2",
    ]


@pytest.mark.parametrize("malformed", [False, True])
def test_worker_startup_eof(monkeypatch, capsys, tmp_path, malformed):
    import os
    from multiprocessing.context import SpawnProcess

    forkserver = pytest.importorskip("multiprocessing.forkserver")
    launcher = pytest.importorskip("multiprocessing.popen_forkserver")
    starts = []

    def closed_status(fds):
        starts.append(True)
        read, write = os.pipe()
        os.close(write)
        return read, os.open(os.devnull, os.O_WRONLY)

    # Exercise CPython's real startup PID read without starting a server.
    monkeypatch.setattr(SpawnProcess, "_Popen", staticmethod(launcher.Popen))
    monkeypatch.setattr(forkserver, "connect_to_new_process", closed_status)
    jobs = []
    for name in ("a", "b"):
        digest = name * 64
        jobs.append(
            {
                "id": name,
                "review": "sha256:" + digest,
                "trust_sha256": digest,
                "receipt_sha256": digest,
                "verifier_identity": "inert",
                "verifier_fingerprint": "sha256:" + digest,
            }
        )
    if malformed:
        jobs[-1]["receipt_sha256"] = jobs[0]["receipt_sha256"]
    manifest = tmp_path / "private-fixture.json"
    manifest.write_text(json.dumps({"jobs": jobs}))
    inputs = manifest, pin(manifest), tmp_path / "packages", tmp_path / "approved"
    with pytest.raises(SystemExit) as failed:
        verify_batch.main(list(map(str, command(inputs)[2:])))
    assert failed.value.code == 2
    assert len(starts) == (0 if malformed else 1)
    result = capsys.readouterr()
    reason = "duplicate receipt_sha256" if malformed else "batch verification failed"
    assert not result.out and result.err.endswith(": error: " + reason + "\n")
    assert str(tmp_path) not in result.err and "Traceback" not in result.err


def test_serial_and_pool_agree_on_mixed_outcomes(batch):
    result = verify_batch.verify_batch(*batch)
    assert result == json.loads(subprocess.check_output(command(batch), timeout=60))
    assert result["verified"] and result["manifest_sha256"] == batch[1]
    rows = result["jobs"]
    assert [j["id"] for j in rows] == ["z", "a", "x"]
    assert [j["policy_result"] for j in rows] == [
        "regression",
        "pass",
        "insufficient_evidence",
    ]
    assert all(
        j["verified"] and j["synthetic"] and j["owner_decision"] is None for j in rows
    )


def test_incomplete_batch_never_emits_partial_success(batch):
    manifest, _, packages, _ = batch
    (packages / "x" / "receipt.json").unlink()
    result = subprocess.run(command(batch), capture_output=True, timeout=60)
    assert result.returncode != 0 and not result.stdout
    assert b"job x" in result.stderr
    assert bytes(str(manifest.parent), "utf-8") not in result.stderr


def test_invalid_batch_configuration(batch):
    manifest, _, packages, expectations = batch
    for count in (0, True, 4, 257):
        with pytest.raises(ValueError):
            verify_batch.verify_batch(*batch, workers=count)
    with pytest.raises(ValueError):
        verify_batch.verify_batch(manifest, pin(manifest), packages, packages)
    with pytest.raises(ValueError):
        verify_batch.verify_batch(manifest, "0" * 64, packages, expectations)


def test_failure_stops_new_admissions(batch, monkeypatch):
    from concurrent.futures import Future, wait
    from contextlib import nullcontext

    submitted = []
    pending = Future()

    class Pool:
        @staticmethod
        def submit(function, job, *_):
            submitted.append(job["id"])
            if len(submitted) == 2:
                return pending
            result = Future()
            result.set_exception(ValueError("missing receipt"))
            return result

    def wait_for_jobs(tasks, **kwargs):
        # Finish the second job only when the verifier drains after the failure.
        if "return_when" not in kwargs:
            assert set(tasks) == {pending} and kwargs["timeout"] is None
            pending.set_result(None)
        return wait(tasks, **kwargs)

    monkeypatch.setattr(verify_batch, "wait", wait_for_jobs)
    monkeypatch.setattr(
        verify_batch, "ProcessPoolExecutor", lambda **kw: nullcontext(Pool())
    )
    with pytest.raises(ValueError, match="missing receipt"):
        verify_batch.verify_batch(*batch, workers=2)
    assert submitted == ["z", "a"] and pending.done()


@pytest.mark.parametrize(
    ("field", "bad"),
    [("trust_sha256", "0"), ("receipt_sha256", "Z" * 64), ("verifier_identity", "")],
)
def test_invalid_expectations_rejected_before_worker_start(batch, field, bad):
    manifest, _, _, _ = batch
    data = json.loads(manifest.read_bytes())
    data["jobs"][0][field] = bad
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="invalid receipt job"):
        verify_batch._inventory(manifest, pin(manifest))


def test_exact_inventory_and_verifier_required(batch):
    manifest, _, packages, expectations = batch
    first, second, _ = json.loads(manifest.read_bytes())["jobs"]
    manifest.write_text(json.dumps({"jobs": [first]}))
    with pytest.raises(ValueError):
        verify_batch.verify_batch(*batch)  # Omission under the original pin.
    for changed in (
        {"id": "a"},
        {"review": second["review"]},
        {"receipt_sha256": second["receipt_sha256"]},
        {"id": "../z"},
        {"trust_sha256": second["trust_sha256"]},
        {"verifier_identity": "other"},
        {"verifier_fingerprint": "sha256:" + "0" * 64},
        {"review": "sha256:" + "1" * 64},
        {"unknown": True},
    ):
        manifest.write_text(json.dumps({"jobs": [first | changed, second]}))
        with pytest.raises(ValueError):
            verify_batch.verify_batch(manifest, pin(manifest), packages, expectations)
    copyfile(packages / "a" / "receipt.json", packages / "z" / "receipt.json")
    # A pin on the substituted receipt still cannot bind it to another package.
    first["receipt_sha256"] = second["receipt_sha256"]
    manifest.write_text(json.dumps({"jobs": [first]}))
    with pytest.raises(ValueError):
        verify_batch.verify_batch(manifest, pin(manifest), packages, expectations)


@pytest.mark.parametrize(
    "raw", [b'{"jobs":[]}', b'{"jobs":[],"jobs":[{}]}', b'{"jobs":{}}']
)
def test_manifest_parse_failure(raw, tmp_path):
    manifest = tmp_path / "jobs.json"
    manifest.write_bytes(raw)
    with pytest.raises(ValueError):
        verify_batch.verify_batch(
            manifest, pin(manifest), tmp_path / "packs", tmp_path / "trust"
        )


def test_each_job_needs_the_exact_trust_and_evidence(batch):
    _, _, packages, expectations = batch
    path = packages / "a" / "evidence" / "plan.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="job a"):
        verify_batch.verify_batch(*batch)
    (expectations / "z.json").unlink()
    with pytest.raises(ValueError, match="job z"):
        verify_batch.verify_batch(*batch)


def test_cli_returns_only_complete_results(batch, capsys):
    args = list(map(str, command(batch)[2:]))
    verify_batch.main(args)
    assert len(json.loads(capsys.readouterr().out)["jobs"]) == 3
    with pytest.raises(SystemExit) as failed:
        verify_batch.main(args[:-1] + ["0"])
    assert failed.value.code == 2
    assert not capsys.readouterr().out


@pytest.fixture
def signal_handlers(monkeypatch):
    from types import SimpleNamespace

    sig = verify_batch.signal
    handlers = {sig.SIGINT: sig.default_int_handler, sig.SIGTERM: sig.SIG_DFL}
    monkeypatch.setattr(
        verify_batch,
        "signal",
        SimpleNamespace(
            **(
                vars(sig)
                | {"signal": handlers.__setitem__, "getsignal": handlers.__getitem__}
            )
        ),
    )
    return handlers


def test_serial_stop_preserves_ignored_signal(
    batch, signal_handlers, monkeypatch, capsys
):
    sig = verify_batch.signal
    signal_handlers[sig.SIGINT] = sig.SIG_IGN
    saved = signal_handlers.copy()
    replay = verify_batch._replay
    completed = []

    def stop_after_first(job, *paths):
        assert signal_handlers[sig.SIGINT] == sig.SIG_IGN
        row = replay(job, *paths)
        completed.append(row["id"])
        signal_handlers[sig.SIGTERM](sig.SIGTERM, None)
        return row

    monkeypatch.setattr(verify_batch, "_replay", stop_after_first)
    args = list(map(str, command(batch)[2:-2]))  # Default to one worker.
    with pytest.raises(SystemExit) as interrupted:
        verify_batch.main(args, _standalone=True)
    assert interrupted.value.code == 128 + sig.SIGTERM
    assert completed == ["z"] and not capsys.readouterr().out
    assert signal_handlers == saved


@pytest.mark.parametrize("boundary", ["entry", "admit", "submit", "drain", "join"])
@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM"])
def test_cli_stop_during_batch(
    monkeypatch, tmp_path, capsys, boundary, name, signal_handlers
):
    from concurrent.futures import Future
    from contextlib import contextmanager
    from types import SimpleNamespace

    requested = getattr(verify_batch.signal, name)
    handlers = signal_handlers
    saved = handlers.copy()
    jobs = [{"id": key} for key in "abc"]
    monkeypatch.setattr(verify_batch, "_inventory", lambda *_: jobs)
    submitted = []
    joined = []

    def interrupt():
        # Repeated calls must return without closing a descriptor or raising.
        for _ in range(2):
            handlers[requested](requested, None)

    def submit(_fn, job, *_paths):
        submitted.append(job)
        future = Future()
        if boundary == "admit":
            interrupt()
        if boundary == "submit" and len(submitted) == 2:
            interrupt()
            raise OSError("pool startup failed")
        if boundary == "join":
            future.set_result(job)
        elif len(submitted) == 1:
            future.set_exception(ValueError("first job failed"))
        return future

    @contextmanager
    def pool(**options):
        reader, directory = options["initargs"]
        if boundary == "entry":
            joined.append((reader, directory))
            interrupt()
            raise OSError("pool entry failed")
        try:
            yield SimpleNamespace(submit=submit)
        finally:
            if boundary == "join":
                interrupt()
            joined.append((reader.poll(), directory))

    def wait(tasks, **kwargs):
        if "return_when" not in kwargs:
            if boundary == "drain":
                interrupt()
                return set(), set(tasks)
            return set(tasks), set()
        return {next(iter(tasks))}, set()

    monkeypatch.setattr(verify_batch, "ProcessPoolExecutor", pool)
    monkeypatch.setattr(verify_batch, "wait", wait)
    inputs = tmp_path / "manifest", "0" * 64, tmp_path / "packs", tmp_path / "approved"
    with pytest.raises(SystemExit) as interrupted:
        verify_batch.main(list(map(str, command(inputs)[2:])), _standalone=True)
    assert interrupted.value.code == 128 + requested
    assert not capsys.readouterr().out
    assert handlers == saved
    if boundary == "entry":
        assert not submitted and joined[0][0].closed
    else:
        count = {"admit": 1, "join": 3}.get(boundary, 2)
        assert submitted == jobs[:count]
        assert joined[0][0] is (boundary != "join")
    assert not Path(joined[0][1]).exists()


def test_embedded_callers_leave_handlers_alone(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    def assert_disabled(enabled):
        with verify_batch._interrupts(enabled) as check:
            assert check is None

    monkeypatch.setattr(verify_batch, "signal", None)
    assert_disabled(False)
    with ThreadPoolExecutor(1) as threads:
        threads.submit(assert_disabled, True).result(timeout=5)
