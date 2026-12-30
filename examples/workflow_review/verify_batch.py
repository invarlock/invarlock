"""Replay independent workflow receipts in manifest order on a CPU recipient."""

import argparse
import json
import multiprocessing
import os
import re
import signal
import tempfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from multiprocessing.connection import wait as readable
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread, current_thread, main_thread

from invarlock import workflows
from invarlock.captured_contracts import json_object, read_file, require_outside

SUMMARY = ("review", "verified", "synthetic", "policy_result", "owner_decision")
FIELDS = {
    "id",
    "review",
    "trust_sha256",
    "receipt_sha256",
    "verifier_identity",
    "verifier_fingerprint",
}


def _pinned(path, expected, limit=65536):
    raw = read_file(path, limit)
    if sha256(raw).hexdigest() != expected:
        raise ValueError("input SHA-256 mismatch")
    return raw


def _inventory(manifest, digest):
    raw = _pinned(manifest, digest, 4 << 20)
    data = json_object(raw, "batch", canonical=False)
    jobs = data.get("jobs")
    if (
        set(data) != {"jobs"}
        or not isinstance(jobs, list)
        or not 1 <= len(jobs) <= 4096
    ):
        raise ValueError("expected 1 to 4096 jobs")
    for job in jobs:
        if not (
            isinstance(job, dict)
            and set(job) == FIELDS
            and all(isinstance(v, str) for v in job.values())
            and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", job["id"])
            and job["verifier_identity"].strip()
            and all(
                re.fullmatch(r"[0-9a-f]{64}", job[k])
                for k in ("trust_sha256", "receipt_sha256")
            )
            and all(
                re.fullmatch(r"sha256:[0-9a-f]{64}", job[k])
                for k in ("review", "verifier_fingerprint")
            )
        ):
            raise ValueError("invalid receipt job")
    for field in ("id", "review", "receipt_sha256"):
        if len({j[field] for j in jobs}) != len(jobs):
            raise ValueError(f"duplicate {field}")
    return jobs


def _replay(job, packages, expectations):
    name = job["id"]
    root = packages / name
    try:
        # Pass the exact pinned bytes to the installed verifier, even if a
        # source file is replaced between checking its digest and replay.
        with TemporaryDirectory() as tmp:
            snapshot = Path(tmp).resolve()
            trust = snapshot / "trust.json"
            receipt = snapshot / "receipt.json"
            trust.write_bytes(
                _pinned(expectations / f"{name}.json", job["trust_sha256"])
            )
            receipt.write_bytes(_pinned(root / "receipt.json", job["receipt_sha256"]))
            profile = workflows.verify_receipt(
                root / "evidence",
                trust,
                receipt,
                job["verifier_fingerprint"],
                job["verifier_identity"],
            )
        if profile["verified"] is not True or profile["review"] != job["review"]:
            raise ValueError("unexpected review")
        return {"id": name, **{k: profile[k] for k in SUMMARY}}
    except Exception:
        raise ValueError(f"cannot verify job {name}") from None


@contextmanager
def _interrupts(enabled):
    if not enabled or current_thread() is not main_thread():
        yield None
        return
    requested = None

    def record(signum, frame):
        nonlocal requested
        requested = signum

    def check():
        if requested is not None:
            raise SystemExit(128 + requested)

    # Handlers only set a flag. Never close descriptors, raise, or acquire
    # locks from inside a signal handler during spawn or cleanup.
    try:
        with ExitStack() as restore:
            for sig, default in (
                (signal.SIGINT, signal.default_int_handler),
                (signal.SIGTERM, signal.SIG_DFL),
            ):
                if signal.getsignal(sig) == default:
                    restore.callback(signal.signal, sig, default)
                    signal.signal(sig, record)
            yield check
    finally:
        check()


def _watch_parent(reader, directory):
    tempfile.tempdir = directory

    def stop():
        readable([reader])
        os._exit(1)

    Thread(target=stop, daemon=True).start()


@contextmanager
def _pool(workers):
    spawn = multiprocessing.get_context("spawn")
    reader, writer = spawn.Pipe(duplex=False)
    # Only the parent owns the writer. Join cancelled workers before
    # removing their private snapshots, even after an abrupt worker exit.
    with (
        reader,
        writer,
        TemporaryDirectory() as directory,
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=spawn,
            initializer=_watch_parent,
            initargs=(reader, directory),
        ) as pool,
    ):
        try:
            yield pool
        except BaseException:
            # A failed submit may leave a worker running without a Future.
            # Cancel before executor shutdown can wait on that worker.
            writer.close()
            raise


def verify_batch(
    manifest, manifest_sha256, packages, expectations, *, workers=1, _check=None
):
    """Check all jobs or raise. No aggregate policy or owner decision."""
    require_outside(manifest, packages)
    require_outside(expectations, packages)
    require_outside(packages, expectations)
    jobs = _inventory(manifest, manifest_sha256)
    if type(workers) is not int or not 1 <= workers <= min(256, len(jobs)):
        raise ValueError("choose 1 to 256 workers, at most one per job")
    if workers == 1:
        rows = []
        for job in jobs:
            if _check:
                _check()
            rows.append(_replay(job, packages, expectations))
    else:
        with _pool(workers) as pool:
            pending = {}
            results = {}
            next_index = 0
            while next_index < len(jobs) or pending:
                if _check:
                    _check()
                while len(pending) < workers and next_index < len(jobs):
                    if _check:
                        _check()
                    job = jobs[next_index]
                    task = pool.submit(_replay, job, packages, expectations)
                    pending[task] = next_index
                    next_index += 1
                # Check every returned result before admitting new work.
                done, _ = wait(
                    pending,
                    timeout=0.2 if _check else None,
                    return_when=FIRST_COMPLETED,
                )
                for task in done:
                    index = pending.pop(task)
                    try:
                        results[index] = task.result()
                    except Exception:
                        # Keep the drain interruptible. Admit no more work.
                        while pending:
                            if _check:
                                _check()
                            _, pending = wait(pending, timeout=0.2 if _check else None)
                        raise
            rows = [results[i] for i in range(len(jobs))]
    return {"manifest_sha256": manifest_sha256, "verified": True, "jobs": rows}


def main(argv=None, *, _standalone=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--sha256", required=True, help="independently approved manifest digest"
    )
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--expectations", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        with _interrupts(_standalone) as check:
            result = verify_batch(
                args.manifest,
                args.sha256,
                args.packages,
                args.expectations,
                workers=args.workers,
                _check=check,
            )
    except (ValueError, OSError, RuntimeError, EOFError) as exc:
        reason = str(exc) if type(exc) is ValueError else "batch verification failed"
        parser.error(reason)
    print(json.dumps(result))


if __name__ == "__main__":
    main(_standalone=True)
