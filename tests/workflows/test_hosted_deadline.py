"""Offline checks of the deadline shared by the collector and HTTP child."""

import os
import subprocess
import time
from subprocess import run as run_child
from types import SimpleNamespace

import pytest

from invarlock.workflows import hosted, hosted_transport
from invarlock.workflows.contracts import encode
from tests.workflows import test_hosted_transport as exchange
from tests.workflows.test_hosted_session import _reply, _session
from tests.workflows.test_hosted_wire import _response

isolate = exchange.isolate


@pytest.mark.parametrize(
    "duration_ns, stop",
    [(124_000_000, "answer"), (124_000_001, "timeout"), (125_000_000, None)],
)
def test_continuation_spends_only_remaining_session_time(
    monkeypatch, duration_ns, stop
):
    session = _session()
    session.apply({**_reply(session), "elapsed_ms": 1875})
    worker = hosted.Hosted(session.model, allowance=1)
    now = 0
    deadlines = []

    def admit():
        nonlocal now
        now += 25_000_000
        return True

    def run(args, **options):
        nonlocal now
        deadlines.append((float(args[-2]), options["timeout"]))
        now = duration_ns
        return subprocess.CompletedProcess(args, 0, stdout=encode(_response()))

    clock = SimpleNamespace(monotonic=lambda: now / 1e9, monotonic_ns=lambda: now)
    monkeypatch.setattr(hosted, "time", clock)
    monkeypatch.setattr(hosted_transport, "time", clock)
    monkeypatch.setattr(hosted_transport, "network_policy_allows", admit)
    monkeypatch.setattr(hosted_transport.subprocess, "run", run)

    if stop is None:
        # An expired transport cannot supply a completed turn.
        with pytest.raises(ValueError, match="failed or expired"):
            worker.run([session])
        assert len(session.events) == 1 and session.elapsed == 1875
    else:
        # A timely response can still consume the last recorded millisecond.
        worker.run([session])
        assert session.elapsed == (1999 if stop == "answer" else 2000)
        assert (session.answer is None) == (stop == "timeout")
        _session().replay(session.record())
    assert session.stop == stop and worker.remaining == 0
    assert deadlines == [(0.125, 0.1)]


@pytest.mark.parametrize(
    "status, data",
    [(1, b"{}"), (0, b""), (0, b"{} "), (0, b"[]")],
    ids=["failed-after-write", "empty", "oversized", "wrong-shape"],
)
def test_parent_checks_child_status_and_bytes_before_return(monkeypatch, status, data):
    calls = []

    def run(args, **options):
        calls.append(args)
        return subprocess.CompletedProcess(args, status, stdout=data)

    monkeypatch.setattr(hosted_transport.subprocess, "run", run)
    with pytest.raises(ValueError, match="failed or expired"):
        exchange.send(max_response_bytes=2)
    assert len(calls) == 1


def test_interrupted_chunked_reply_discards_complete_json(monkeypatch):
    requests, closed, reads = exchange.simulate(
        monkeypatch,
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n",
    )
    with pytest.raises(ValueError, match="failed or expired"):
        exchange.send()
    assert len(requests) == len(closed) == len(reads) == 1


@pytest.mark.parametrize(
    "phase, sent, read", [("connect", 0, 0), ("request", 1, 0), ("close", 1, 1)]
)
def test_connection_failure_closes_once_without_retry(monkeypatch, phase, sent, read):
    requests, closed, reads = exchange.simulate(
        monkeypatch, b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"
    )
    connection = hosted_transport.http.client.HTTPSConnection
    original = getattr(connection, phase)

    def disconnect(*args, **kwargs):
        original(*args, **kwargs)
        raise ConnectionResetError()

    monkeypatch.setattr(connection, phase, disconnect)
    with pytest.raises(ValueError, match="failed or expired"):
        exchange.send()
    assert (len(requests), len(reads), len(closed)) == (sent, read, 1)


@pytest.mark.skipif(os.name != "posix", reason="Requires waitpid and POSIX exit status")
@pytest.mark.parametrize("mode", ["echo", "stall"])
def test_attempt_reaps_child_on_completion_and_deadline(tmp_path, monkeypatch, mode):
    script = tmp_path / "child.py"
    script.write_text(
        """import os
import sys
import time

label, body = sys.stdin.buffer.read().split(b"\\n", 1)
stall = sys.argv[1] == "stall"
assert label == (b"" if stall else b"fixture")
with open("child.pid", "w") as handle:
    print(os.getpid(), file=handle)
if stall:
    time.sleep(30)
sys.stdout.buffer.write(body)
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(hosted_transport, "__file__", str(script))
    # Keep the real process handle to check its status without polling or
    # accidentally reaping a child left behind by the transport.
    children = []
    launch = subprocess.Popen

    def observe(*args, **options):
        child = launch(*args, **options)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", observe)
    monkeypatch.setattr(subprocess, "run", run_child)
    label = "" if mode == "stall" else "fixture"
    deadline = time.monotonic() + 3
    reply = hosted_transport._attempt(mode, exchange.BODY, deadline, 1024, label)
    (child,) = children
    assert child.pid == int((tmp_path / "child.pid").read_text())
    if mode == "stall":
        assert time.monotonic() >= deadline
        assert reply is None and child.returncode < 0
    else:
        assert reply == exchange.BODY and child.returncode == 0
    with pytest.raises(ChildProcessError):
        os.waitpid(child.pid, os.WNOHANG)
