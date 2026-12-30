"""Exercise only the worker's exit translation with inert, mocked subprocesses."""

import io
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from invarlock.workflows import software
from invarlock.workflows.contracts import digest


def run_worker(path, language, codes, payload=b""):
    replies = [SimpleNamespace(returncode=x) for x in codes]
    data = SimpleNamespace(buffer=io.BytesIO(payload))
    with (
        patch.object(sys, "stdin", data),
        patch.object(sys, "argv", [str(path), language, "0"]),
        patch("shutil.copytree"),
        patch.object(Path, "write_text"),
        patch.object(subprocess, "run", side_effect=replies) as child,
    ):
        try:
            runpy.run_path(str(path))
        except SystemExit as error:
            assert child.call_count == len(codes)
            return error.code
    raise AssertionError("worker did not exit")


def test_software_worker_distinguishes_signal_from_rejected_code():
    path = Path(__file__).resolve().parents[2] / "runtime/workflow-checks/runner.py"
    for language, prefix in (
        ("go", []),
        ("go", [0]),
        ("python", []),
        ("typescript", []),
    ):
        for child, code, status in ((1, 42, "invalid"), (-9, 43, "interrupted")):
            observed = run_worker(path, language, [*prefix, child])
            assert observed == code
            with (
                patch("shutil.which", return_value="inert"),
                patch.object(subprocess, "Popen"),
                patch.object(
                    software, "communicate_bounded", return_value=(observed, b"", b"")
                ),
            ):
                assert software._run(digest("image"), language, "", 0) == {
                    "status": status,
                    "value": None,
                }


def test_dead_container_client_requests_one_named_cleanup():
    for x, code in ((40, -9), (None, -15), (40, 42), (40, 43), (40, 0)):
        fake = SimpleNamespace(PIPE=-1, Popen=Mock(), run=Mock())
        with (
            patch.object(software, "shutil", SimpleNamespace(which=lambda _: "inert")),
            patch.object(software, "subprocess", fake),
            patch.object(
                software, "communicate_bounded", return_value=(code, b"43", b"")
            ),
        ):
            try:
                outcome = software._isolated("fixture", "go", b"", x=x)
            except ValueError as exc:
                assert code < 0 and x is not None
                assert str(exc) == "isolated worker infrastructure failure"
            else:
                assert (
                    outcome
                    == {
                        -15: ("infrastructure", b""),
                        42: ("invalid", b""),
                        43: ("interrupted", b""),
                        0: ("observed", b"43"),
                    }[code]
                )
        fake.Popen.assert_called_once()
        command = fake.Popen.call_args.args[0]
        name = command[command.index("--name") + 1]
        assert name.startswith("check-")
        if code < 0:
            fake.run.assert_called_once_with(
                ["inert", "rm", "-f", name],
                capture_output=True,
                timeout=15,
                check=False,
            )
        else:
            fake.run.assert_not_called()


def test_function_worker_refuses_overflow_before_decode_or_dispatch():
    path = Path(__file__).resolve().parents[2] / "runtime/workflow-checks/runner.py"
    # The writer and child process are mocked. The sentinel splits a UTF-8 character.
    prefix = b"def solve(x): return x + 1\n#".ljust(65536, b"x")
    assert run_worker(path, "python", [0], prefix) == 0
    for suffix in (b"x", "é".encode()):
        assert run_worker(path, "python", [], prefix + suffix) == 44
