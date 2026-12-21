from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.checks import benchmarks


def test_source_startup_reports_distinct_launches() -> None:
    result = subprocess.run(
        [sys.executable, benchmarks.__file__, "help", "version", "report"],
        cwd=benchmarks.ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert report["source"] == "checkout"
    assert report["python"] == sys.version.split()[0]
    runs = report["runs"]
    assert [run["workload"] for run in runs] == ["help", "version", "report"]
    for run in runs:
        assert run["exit_code"] == 0
        assert run["wall_seconds"] > 0
        assert run["peak_rss_bytes"] > 0
    assert "Usage" in result.stderr
    assert "InvarLock" in result.stderr
    assert "Recorded policy result: Policy not met" in result.stderr


def test_failed_startup_keeps_other_measurements(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(benchmarks.STARTUP, "help", ("--invalid-option",))
    assert benchmarks.main(["help", "version"]) == 1
    runs = json.loads(capfd.readouterr().out)["runs"]
    assert [run["exit_code"] for run in runs] == [2, 0]


@pytest.mark.parametrize("platform,peak", [("linux", 2048), ("darwin", 2)])
def test_peak_rss_units(
    platform: str, peak: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(os, "posix_spawn", lambda *args, **kwargs: 7)
    monkeypatch.setattr(
        os, "wait4", lambda pid, flags: (pid, 0, SimpleNamespace(ru_maxrss=2))
    )
    assert benchmarks.measure("help", "invarlock", "--help")["peak_rss_bytes"] == peak


def test_unsupported_memory_units_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "unsupported")
    with pytest.raises(SystemExit, match="2"):
        benchmarks.main(["version"])


def test_counts_real_pytest_outcomes_independently_of_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    example = tmp_path / "test_outcomes.py"
    example.write_text(
        """import pytest

def test_pass():
    pass

def test_skip():
    pytest.skip("missing prerequisite")

def test_fail():
    assert False

def test_setup_error(missing_fixture):
    pass
"""
    )
    monkeypatch.setenv("PYTEST_ADDOPTS", "--collect-only")
    monkeypatch.setitem(benchmarks.TESTS, "judge", str(example))
    assert benchmarks.main(["judge"]) == 1
    run = json.loads(capfd.readouterr().out)["runs"][0]
    assert run["exit_code"] == 1
    assert run["tests"] == {"cases": 4, "passed": 1, "skipped": 1, "failed": 2}


@pytest.mark.parametrize(
    "report,expected_exit,counts",
    [
        (None, 1, None),
        ("<testsuites/>", 1, None),
        ("<incomplete", 1, None),
        (
            '<testsuite><testcase time="40"/><testcase time="50"/></testsuite>',
            0,
            {"cases": 2, "passed": 2, "skipped": 0, "failed": 0},
        ),
        (
            "<testsuite><testcase/><testcase><skipped/></testcase></testsuite>",
            1,
            {"cases": 2, "passed": 1, "skipped": 1, "failed": 0},
        ),
        (
            "<testsuite><testcase><failure/></testcase></testsuite>",
            1,
            {"cases": 1, "passed": 0, "skipped": 0, "failed": 1},
        ),
        (
            "<testsuite><testcase><error/></testcase></testsuite>",
            1,
            {"cases": 1, "passed": 0, "skipped": 0, "failed": 1},
        ),
    ],
)
def test_report_validation_keeps_measured_wall_time(
    report: str | None,
    expected_exit: int,
    counts: dict[str, int] | None,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    def successful_command(workload: str, *args: str) -> dict[str, object]:
        if report is not None:
            path = next(
                arg.split("=", 1)[1] for arg in args if arg.startswith("--junitxml=")
            )
            Path(path).write_text(report)
        return {"workload": workload, "exit_code": 0, "wall_seconds": 12}

    monkeypatch.setattr(benchmarks, "measure", successful_command)
    assert benchmarks.main(["constant"]) == expected_exit
    run = json.loads(capfd.readouterr().out)["runs"][0]
    assert run["exit_code"] == 0
    assert run["wall_seconds"] == 12
    assert ("report_error" in run) == bool(expected_exit)
    assert run.get("tests") == counts
