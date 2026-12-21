"""Measure fresh Python processes from the checkout on Linux or macOS.

Run in the development environment from the repository root.

    python scripts/checks/benchmarks.py help version report
    python scripts/checks/benchmarks.py constant varied judge

Report opens a signed 400-pair likelihood regression with the default CLI.
The constant workload replays signed evidence for 50,000 pairs with a fixed
score difference. The varied workload computes an interval over 12,000 pairs
with varying score differences. Judge runs the policy boundary matrix.
Repeat a workload name for another sample.

JSON on stdout records wall time and peak resident memory per launch, including
pytest startup and fixture setup. JUnit supplies case counts only. Test errors
count as failures. Child output goes to stderr. Skipped or failed cases, a
failed command or an unusable report give a nonzero exit status. There are
no performance limits.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
STARTUP = {
    "help": ("--help",),
    "version": ("--version",),
    "report": (
        "report",
        str(
            ROOT / "examples/captured-results/references/mistral-7b-likelihood/evidence"
        ),
    ),
}
TESTS = {
    "constant": "tests/evaluation_comparison/test_default_resource_budget.py"
    "::test_default_supports_one_scalar_over_the_complete_50000_case_schedule",
    "varied": "tests/evaluation_comparison/test_capacity.py"
    "::test_capacity_nonconstant_recorded_scalar_interval",
    "judge": "tests/judge_measurements/test_judge_policy_boundary_matrix.py",
}


def measure(workload: str, *arguments: str) -> dict[str, object]:
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(ROOT / "src"), str(ROOT))),
        PYTHONSAFEPATH="1",
        PYTEST_ADDOPTS="",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    command = [sys.executable, "-m", *arguments]
    start = time.perf_counter()
    pid = os.posix_spawn(
        sys.executable, command, env, file_actions=[(os.POSIX_SPAWN_DUP2, 2, 1)]
    )
    # wait4 reports this child's peak, independent of earlier, larger workloads.
    _, status, usage = os.wait4(pid, 0)
    elapsed = time.perf_counter() - start
    return {
        "workload": workload,
        "exit_code": os.waitstatus_to_exitcode(status),
        "wall_seconds": elapsed,
        "peak_rss_bytes": usage.ru_maxrss * (1024 if sys.platform == "linux" else 1),
    }


def count_cases(path: Path) -> dict[str, int]:
    counts = {"passed": 0, "skipped": 0, "failed": 0}
    for case in ET.parse(path).iter("testcase"):
        if case.find("failure") is not None or case.find("error") is not None:
            counts["failed"] += 1
        elif case.find("skipped") is not None:
            counts["skipped"] += 1
        else:
            counts["passed"] += 1
    counts["cases"] = sum(counts.values())
    if not counts["cases"]:
        raise ValueError("empty test report")
    return counts


def run_workload(name: str) -> dict[str, object]:
    if name in STARTUP:
        return measure(name, "invarlock", *STARTUP[name])
    with TemporaryDirectory() as directory:
        report = Path(directory) / "results.xml"
        run = measure(
            name,
            "pytest",
            "-p",
            "no:cacheprovider",
            f"--junitxml={report}",
            str(ROOT / TESTS[name]),
        )
        try:
            counts = count_cases(report)
            run["tests"] = counts
            if counts["passed"] != counts["cases"]:
                run["report_error"] = "Workload includes skipped or failed cases"
        except (OSError, ET.ParseError, ValueError):
            run["report_error"] = "Missing, invalid or empty pytest report"
        return run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("workloads", nargs="+", choices=(*STARTUP, *TESTS))
    args = parser.parse_args(argv)
    if sys.platform not in {"linux", "darwin"}:
        parser.error("peak memory measurement requires Linux or macOS")
    runs = [run_workload(name) for name in args.workloads]
    report = {
        "source": "checkout",
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "runs": runs,
    }
    print(json.dumps(report, indent=2))
    return int(any(run["exit_code"] or "report_error" in run for run in runs))


if __name__ == "__main__":
    raise SystemExit(main())
