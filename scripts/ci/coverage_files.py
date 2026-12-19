"""Apply the coverage.py threshold to each source while loading its data once."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from coverage import Coverage
from coverage.exceptions import CoverageException

CORE = Path("src/invarlock")
RUNTIME = tuple(
    CORE / name for name in ("diagnostics", "runtime_providers", "judge_measurements")
)


def sources(group: str) -> list[Path]:
    """Keep local source discovery independent of what coverage measured."""
    if group == "core":
        return sorted(
            path
            for path in CORE.rglob("*.py")
            if path.name != "__init__.py"
            and not any(path.is_relative_to(root) for root in RUNTIME)
        )
    if group == "runtime":
        return sorted(
            path
            for root in RUNTIME
            for path in root.rglob("*.py")
            if path.name != "__init__.py"
        )
    if group == "examples":
        exempt = set(
            Path("examples/coverage-exemptions.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        return sorted(
            path
            for path in Path("examples").rglob("*.py")
            if path.name != "__init__.py"
            and path.is_file()
            and path.as_posix() not in exempt
        )
    tracked = subprocess.check_output(
        [
            "git",
            "ls-files",
            "-z",
            "scripts/checks/*.py",
            "scripts/security/*.py",
            "scripts/ci/*.py",
            "scripts/prepare_qualification_suites.py",
        ]
    )
    return [Path(os.fsdecode(name)) for name in tracked.split(b"\0") if name]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rcfile", required=True)
    parser.add_argument("--fail-under", type=int, required=True)
    parser.add_argument(
        "--group", choices=("core", "runtime", "examples", "maintenance")
    )
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args(argv)
    if not 0 <= args.fail_under <= 100:
        parser.error("expected a percentage from 0 to 100")
    try:
        paths = sources(args.group) if args.group else args.paths
        if not paths:
            parser.error("no source files selected")
        if args.group:
            # Explicit release examples are required even if exempt from discovery.
            paths.extend(args.paths)
        cov = Coverage(config_file=args.rcfile)
        cov.load()
        measured = cov.get_data().measured_files()
        precision = cov.get_option("report:precision")
        for path in paths:
            # Passing an unmeasured source directly can report an empty file as 100%.
            name = str(path.absolute())
            if name not in measured:
                print(f"No data to report for {path}", file=sys.stderr)
                return 1
            total = cov.report([name])
            # Match coverage report --fail-under at the configured precision.
            if round(total, precision) < args.fail_under or (
                args.fail_under == 100 and total != 100
            ):
                print(
                    f"Coverage failure for {path} at {total:.{precision}f}% (minimum {args.fail_under}%)",
                    file=sys.stderr,
                )
                return 2
    except (OSError, subprocess.CalledProcessError, CoverageException) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
