"""Execute a current scalar profile and independently qualify a fresh output."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

import matrix  # noqa: E402
from maintained.publication import run_and_publish  # noqa: E402
from maintained.scalar_semantics import CONFIGURATIONS  # noqa: E402


def execute(
    *, provider: str, cases: Path, schedule: Path, output: Path
) -> dict[str, Any]:
    if output.exists() or output.is_symlink():
        raise ValueError("fresh scalar qualification output already exists")
    definition = next(
        item
        for item in matrix.load(ROOT / "scalar-profiles.json")["profiles"]
        if item["historical_profile"] == provider
    )
    return run_and_publish(
        definition, kind="scalar", cases=cases, schedule=schedule, output=output
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=CONFIGURATIONS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cases", type=Path, default=ROOT.parent / "authoritative/cases.json"
    )
    parser.add_argument(
        "--schedule", type=Path, default=ROOT.parent / "authoritative/schedule.json"
    )
    args = parser.parse_args(argv)
    try:
        result = execute(
            provider=args.provider,
            cases=args.cases,
            schedule=args.schedule,
            output=args.output,
        )
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"Scalar qualification failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
