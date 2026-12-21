#!/usr/bin/env python3
"""Build the pinned Harness runtime and run its complete InvarLock journey."""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from examples.integrations.evaluator_transaction import launcher  # noqa: E402

run = partial(
    launcher.run,
    stderr_limit=4 * 1024 * 1024,
    label="LM Evaluation Harness launcher command",
)


def main(argv: list[str] | None = None) -> int:
    return launcher.main(launcher.HARNESS, argv, description=__doc__, runner=run)


if __name__ == "__main__":
    raise SystemExit(main())
