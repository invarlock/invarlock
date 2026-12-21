"""Stage a fresh SDK capture and publish it only after independent qualification."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

import matrix

from invarlock.filesystem import publish_directory_no_replace


def run_and_publish(
    definition: dict[str, Any],
    *,
    kind: Literal["batch", "inspect", "scalar"],
    cases: Path,
    schedule: Path,
    output: Path,
) -> dict[str, Any]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(matrix.ROOT)
    environment["UV_PYTHON"] = sys.executable
    environment["UV_ISOLATED"] = "1"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{kind}-qualification-", dir=output.parent
    ) as temporary:
        artifacts = Path(temporary)
        profile_path = matrix.write_profile(definition, artifacts=artifacts)
        artifact = profile_path.parent
        captured_cases = artifact / "cases.json"
        captured_schedule = artifact / "schedule.json"
        shutil.copyfile(cases, captured_cases)
        shutil.copyfile(schedule, captured_schedule)
        subprocess.run(
            matrix.runner_command(
                definition,
                profile_path,
                cases=captured_cases,
                schedule=captured_schedule,
            ),
            check=True,
            env=environment,
        )
        result = matrix.qualify(
            definition, artifacts=artifacts, schedule=captured_schedule
        ).as_dict()
        (artifact / "qualification-result.json").write_bytes(
            matrix.canonical_json_bytes(result)
        )
        publish_directory_no_replace(artifact, output)
    return result
