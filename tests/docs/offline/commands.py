"""Run explicitly selected documentation examples against the source checkout."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[3]


def block(page: str, marker: str, language: str = "bash") -> str:
    """Refuse missing or ambiguous examples, independently of their page order."""
    matches = [
        token.content.strip()
        for token in MarkdownIt().parse((ROOT / page).read_text(encoding="utf-8"))
        if token.type == "fence" and token.info == language and marker in token.content
    ]
    assert len(matches) == 1, (page, marker, len(matches))
    return matches[0]


def stage(root: Path, *paths: str) -> None:
    for relative in paths:
        source = ROOT / relative
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(
                source,
                target,
                ignore=shutil.ignore_patterns("__pycache__", "references"),
            )
        else:
            shutil.copyfile(source, target)


def invoke(
    root: Path, *commands: str, cwd: Path | None = None, **variables: str
) -> subprocess.CompletedProcess[str]:
    # No inherited credentials, provider configuration or user caches. Keep shell
    # variables and directory changes across the selected steps of one example.
    script = "\n".join(
        [
            'invarlock() { python -m invarlock "$@"; }',
            'invarlock-qualify-evaluator() { python -m invarlock.evaluator_qualification_cli "$@"; }',
            *commands,
        ]
    )
    return subprocess.run(
        ["bash", "-eu", "-o", "pipefail", "-c", script],
        cwd=cwd or root,
        env={
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
            "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT))),
            "PYTHONDONTWRITEBYTECODE": "1",
            "HOME": str(root),
            "TMPDIR": str(root),
            "LANG": "C.UTF-8",
            "HF_HUB_OFFLINE": "1",
            "PIP_NO_INDEX": "1",
            **variables,
        },
        capture_output=True,
        text=True,
        timeout=90,
    )


def run(
    root: Path,
    *commands: str,
    status: int = 0,
    cwd: Path | None = None,
    **variables: str,
) -> str:
    result = invoke(root, *commands, cwd=cwd, **variables)
    assert result.returncode == status, (result.stdout + result.stderr)[-3000:]
    return result.stdout


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())
