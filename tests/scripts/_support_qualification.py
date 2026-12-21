"""Temporary Git sources for archive and authenticated build tests."""

from __future__ import annotations

import subprocess
from pathlib import Path


def create_source_repository(
    tmp_path: Path, *, dockerfile: str | None = None
) -> tuple[Path, str]:
    """Commit a fresh source tree with a runtime Dockerfile only for build tests."""
    repository = tmp_path / "repository"
    repository.mkdir()
    git = ["git", "-C", str(repository)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run([*git, "config", "user.name", "Test"], check=True)

    files = {"source.txt": "authenticated\n"}
    if dockerfile is not None:
        (repository / "runtime").mkdir()
        files["runtime/Dockerfile"] = dockerfile
    for name, content in files.items():
        (repository / name).write_text(content, encoding="utf-8")

    subprocess.run([*git, "add", "--", *files], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "fixture"], check=True)
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    return repository, commit
