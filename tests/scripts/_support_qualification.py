"""Temporary Git sources for archive and authenticated build tests."""

from __future__ import annotations

import subprocess
from pathlib import Path


def create_source_repository(
    tmp_path: Path, *, dockerfile: str | None = None
) -> tuple[Path, str]:
    """Commit a fresh source tree with a runtime Dockerfile only for build tests."""
    files = {"source.txt": "authenticated\n"}
    if dockerfile is not None:
        files["runtime/Dockerfile"] = dockerfile
    return commit_source_tree(tmp_path, files, message="fixture")


def commit_source_tree(
    tmp_path: Path, files: dict[str, str], *, message: str
) -> tuple[Path, str]:
    """Commit just the supplied files in a private repository for this case."""
    repository = tmp_path / "repository"
    repository.mkdir()
    git = ["git", "-C", str(repository)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run([*git, "config", "user.name", "Test"], check=True)

    for name, content in files.items():
        path = repository / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    subprocess.run([*git, "add", "--", *files], check=True)
    subprocess.run([*git, "commit", "-q", "-m", message], check=True)
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    return repository, commit
