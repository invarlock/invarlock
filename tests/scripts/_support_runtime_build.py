"""Build authenticated source archives and invoke the runtime builder."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from tests.scripts._support_qualification import create_source_repository

ROOT = Path(__file__).resolve().parents[2]
BUILD_SCRIPT = ROOT / "scripts" / "authenticated_runtime_build.py"
SOURCE_SCRIPT = ROOT / "scripts" / "qualification_source.py"


def _repository(tmp_path: Path) -> tuple[Path, str]:
    return create_source_repository(
        tmp_path,
        dockerfile=(
            "FROM scratch\nARG INVARLOCK_SOURCE_COMMIT\n"
            "ARG INVARLOCK_SOURCE_BUNDLE_SHA256\n"
            "COPY source.txt /source.txt\n"
            'LABEL org.opencontainers.image.revision="${INVARLOCK_SOURCE_COMMIT}" \\\n'
            '  dev.invarlock.source-bundle-sha256="${INVARLOCK_SOURCE_BUNDLE_SHA256}"\n'
        ),
    )


def _bundle(
    tmp_path: Path, repository: Path, commit: str, name: str
) -> tuple[Path, str]:
    bundle = tmp_path / name
    completed = subprocess.run(
        [
            sys.executable,
            str(SOURCE_SCRIPT),
            "create",
            "--repository",
            str(repository),
            "--commit",
            commit,
            "--output",
            str(bundle),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return bundle, json.loads(completed.stdout)["source_bundle_sha256"]


def _fake_engine(tmp_path: Path, name: str = "fake-container-engine") -> Path:
    engine = tmp_path / name
    engine.write_bytes(Path(__file__).with_name("_container_engine.py").read_bytes())
    engine.chmod(0o700)
    return engine


def _command(
    *,
    repository: Path,
    commit: str,
    bundle: Path,
    digest: str,
    engine: Path,
) -> list[str]:
    return [
        sys.executable,
        str(BUILD_SCRIPT),
        "--repository",
        str(repository),
        "--source-commit",
        commit,
        "--source-bundle",
        str(bundle),
        "--source-bundle-sha256",
        digest,
        "--container-engine",
        str(engine),
        "--dockerfile",
        "runtime/Dockerfile",
        "--image",
        "candidate:local",
        "--build-arg",
        "SOURCE_DATE_EPOCH=1",
    ]


def _environment(tmp_path: Path, *, commit: str, digest: str) -> dict[str, str]:
    return {
        **os.environ,
        "FAKE_SOURCE_COMMIT": commit,
        "FAKE_SOURCE_DIGEST": digest,
        "FAKE_CONTEXT": str(tmp_path / "context.tar"),
        "FAKE_ARGUMENTS": str(tmp_path / "arguments.json"),
        "FAKE_CALLS": str(tmp_path / "container-engine-calls.jsonl"),
        "FAKE_IMAGE_ID": "sha256:" + "c" * 64,
    }


@dataclass(frozen=True)
class BuildHarness:
    root: Path
    repository: Path
    commit: str
    bundle: Path
    digest: str
    engine: Path

    @classmethod
    def create(cls, tmp_path: Path) -> BuildHarness:
        repository, commit = _repository(tmp_path)
        bundle, digest = _bundle(tmp_path, repository, commit, "source.tar")
        return cls(tmp_path, repository, commit, bundle, digest, _fake_engine(tmp_path))

    def command(
        self,
        *,
        commit: str | None = None,
        bundle: Path | None = None,
        digest: str | None = None,
    ) -> list[str]:
        return _command(
            repository=self.repository,
            commit=commit or self.commit,
            bundle=bundle or self.bundle,
            digest=digest or self.digest,
            engine=self.engine,
        )

    def environment(
        self,
        *,
        commit: str | None = None,
        digest: str | None = None,
        overrides: dict[str, str] | None = None,
    ) -> dict[str, str]:
        environment = _environment(
            self.root,
            commit=commit or self.commit,
            digest=digest or self.digest,
        )
        environment.update(overrides or {})
        return environment

    def run(
        self,
        command: list[str] | None = None,
        *,
        environment: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command or self.command(),
            check=False,
            capture_output=True,
            text=True,
            env=environment or self.environment(),
        )
