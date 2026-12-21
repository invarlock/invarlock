"""Authenticate qualification sources, candidate wheels and the child interpreter."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from scripts import runtime_qualification
from tests.scripts._support_runtime_qualification import (
    ROOT,
    SOURCE_COMMIT,
    _Candidate,
    _command,
    _execute,
    _fake_python,
    _inputs,
    _write_control,
    build_candidate,
)


@pytest.fixture(scope="module")
def candidate(tmp_path_factory: pytest.TempPathFactory) -> _Candidate:
    """Build one read-only candidate for this module, with separate per-test outputs."""
    return build_candidate(tmp_path_factory)


def test_qualification_shares_only_immutable_build_inputs(
    tmp_path: Path, candidate: _Candidate
) -> None:
    workspaces = [tmp_path / name for name in ("first", "second")]
    for workspace in workspaces:
        workspace.mkdir()
    first, second = (_inputs(workspace, candidate) for workspace in workspaces)
    shared = {name for name in first if first[name] == second[name]}
    assert shared == {"source_bundle", "candidate_manifest"}
    assert all(path.stat().st_mode & 0o222 == 0 for path in candidate)


def test_qualification_python_preserves_a_venv_symlink(tmp_path: Path) -> None:
    executable, _log = _fake_python(tmp_path)
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    linked_python = venv / "python"
    linked_python.symlink_to(executable)

    selected = runtime_qualification.qualification_python(linked_python)

    assert selected == str(linked_python.absolute())
    assert Path(selected).is_symlink()


def test_source_bundle_mismatch_fails_before_any_qualification_command(
    tmp_path: Path,
    candidate: _Candidate,
) -> None:
    python, log = _fake_python(tmp_path)
    paths = _inputs(tmp_path, candidate)
    original_digest = (
        "sha256:" + hashlib.sha256(paths["source_bundle"].read_bytes()).hexdigest()
    )
    paths["source_bundle"] = tmp_path / "substitute.tar"
    paths["source_bundle"].write_bytes(b"substituted bundle\n")
    _write_control(tmp_path, paths)

    completed = subprocess.run(
        _command(
            tmp_path,
            mode="readiness",
            python=python,
            paths=paths,
            source_bundle_digest=original_digest,
        ),
        cwd=ROOT,
        env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 2
    failure = json.loads(completed.stderr)
    assert failure["stage"] == "configuration"
    assert "source bundle does not match" in failure["errors"][0]
    assert not log.exists()


def test_source_bundle_and_runtime_image_must_identify_the_declared_commit(
    tmp_path: Path,
    candidate: _Candidate,
) -> None:
    paths = _inputs(tmp_path, candidate)
    bundle_digest = (
        "sha256:" + hashlib.sha256(paths["source_bundle"].read_bytes()).hexdigest()
    )
    with pytest.raises(
        runtime_qualification.QualificationError,
        match="source reference does not identify",
    ):
        runtime_qualification._authenticate_source_bundle(  # noqa: SLF001
            paths["source_bundle"],
            declared_digest=bundle_digest,
            source_commit="a" * 40,
            root=ROOT,
        )

    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()
    completed, _paths, _log = _execute(
        runtime_root,
        candidate,
        mode="readiness",
        runtime_source_commit="a" * 40,
    )
    assert completed.returncode == 2
    failure = json.loads(completed.stderr)
    assert failure["stage"] == "runtime_source"
    assert "does not match frozen source" in failure["errors"][0]


@pytest.mark.parametrize(
    "relative",
    ["scripts/runtime_qualification.py", "scripts/qualification_source.py"],
)
def test_live_qualification_code_must_match_authenticated_source(
    tmp_path: Path,
    relative: str,
) -> None:
    repository = tmp_path / "repository"
    scripts = repository / "scripts"
    scripts.mkdir(parents=True)
    for name in ("runtime_qualification.py", "qualification_source.py"):
        scripts.joinpath(name).write_text(
            f'IDENTITY = "{name}:frozen"\n', encoding="utf-8"
        )
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    subprocess.run(
        ["git", "-C", str(repository), "config", "user.email", "test@example.invalid"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repository), "config", "user.name", "Test"],
        check=True,
    )
    subprocess.run(["git", "-C", str(repository), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(repository), "commit", "-q", "-m", "frozen"],
        check=True,
    )
    source_commit = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    bundle = tmp_path / "source.tar"
    subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "archive",
            "--format=tar",
            f"--output={bundle}",
            source_commit,
        ],
        check=True,
    )
    digest = "sha256:" + hashlib.sha256(bundle.read_bytes()).hexdigest()
    repository.joinpath(relative).write_text(
        'IDENTITY = "live-mutation"\n', encoding="utf-8"
    )

    with pytest.raises(
        runtime_qualification.QualificationError,
        match=rf"live qualification file {re.escape(relative)} does not match",
    ):
        runtime_qualification._authenticate_source_bundle(  # noqa: SLF001
            bundle,
            declared_digest=digest,
            source_commit=source_commit,
            root=repository,
        )


def test_source_bundle_pax_comment_cannot_forge_git_commit_bytes(
    tmp_path: Path,
    candidate: _Candidate,
) -> None:
    committed = runtime_qualification._source_archive_files(  # noqa: SLF001
        candidate.source.read_bytes(), source_commit=SOURCE_COMMIT
    )
    relative = sorted(committed)[0]
    committed[relative] += b"\nforged\n"
    source_bundle = tmp_path / "forged-source.tar"
    with tarfile.open(
        source_bundle,
        mode="w",
        format=tarfile.PAX_FORMAT,
        pax_headers={"comment": SOURCE_COMMIT},
    ) as archive:
        for name, payload in sorted(committed.items()):
            member = tarfile.TarInfo(name)
            member.mode = 0o644
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    digest = "sha256:" + hashlib.sha256(source_bundle.read_bytes()).hexdigest()

    with pytest.raises(
        runtime_qualification.QualificationError,
        match="do not match the selected Git commit",
    ):
        runtime_qualification._authenticate_source_bundle(  # noqa: SLF001
            source_bundle,
            declared_digest=digest,
            source_commit=SOURCE_COMMIT,
            root=ROOT,
        )


def test_git_replace_ref_cannot_change_authenticated_commit_bytes(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    probe = repository / "src" / "invarlock" / "probe.py"
    probe.parent.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    subprocess.run(
        ["git", "-C", str(repository), "config", "user.email", "test@example.invalid"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repository), "config", "user.name", "Test"],
        check=True,
    )
    probe.write_text('VALUE = "clean"\n', encoding="utf-8")
    subprocess.run(["git", "-C", str(repository), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(repository), "commit", "-q", "-m", "clean"],
        check=True,
    )
    clean = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    probe.write_text('VALUE = "malicious"\n', encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(repository), "commit", "-qam", "malicious"], check=True
    )
    malicious = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    subprocess.run(
        ["git", "-C", str(repository), "replace", clean, malicious], check=True
    )
    source_bundle = tmp_path / "clean.tar"
    subprocess.run(
        [
            "git",
            "--no-replace-objects",
            "-C",
            str(repository),
            "archive",
            "--format=tar",
            f"--output={source_bundle}",
            clean,
        ],
        check=True,
    )
    digest = "sha256:" + hashlib.sha256(source_bundle.read_bytes()).hexdigest()

    committed = runtime_qualification._authenticated_execution_sources(  # noqa: SLF001
        source_bundle,
        declared_digest=digest,
        source_commit=clean,
        root=repository,
    )

    assert committed["src/invarlock/probe.py"] == b'VALUE = "clean"\n'


def test_child_environment_drops_caller_path_shadow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "source-tree"
    root.joinpath("src", "invarlock").mkdir(parents=True)
    shadow_bin = tmp_path / "shadow-bin"
    shadow_bin.mkdir()
    monkeypatch.setenv("PATH", f"{shadow_bin}{os.pathsep}{os.defpath}")
    working = tmp_path / "work"
    working.mkdir()
    candidate_site = tmp_path / "candidate-site"
    candidate_site.mkdir()
    context = runtime_qualification.ExecutionContext(
        source_root=root,
        working_directory=working,
        child_path=os.defpath.split(os.pathsep)[0],
        candidate_site=candidate_site,
        candidate_manifest_sha256="sha256:" + "1" * 64,
        candidate_wheels=(
            runtime_qualification.CandidateWheelIdentity(
                distribution="invarlock",
                version="0.12.1",
                filename="invarlock.whl",
                sha256="sha256:" + "2" * 64,
            ),
        ),
        python_identity=runtime_qualification._python_identity(  # noqa: SLF001
            sys.executable
        ),
    )
    environment = runtime_qualification._child_environment(context)  # noqa: SLF001

    assert environment["PATH"] == context.child_path
    assert "PYTHONPATH" not in environment
    assert environment["INVARLOCK_QUALIFICATION_CANDIDATE_SITE"] == str(candidate_site)


def test_child_execution_uses_candidate_invarlock_not_snapshot_or_cwd(
    tmp_path: Path,
) -> None:
    root = tmp_path / "source-tree"
    authenticated = root / "src" / "invarlock"
    working = tmp_path / "work"
    shadow = working / "invarlock"
    authenticated.mkdir(parents=True)
    shadow.mkdir(parents=True)
    authenticated.joinpath("__init__.py").write_text("", encoding="utf-8")
    authenticated.joinpath("__main__.py").write_text(
        'print("snapshot")\n', encoding="utf-8"
    )
    shadow.joinpath("__init__.py").write_text("", encoding="utf-8")
    shadow.joinpath("__main__.py").write_text('print("shadowed")\n', encoding="utf-8")
    candidate_site = tmp_path / "candidate-site"
    candidate_package = candidate_site / "invarlock"
    candidate_package.mkdir(parents=True)
    candidate_package.joinpath("__init__.py").write_text("", encoding="utf-8")
    context = runtime_qualification.ExecutionContext(
        source_root=root,
        working_directory=working,
        child_path=os.defpath.split(os.pathsep)[0],
        candidate_site=candidate_site,
        candidate_manifest_sha256="sha256:" + "1" * 64,
        candidate_wheels=(
            runtime_qualification.CandidateWheelIdentity(
                distribution="invarlock",
                version="0.12.1",
                filename="invarlock.whl",
                sha256="sha256:" + "2" * 64,
            ),
        ),
        python_identity=runtime_qualification._python_identity(  # noqa: SLF001
            sys.executable
        ),
    )
    completed = runtime_qualification._run(  # noqa: SLF001
        [
            sys.executable,
            "-c",
            "import invarlock; print(invarlock.__file__)",
        ],
        context=context,
        stage="test",
    )

    imported = Path(completed.stdout.strip()).resolve()
    assert imported.is_relative_to(candidate_site)
    assert completed.args[1:4] == ["-I", "-S", "-c"]


def test_isolated_bootstrap_does_not_execute_site_hooks(tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(venv)],
        check=True,
        capture_output=True,
        text=True,
    )
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site_packages = (
        venv / "Lib" / "site-packages"
        if os.name == "nt"
        else venv / "lib" / version / "site-packages"
    )
    site_packages.mkdir(parents=True, exist_ok=True)
    sentinel = tmp_path / "site-hook-ran"
    payload = f"from pathlib import Path; Path({str(sentinel)!r}).write_text('ran')\n"
    site_packages.joinpath("sitecustomize.py").write_text(payload, encoding="utf-8")
    site_packages.joinpath("malicious.py").write_text(payload, encoding="utf-8")
    site_packages.joinpath("malicious.pth").write_text(
        "import malicious\n", encoding="utf-8"
    )
    candidate_site = tmp_path / "candidate-site"
    package = candidate_site / "invarlock"
    package.mkdir(parents=True)
    package.joinpath("__init__.py").write_text("", encoding="utf-8")
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    context = runtime_qualification.ExecutionContext(
        source_root=tmp_path,
        working_directory=tmp_path,
        child_path=os.defpath.split(os.pathsep)[0],
        candidate_site=candidate_site,
        candidate_manifest_sha256="sha256:" + "1" * 64,
        candidate_wheels=(
            runtime_qualification.CandidateWheelIdentity(
                distribution="invarlock",
                version="0.12.1",
                filename="invarlock.whl",
                sha256="sha256:" + "2" * 64,
            ),
        ),
        python_identity=runtime_qualification._python_identity(  # noqa: SLF001
            str(python)
        ),
    )

    completed = runtime_qualification._run(  # noqa: SLF001
        [str(python), "-c", "import invarlock; print(invarlock.__file__)"],
        context=context,
        stage="test",
    )

    assert completed.returncode == 0, completed.stderr
    assert Path(completed.stdout.strip()).resolve().is_relative_to(candidate_site)
    assert not sentinel.exists()


def test_candidate_wheel_digest_mismatch_fails_before_extraction(
    tmp_path: Path,
    candidate: _Candidate,
) -> None:
    source_bundle = candidate.source
    wheel = shutil.copyfile(candidate.wheel, tmp_path / candidate.wheel.name)
    candidate_site = tmp_path / "candidate-site"
    candidate_site.mkdir()
    archived = runtime_qualification._source_archive_files(  # noqa: SLF001
        source_bundle.read_bytes(),
        source_commit=SOURCE_COMMIT,
    )

    with pytest.raises(
        runtime_qualification.QualificationError,
        match="digest does not match manifest",
    ):
        runtime_qualification._capture_candidate_wheel(  # noqa: SLF001
            runtime_qualification.CandidateWheelSpec(
                path=wheel,
                sha256="sha256:" + "0" * 64,
            ),
            archived=archived,
            candidate_site=candidate_site,
        )

    assert not any(candidate_site.iterdir())


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            '{"format_version":"invarlock/qualification-candidate-wheels-v1",'
            '"format_version":"invarlock/qualification-candidate-wheels-v1",'
            '"wheels":[]}',
            "strict JSON",
        ),
        ('{"format_version":NaN,"wheels":[]}', "strict JSON"),
        ("[]", "JSON object"),
        ("{}", "contract is invalid"),
        (
            '{"format_version":"invarlock/qualification-candidate-wheels-v1",'
            '"wheels":[]}',
            "inventory is invalid",
        ),
        (
            '{"format_version":"invarlock/qualification-candidate-wheels-v1",'
            '"wheels":[{}]}',
            "entry is invalid",
        ),
        (
            '{"format_version":"invarlock/qualification-candidate-wheels-v1",'
            '"wheels":[{"path":null,"sha256":"sha256:' + "0" * 64 + '"}]}',
            "path is invalid",
        ),
        (
            '{"format_version":"invarlock/qualification-candidate-wheels-v1",'
            '"wheels":[{"path":"missing.whl","sha256":"sha256:' + "0" * 64 + '"}]}',
            "wheel is unavailable",
        ),
    ],
)
def test_candidate_wheel_manifest_rejects_malformed_or_incomplete_input(
    tmp_path: Path,
    payload: str,
    message: str,
) -> None:
    manifest = tmp_path / "candidate-wheels.json"
    manifest.write_text(payload, encoding="utf-8")

    with pytest.raises(runtime_qualification.QualificationError, match=message):
        runtime_qualification._candidate_wheel_specs(manifest)  # noqa: SLF001


def test_candidate_wheel_source_substitution_fails_with_matching_digest(
    tmp_path: Path,
    candidate: _Candidate,
) -> None:
    source_bundle = candidate.source
    wheel = shutil.copyfile(candidate.wheel, tmp_path / candidate.wheel.name)
    substituted = tmp_path / "substituted.whl"
    with (
        zipfile.ZipFile(wheel) as source,
        zipfile.ZipFile(substituted, "w", compression=zipfile.ZIP_DEFLATED) as target,
    ):
        for member in source.infolist():
            payload = source.read(member)
            if member.filename == "invarlock/__init__.py":
                payload += b"\nTAMPERED = True\n"
            target.writestr(member, payload)
    archived = runtime_qualification._source_archive_files(  # noqa: SLF001
        source_bundle.read_bytes(),
        source_commit=SOURCE_COMMIT,
    )
    candidate_site = tmp_path / "candidate-site"
    candidate_site.mkdir()

    with pytest.raises(
        runtime_qualification.QualificationError,
        match="sources do not match authenticated source",
    ):
        runtime_qualification._capture_candidate_wheel(  # noqa: SLF001
            runtime_qualification.CandidateWheelSpec(
                path=substituted,
                sha256="sha256:" + hashlib.sha256(substituted.read_bytes()).hexdigest(),
            ),
            archived=archived,
            candidate_site=candidate_site,
        )


def test_candidate_wheel_change_during_capture_fails_closed(
    tmp_path: Path,
    candidate: _Candidate,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_bundle = candidate.source
    wheel = shutil.copyfile(candidate.wheel, tmp_path / candidate.wheel.name)
    archived = runtime_qualification._source_archive_files(  # noqa: SLF001
        source_bundle.read_bytes(),
        source_commit=SOURCE_COMMIT,
    )
    candidate_site = tmp_path / "candidate-site"
    candidate_site.mkdir()
    real_write = runtime_qualification._write_candidate_member  # noqa: SLF001
    changed = False

    def write_then_change(destination: Path, payload: bytes) -> None:
        nonlocal changed
        real_write(destination, payload)
        if not changed:
            with wheel.open("ab") as handle:
                handle.write(b"changed")
            changed = True

    monkeypatch.setattr(
        runtime_qualification,
        "_write_candidate_member",
        write_then_change,
    )

    with pytest.raises(
        runtime_qualification.QualificationError,
        match="changed while captured",
    ):
        runtime_qualification._capture_candidate_wheel(  # noqa: SLF001
            runtime_qualification.CandidateWheelSpec(
                path=wheel,
                sha256="sha256:" + hashlib.sha256(wheel.read_bytes()).hexdigest(),
            ),
            archived=archived,
            candidate_site=candidate_site,
        )


def test_python_identity_rejects_executable_mutation(tmp_path: Path) -> None:
    executable = tmp_path / "python"
    shutil.copy2(sys.executable, executable)
    executable.chmod(0o700)
    identity = runtime_qualification._python_identity(str(executable))  # noqa: SLF001
    with executable.open("ab") as handle:
        handle.write(b"changed")

    with pytest.raises(
        runtime_qualification.QualificationError,
        match="changed after binding",
    ):
        runtime_qualification._assert_python_identity(  # noqa: SLF001
            identity,
            stage="test",
        )
