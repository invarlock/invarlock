"""Build wheel and source archive fixtures, including malformed members."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import tarfile
import zipfile
from pathlib import Path


def _record(files: dict[str, bytes]) -> bytes:
    record_name = "example-1.0.dist-info/RECORD"
    rows: list[list[str]] = []
    for name, payload in sorted(files.items()):
        if name == record_name:
            rows.append([name, "", ""])
            continue
        digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode()
        rows.append([name, f"sha256={digest.rstrip('=')}", str(len(payload))])
    output = io.StringIO()
    csv.writer(output, lineterminator="\n").writerows(rows)
    return output.getvalue().encode()


def _write_wheel(
    path: Path,
    *,
    extra_files: dict[str, bytes] | None = None,
    directories: tuple[str, ...] = (),
) -> dict[str, bytes]:
    files = {
        "example/__init__.py": b"VALUE = 1\n",
        "example-1.0.dist-info/METADATA": (
            b"Metadata-Version: 2.1\nName: example\nVersion: 1.0\n\n"
        ),
        "example-1.0.dist-info/WHEEL": b"Wheel-Version: 1.0\n",
        "example-1.0.dist-info/RECORD": b"",
    }
    files.update(extra_files or {})
    files["example-1.0.dist-info/RECORD"] = _record(files)
    with zipfile.ZipFile(path, "w") as archive:
        for directory in directories:
            archive.writestr(directory.rstrip("/") + "/", b"")
        for name, payload in files.items():
            archive.writestr(name, payload)
    return files


def _tar_info(
    name: str, payload: bytes | None = None
) -> tuple[tarfile.TarInfo, bytes | None]:
    member = tarfile.TarInfo(name)
    if payload is None:
        member.type = tarfile.DIRTYPE
        member.mode = 0o755
    else:
        member.size = len(payload)
        member.mode = 0o644
    return member, payload


def _symlink_tar_info(name: str) -> tuple[tarfile.TarInfo, None]:
    member = tarfile.TarInfo(name)
    member.type = tarfile.SYMTYPE
    member.linkname = "target"
    return member, None


def _write_sdist(
    path: Path, entries: list[tuple[tarfile.TarInfo, bytes | None]]
) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for member, payload in entries:
            archive.addfile(
                member, io.BytesIO(payload) if payload is not None else None
            )


def _minimal_sdist_entries(
    *, package_payload: bytes | None = None
) -> list[tuple[tarfile.TarInfo, bytes | None]]:
    root = "example-1.0"
    entries = [
        _tar_info(root),
        _tar_info(f"{root}/src"),
        _tar_info(f"{root}/src/example"),
        _tar_info(f"{root}/src/example.egg-info"),
        _tar_info(
            f"{root}/PKG-INFO",
            b"Metadata-Version: 2.1\nName: example\nVersion: 1.0\n\n",
        ),
        _tar_info(
            f"{root}/pyproject.toml",
            b'[project]\nname = "example"\nversion = "1.0"\n',
        ),
        _tar_info(
            f"{root}/setup.cfg",
            b"[egg_info]\ntag_build =\ntag_date = 0\n",
        ),
    ]
    if package_payload is not None:
        entries.append(_tar_info(f"{root}/src/example/__init__.py", package_payload))
    return entries


def _write_readme_sdist(
    artifact: Path, *, package: bytes, metadata: bytes, pyproject: bytes, readme: Path
) -> None:
    entries = [
        entry
        for entry in _minimal_sdist_entries(package_payload=package)
        if entry[0].name not in {"example-1.0/PKG-INFO", "example-1.0/pyproject.toml"}
    ]
    entries.extend(
        [
            _tar_info("example-1.0/PKG-INFO", metadata),
            _tar_info("example-1.0/pyproject.toml", pyproject),
            _tar_info("example-1.0/packaging"),
            _tar_info(
                "example-1.0/packaging/README.md",
                readme.read_bytes(),
            ),
        ]
    )
    _write_sdist(artifact, entries)
