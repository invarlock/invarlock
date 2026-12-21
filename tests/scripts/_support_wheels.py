"""Synthetic wheel archives and records."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import zipfile
from pathlib import Path


def _record(files: dict[str, bytes], dist: str) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    for name, data in sorted(files.items()):
        if name != dist + "/RECORD":
            digest = (
                base64.urlsafe_b64encode(hashlib.sha256(data).digest())
                .decode()
                .rstrip("=")
            )
            writer.writerow([name, "sha256=" + digest, str(len(data))])
    writer.writerow([dist + "/RECORD", "", ""])
    return stream.getvalue().encode()


def _wheel(path: Path, name: str, version: str) -> dict[str, bytes]:
    dist = f"{name}-{version}.dist-info"
    files = {
        name + "/__init__.py": b"VALUE = 1\n",
        dist
        + "/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n".encode(),
        dist
        + "/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        dist + "/top_level.txt": (name + "\n").encode(),
    }
    files[dist + "/RECORD"] = _record(files, dist)
    _archive(path, files)
    return files


def _archive(path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
