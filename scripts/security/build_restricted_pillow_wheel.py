"""Build the temporary decoding-only Pillow profile tracked in issue #469."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import sysconfig
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from .build_cache_free_lm_eval_wheel import (
        DerivationError,
        build_derived_wheel,
        patch_metadata,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_cache_free_lm_eval_wheel import (
        DerivationError,
        build_derived_wheel,
        patch_metadata,
    )

UPSTREAM = "13.0.0"
VERSION = "13.0.0+invarlock.1"
CATALOG = Path(__file__).with_name("pillow_wheels.json")
CATALOG_SHA256 = "f70f40a608b650b5fdddbb616b5675e8ce2cb532162d03b3045eb6fd015719ff"


def _omit(names: set[str]) -> set[str]:
    extension = {n for n in names if re.fullmatch(r"PIL/_imagingmath\.[\w-]+\.so", n)}
    expected = {"PIL/ImageMath.py", "PIL/_imagingmath.pyi"} | extension
    actual = {n for n in names if n.startswith(("PIL/ImageMath", "PIL/_imagingmath"))}
    if len(extension) != 1 or expected != actual:
        raise DerivationError("unexpected ImageMath files in upstream wheel")
    return actual


def _replace(data: bytes, old: bytes, new: bytes) -> bytes:
    if data.count(old) != 1:
        raise DerivationError("unexpected Pillow version declaration")
    return data.replace(old, new)


def build(source: Path, output: Path, digest: str) -> Path:
    """Keep native decoders byte-identical and check the exact upstream ABI."""
    info = f"pillow-{UPSTREAM}.dist-info"
    return build_derived_wheel(
        source,
        output,
        upstream_sha256=digest,
        upstream_dist_info=info,
        derived_dist_info=f"pillow-{VERSION}.dist-info",
        derived_wheel_name=source.name.replace(f"-{UPSTREAM}-", f"-{VERSION}-"),
        compression=zipfile.ZIP_STORED,
        omit=_omit,
        patches={
            f"{info}/METADATA": lambda data: patch_metadata(
                data, UPSTREAM, VERSION, ()
            ),
            "PIL/_version.py": lambda data: _replace(
                data,
                f'__version__ = "{UPSTREAM}"'.encode(),
                f'__version__ = "{VERSION}"'.encode(),
            ),
            "PIL/Image.py": lambda data: _replace(
                data,
                b'if __version__ != getattr(core, "PILLOW_VERSION", None):',
                f'if __version__ != "{VERSION}" or getattr(core, "PILLOW_VERSION", None) != "{UPSTREAM}":'.encode(),
            ),
        },
    )


def catalog() -> dict[str, dict[str, str]]:
    data = CATALOG.read_bytes()
    if hashlib.sha256(data).hexdigest() != CATALOG_SHA256:
        raise DerivationError("Pillow build catalog changed")
    return json.loads(data)


# uv compiles for one Linux target. Consumers also smoke-test the optional
# dependency set on macOS. Bind each lock to the full supported ABI set.
RUNTIME_LOCKS = (
    "ci-hf-py312.txt",
    "ci-hf-py313.txt",
    "release-options-py312.txt",
    "release-options-py313.txt",
    "multimodal-runtime-py312.txt",
    "openai-evals-runtime-py312.txt",
    "openai-evals-runtime-py312-cu129.txt",
)


def lock_hashes(name: str) -> set[str]:
    if name not in RUNTIME_LOCKS:
        raise DerivationError("unrecognized restricted Pillow lock")
    abi = "cp313" if "py313" in name else "cp312"
    return {
        item["derived_sha256"]
        for tag, item in catalog().items()
        if tag.startswith(f"{abi}-{abi}-")
    }


def bind_locks(directory: Path) -> None:
    """Expand the resolver's native selection only after the verified build."""
    pin = f"pillow=={VERSION}"
    pattern = re.compile(r"^pillow==[^\n]+(?:\n    --hash=[^\n]+)*$", re.MULTILINE)
    for name in RUNTIME_LOCKS:
        path = directory / name
        data = path.read_text(encoding="utf-8")
        matches = pattern.findall(data)
        if len(matches) != 1:
            raise DerivationError("missing or duplicate Pillow pin")
        allowed = lock_hashes(name)
        # With --no-deps uv may emit a bare local pin. Supply the same
        # authenticated digests as the equivalent transitive locks.
        fields = matches[0].split(" \\\n    ")
        if (
            fields[0] != pin
            or not allowed
            or any(
                field not in {f"--hash=sha256:{h}" for h in allowed}
                for field in fields[1:]
            )
        ):
            raise DerivationError("unrecognized Pillow version or hash")
        expanded = " \\\n    ".join(
            [pin, *(f"--hash=sha256:{h}" for h in sorted(allowed))]
        )
        path.write_text(
            pattern.sub(lambda _, block=expanded: block, data), encoding="utf-8"
        )


def _native_tag() -> str:
    abi = f"cp{sys.version_info.major}{sys.version_info.minor}"
    suffix = "t" if sysconfig.get_config_var("Py_GIL_DISABLED") else ""
    machine = platform.machine()
    if sys.platform == "darwin":
        major = "10_15" if sys.version_info >= (3, 14) else "10_13"
        target = (
            "macosx_11_0_arm64" if machine == "arm64" else f"macosx_{major}_{machine}"
        )
    elif sys.platform == "linux":
        if "musl" in str(sysconfig.get_config_var("HOST_GNU_TYPE")):
            target = f"musllinux_1_2_{machine}"
        else:
            target = f"manylinux_2_27_{machine}.manylinux_2_28_{machine}"
    else:
        raise DerivationError("Pillow profile requires a supported Linux or macOS host")
    return f"{abi}-{abi}{suffix}-{target}"


def _publish(staged: Path, destination: Path, digest: str) -> None:
    if hashlib.sha256(staged.read_bytes()).hexdigest() != digest:
        raise DerivationError("Pillow wheel SHA-256 mismatch")
    try:
        os.link(staged, destination)
    except FileExistsError:
        if (
            destination.is_symlink()
            or not destination.is_file()
            or hashlib.sha256(destination.read_bytes()).hexdigest() != digest
        ):
            raise DerivationError(
                "existing Pillow wheel differs from approved bytes"
            ) from None


def bootstrap(directory: Path, tag: str) -> Path:
    entry = catalog().get(tag)
    if entry is None:
        raise DerivationError("unsupported Pillow interpreter or platform")
    cache = directory / ".upstream"
    if directory.is_symlink() or cache.is_symlink():
        raise DerivationError("Pillow wheel directories must not be links")
    cache.mkdir(parents=True, exist_ok=True)
    source = cache / f"pillow-{UPSTREAM}-{tag}.whl"
    if source.is_symlink() or (source.exists() and not source.is_file()):
        raise DerivationError("invalid Pillow wheel cache entry")
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        work = Path(temp)
        if not source.exists():
            with urllib.request.urlopen(entry["url"], timeout=60) as response:
                staged = work / source.name
                staged.write_bytes(response.read(16 * 1024 * 1024))
            _publish(staged, source, entry["sha256"])
        wheel = build(source, work, entry["sha256"])
        result = directory / wheel.name
        _publish(wheel, result, entry["derived_sha256"])
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, default=Path("runtime/wheels"))
    parser.add_argument(
        "--all",
        action="store_true",
        help="Prepare every supported wheel for lock generation and audit",
    )
    parser.add_argument(
        "--bind-locks",
        type=Path,
        help="Bind compiled workflow locks to all approved native hashes",
    )
    args = parser.parse_args()
    if args.bind_locks is not None:
        bind_locks(args.bind_locks)
        return
    tags = list(catalog()) if args.all else [_native_tag()]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path in pool.map(lambda tag: bootstrap(args.output_directory, tag), tags):
            print(path.name)


if __name__ == "__main__":
    main()
