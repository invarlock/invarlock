"""Bind the temporary Pillow profile to exact build inputs and output wheels."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

if __package__:
    from . import build_restricted_pillow_wheel as builder
    from .installed_audit_binding import _read, _require, _sha, parse_locked_pins
else:
    import build_restricted_pillow_wheel as builder
    from installed_audit_binding import _read, _require, _sha, parse_locked_pins

PACKAGE = "pillow"
SOURCE_LOCK = "requirements/workflows/pillow-upstream-wheel.txt"
WHEEL_DIRECTORY = "runtime/wheels"
REMEDIATED_ADVISORIES = frozenset({"GHSA-rr9w-vmjp-9cg9"})


def _wheels() -> dict[str, str]:
    return {
        f"pillow-{builder.VERSION}-{tag}.whl": item["derived_sha256"]
        for tag, item in builder.catalog().items()
    }


def validate_uv(package: dict) -> None:
    """Alternative registry identities must never disappear from the inventory."""
    source = package.get("source", {})
    if package["version"] != builder.VERSION:
        _require(
            "+" not in package["version"]
            and source == {"registry": "https://pypi.org/simple"},
            "unsupported Pillow version or source",
        )
        return
    paths = package.get("wheels")
    expected = _wheels()
    _require(
        source == {"registry": WHEEL_DIRECTORY}
        and "sdist" not in package
        and isinstance(paths, list)
        and len(paths) == len(expected)
        and all(isinstance(item, dict) and set(item) == {"path"} for item in paths)
        and {item["path"] for item in paths} == set(expected),
        "uv Pillow lock differs from approved wheel set",
    )


def verify_profile(root: Path, sources: set[str]) -> dict:
    """Check the full set once per inventory, including the second post-scan read."""
    _require(
        sources
        == {
            "uv.lock",
            *(f"requirements/workflows/{name}" for name in builder.RUNTIME_LOCKS),
        },
        "incomplete or unexpected restricted Pillow inventory",
    )
    source = parse_locked_pins(_read(root / SOURCE_LOCK))
    inputs = {entry["sha256"] for entry in builder.catalog().values()}
    _require(
        source == {PACKAGE: (builder.UPSTREAM, inputs)},
        "unexpected Pillow build input",
    )
    for relative in sources - {"uv.lock"}:
        lock = root / relative
        pins = parse_locked_pins(_read(lock))
        _require(
            pins.get(PACKAGE) == (builder.VERSION, builder.lock_hashes(lock.name)),
            "Pillow lock differs from approved wheel hashes",
        )
    wheels = _wheels()
    for name, digest in wheels.items():
        data = _read(root / WHEEL_DIRECTORY / name)
        _require(_sha(data) == digest, "restricted Pillow wheel digest mismatch")
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = archive.namelist()
            _require(
                "PIL/Image.py" in names
                and any(
                    n.startswith("PIL/_imaging.") and n.endswith(".so") for n in names
                )
                and not any(
                    n.startswith(("PIL/ImageMath", "PIL/_imagingmath")) for n in names
                ),
                "unexpected Pillow decoder or ImageMath payload",
            )
    return {
        "package": PACKAGE,
        "version": builder.VERSION,
        "upstream_version": builder.UPSTREAM,
        "catalog_sha256": builder.CATALOG_SHA256,
        "wheel_count": len(wheels),
        "omitted_modules": ["PIL.ImageMath", "PIL._imagingmath"],
        "remediated_advisories": sorted(REMEDIATED_ADVISORIES),
    }
