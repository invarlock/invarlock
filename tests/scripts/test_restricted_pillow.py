"""Check that only authenticated decoding wheels replace stock Pillow."""

from __future__ import annotations

import hashlib
import io
import runpy
import subprocess
import sys
import zipfile
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.security import build_cache_free_lm_eval_wheel as wheel
from scripts.security import build_restricted_pillow_wheel as pillow
from scripts.security import cve_audit as audit
from scripts.security import restricted_pillow_audit as profile


def _source(path: Path) -> str:
    info = "pillow-13.0.0.dist-info"
    files = {
        f"{info}/METADATA": b"Name: pillow\nVersion: 13.0.0\n",
        "PIL/_version.py": b'__version__ = "13.0.0"\n',
        "PIL/Image.py": b'    if __version__ != getattr(core, "PILLOW_VERSION", None):\n',
        "PIL/_imaging.cpython-312-darwin.so": b"retained decoder",
        "PIL/_imagingmath.cpython-312-darwin.so": b"omitted extension",
        "PIL/_imagingmath.pyi": b"omitted declarations",
        "PIL/ImageMath.py": b"omitted module",
        f"{info}/licenses/LICENSE": b"unchanged license",
    }
    record = f"{info}/RECORD"
    files[record] = wheel._record(files, record)
    with zipfile.ZipFile(path, "x") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_build_restricts_only_math_and_preserves_decoder(tmp_path):
    source = tmp_path / "pillow-13.0.0-cp312-cp312-macosx_11_0_arm64.whl"
    digest = _source(source)
    first = pillow.build(source, tmp_path / "first", digest)
    second = pillow.build(source, tmp_path / "second", digest)
    assert first.read_bytes() == second.read_bytes()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    with zipfile.ZipFile(first) as archive:
        wheel.validate_wheel_record(archive)
        assert not any("math" in name.lower() for name in archive.namelist())
        assert archive.read("PIL/_imaging.cpython-312-darwin.so") == b"retained decoder"
        assert b"13.0.0+invarlock.1" in archive.read("PIL/_version.py")
        info = "pillow-13.0.0+invarlock.1.dist-info"
        assert b"Version: 13.0.0+invarlock.1" in archive.read(f"{info}/METADATA")
        assert archive.read(f"{info}/licenses/LICENSE") == b"unchanged license"
    with pytest.raises(ValueError, match="SHA-256"):
        pillow.build(source, tmp_path / "incorrect", "0" * 64)


@pytest.fixture
def restricted(tmp_path, monkeypatch):
    """Exercise the actual wheel and lock code against tiny, offline artifacts."""
    tag = "cp312-cp312-macosx_11_0_arm64"
    source = tmp_path / f"pillow-{pillow.UPSTREAM}-{tag}.whl"
    digest = _source(source)
    url = "https://files.pythonhosted.org/packages/" + source.name
    generated = pillow.build(source, tmp_path / "expected", digest)
    output_digest = hashlib.sha256(generated.read_bytes()).hexdigest()
    item = {"url": url, "sha256": digest, "derived_sha256": output_digest}
    calls = []

    def download(address, timeout):
        assert address == url and timeout == 60
        calls.append(address)
        return io.BytesIO(source.read_bytes())

    monkeypatch.setattr(pillow.urllib.request, "urlopen", download)
    monkeypatch.setattr(pillow, "catalog", lambda: {tag: item})
    monkeypatch.setattr(pillow, "RUNTIME_LOCKS", ("ci-hf-py312.txt",))
    directory = tmp_path / profile.WHEEL_DIRECTORY
    upstream = tmp_path / profile.SOURCE_LOCK
    upstream.parent.mkdir(parents=True)
    upstream.write_text(f"pillow=={pillow.UPSTREAM} --hash=sha256:{digest}\n")
    lock = upstream.parent / pillow.RUNTIME_LOCKS[0]
    lock.write_text(f"pillow=={pillow.VERSION}\n")
    pillow.bind_locks(lock.parent)
    uv = tmp_path / "uv.lock"
    uv.write_text(
        f'[[package]]\nname = "pillow"\nversion = "{pillow.VERSION}"\n'
        f'source = {{registry = "{profile.WHEEL_DIRECTORY}"}}\n'
        f'wheels = [{{path = "{generated.name}"}}]\n'
    )
    return SimpleNamespace(
        root=tmp_path,
        tag=tag,
        directory=directory,
        source=source,
        calls=calls,
        lock=lock,
        upstream=upstream,
        uv=uv,
        item=item,
        generated=generated,
    )


def test_supported_catalog_is_pinned_for_each_runtime(tmp_path, monkeypatch):
    catalog = pillow.catalog()
    assert len(catalog) == 36
    for tag, entry in catalog.items():
        assert entry["url"].startswith("https://files.pythonhosted.org/packages/")
        assert entry["url"].endswith(f"/pillow-{pillow.UPSTREAM}-{tag}.whl")
    repo = Path(__file__).resolve().parents[2]
    for name in pillow.RUNTIME_LOCKS:
        hashes = pillow.lock_hashes(name)
        assert len(hashes) == 6
        pins = profile.parse_locked_pins(
            (repo / "requirements/workflows" / name).read_bytes()
        )
        assert pins["pillow"] == (pillow.VERSION, hashes)
    with pytest.raises(ValueError, match="unrecognized"):
        pillow.lock_hashes("another-lock.txt")
    copy = tmp_path / "changed.json"
    copy.write_bytes(pillow.CATALOG.read_bytes() + b"\n")
    monkeypatch.setattr(pillow, "CATALOG", copy)
    with pytest.raises(ValueError, match="catalog"):
        pillow.catalog()


@pytest.mark.parametrize(
    "host,machine,version,libc,threaded",
    [
        ("darwin", "arm64", 12, "", False),
        ("darwin", "x86_64", 13, "", False),
        ("darwin", "x86_64", 14, "", True),
        ("linux", "x86_64", 13, "gnu", False),
        ("linux", "aarch64", 15, "musl", True),
        ("win32", "AMD64", 12, "", False),
    ],
)
def test_native_selection(host, machine, version, libc, threaded, monkeypatch):
    monkeypatch.setattr(pillow.platform, "machine", lambda: machine)
    monkeypatch.setattr(pillow.sys, "platform", host)
    from collections import namedtuple

    version_info = namedtuple("Version", ["major", "minor"])
    monkeypatch.setattr(pillow.sys, "version_info", version_info(3, version))
    monkeypatch.setattr(
        pillow.sysconfig,
        "get_config_var",
        lambda key: {"HOST_GNU_TYPE": libc, "Py_GIL_DISABLED": threaded}[key],
    )
    if host == "win32":
        with pytest.raises(ValueError, match="Linux or macOS"):
            pillow._native_tag()
    else:
        assert pillow._native_tag() in pillow.catalog()


def test_cli_checks_cached_outputs_and_binds_locks(restricted, monkeypatch):
    f = restricted
    monkeypatch.setattr(pillow, "_native_tag", lambda: f.tag)
    for flags in ([], ["--all"]):
        monkeypatch.setattr(
            sys, "argv", ["build", "--output-directory", str(f.directory), *flags]
        )
        pillow.main()
    assert len(f.calls) == 1
    assert (f.directory / f.generated.name).read_bytes() == f.generated.read_bytes()
    original = f.lock.read_bytes()
    monkeypatch.setattr(sys, "argv", ["build", "--bind-locks", str(f.lock.parent)])
    pillow.main()
    assert f.lock.read_bytes() == original
    f.lock.write_text("pillow==13.0.0\n")
    with pytest.raises(ValueError, match="version or hash"):
        pillow.main()
    f.lock.write_text("other==1\n")
    with pytest.raises(ValueError, match="missing or duplicate"):
        pillow.main()
    with pytest.raises(ValueError, match="unsupported Pillow"):
        pillow.bootstrap(f.directory, "unknown")


@pytest.mark.parametrize(
    "change", ["source", "output", "destination", "cache", "directory", "source-link"]
)
def test_bootstrap_rejects_changes(restricted, change):
    f = restricted
    if change == "source":
        f.item["sha256"] = "0" * 64
    elif change == "output":
        f.item["derived_sha256"] = "0" * 64
    elif change == "directory":
        f.directory.parent.mkdir()
        f.directory.symlink_to(f.generated.parent)
    else:
        f.directory.mkdir(parents=True)
        cache = f.directory / ".upstream"
        if change == "cache":
            cache.symlink_to(f.generated.parent)
        elif change == "source-link":
            cache.mkdir()
            (cache / f.source.name).symlink_to(f.source)
        else:
            (f.directory / f.generated.name).write_bytes(b"incorrect")
    with pytest.raises(ValueError, match="Pillow"):
        pillow.bootstrap(f.directory, f.tag)


def test_upstream_layout_is_exact():
    with pytest.raises(ValueError, match="ImageMath"):
        pillow._omit({"PIL/ImageMath.py"})
    with pytest.raises(ValueError, match="version"):
        pillow._replace(b"xx", b"x", b"y")


@pytest.mark.parametrize("stock", [True, False])
def test_only_verified_profile_remediates_exact_finding(restricted, stock):
    f = restricted
    pillow.bootstrap(f.directory, f.tag)
    if stock:
        (f.lock.parent / "stock.txt").write_bytes(f.upstream.read_bytes())
    components = audit.collect_inventory(f.root)
    assert len(components) == 2
    assert {c.scan_version for c in components} == {pillow.UPSTREAM}
    affected = "GHSA-rr9w-vmjp-9cg9"
    unrelated = "GHSA-4j2p-28q2-5m79"
    raw = [{"id": affected}, {"id": unrelated, "aliases": [affected]}]
    findings = audit.build_findings(
        components,
        {c.key: raw for c in components},
        allowlist={},
        today=date(2026, 12, 26),
    )
    assert len(findings) == 4
    for finding in findings:
        assert finding["raw_finding"] in raw
        if finding["advisory"] == unrelated:
            assert finding["status"] == "unpatched"
        elif finding["version"] == pillow.UPSTREAM:
            assert finding["status"] == (
                "unpatched" if stock else "remediated_build_input"
            )
        else:
            assert finding["status"] == "remediated"
            assert finding["remediation"]["wheel_count"] == 1


@pytest.mark.parametrize(
    "change",
    [
        "hash",
        "second-hash",
        "input",
        "wheel",
        "link",
        "uv-source",
        "uv-path",
        "duplicate",
        "sdist",
        "missing",
        "unrestricted",
        "unrecognized",
        "unversioned",
        "absent-source",
        "module",
    ],
)
def test_audit_rejects_changed_surface(restricted, change, monkeypatch):
    f = restricted
    artifact = pillow.bootstrap(f.directory, f.tag)
    if change == "hash":
        f.lock.write_text(
            f.lock.read_text().replace(f.item["derived_sha256"], "0" * 64)
        )
    elif change == "second-hash":
        f.lock.write_text(
            f.lock.read_text().rstrip() + " --hash=sha256:" + "1" * 64 + "\n"
        )
    elif change == "input":
        f.upstream.write_text(
            f.upstream.read_text().replace(f.item["sha256"], "0" * 64)
        )
    elif change == "wheel":
        artifact.write_bytes(artifact.read_bytes() + b"changed")
    elif change == "link":
        artifact.unlink()
        artifact.symlink_to(f.generated)
    elif change == "uv-source":
        f.uv.write_text(f.uv.read_text().replace("runtime/wheels", "somewhere"))
    elif change == "uv-path":
        f.uv.write_text(f.uv.read_text().replace(f.generated.name, "other.whl"))
    elif change == "duplicate":
        f.uv.write_text(f.uv.read_text() * 2)
    elif change == "sdist":
        f.uv.write_text(f.uv.read_text() + 'sdist = {path = "source.tar.gz"}\n')
    elif change == "missing":
        f.lock.unlink()
    elif change == "unrestricted":
        f.lock.write_text("pillow>=13.0.0\n")
    elif change == "unrecognized":
        f.lock.write_text("pillow==13.0.0+other\n")
    elif change == "unversioned":
        f.uv.write_text(f.uv.read_text().replace(pillow.VERSION, ""))
    elif change == "absent-source":
        monkeypatch.setattr(audit, "discover_requirement_files", lambda root: [f.lock])
    else:
        # Even a matching digest must not authorize a build retaining ImageMath.
        with zipfile.ZipFile(artifact, "a") as archive:
            archive.writestr("PIL/ImageMath.py", b"unexpected")
        monkeypatch.setattr(profile, "_sha", lambda data: f.item["derived_sha256"])
    with pytest.raises(ValueError, match="Pillow|symlink"):
        audit.collect_inventory(f.root)


def test_plain_pillow_is_scanned_without_remediation(tmp_path, monkeypatch):
    lock = tmp_path / "uv.lock"
    lock.write_text(
        '[[package]]\nname = "pillow"\nversion = "13.0.0"\n'
        'source = {registry = "https://pypi.org/simple"}\n'
    )
    assert audit.collect_inventory(tmp_path)[0].remediation is None
    # Also check the standalone script import path used by supply-chain jobs.
    monkeypatch.syspath_prepend(str(Path(profile.__file__).parent))
    standalone = runpy.run_path(profile.__file__)
    standalone["validate_uv"](
        {"version": "13.0.0", "source": {"registry": "https://pypi.org/simple"}}
    )
    assert standalone["_wheels"]() == profile._wheels()
    lock.write_text(lock.read_text().replace("pypi.org", "example.org"))
    with pytest.raises(ValueError, match="unsupported Pillow"):
        audit.collect_inventory(tmp_path)


def test_inventory_cli_reads_an_ordinary_pypi_pin_in_isolation(tmp_path):
    # The standalone CI entry point must work without the repository on PYTHONPATH.
    import json

    (tmp_path / "uv.lock").write_text(
        '[[package]]\nname = "pillow"\nversion = "13.0.0"\n'
        'source = {registry = "https://pypi.org/simple"}\n'
    )
    result = tmp_path / "inventory.json"
    subprocess.run(
        [
            sys.executable,
            str(Path(audit.__file__).resolve()),
            "--repo-root",
            str(tmp_path),
            "--no-network",
            "--out-json",
            str(result),
            "--out-md",
            str(tmp_path / "inventory.md"),
        ],
        cwd=tmp_path,
        check=True,
        timeout=30,
    )
    assert json.loads(result.read_bytes())["inventory"]["component_count"] == 1
