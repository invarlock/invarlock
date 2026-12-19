"""Check per-file coverage against the existing coverage.py command."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import coverage
import pytest

ROOT = Path(__file__).resolve().parents[2]
CHECK = ROOT / "scripts/ci/coverage_files.py"


def _run(path, *arguments):
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=path,
        env={**os.environ, "COVERAGE_FILE": str(path / ".coverage")},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("total", "hits", "minimum", "precision", "expected"),
    [
        (20, 19, 95, 2, 0),
        (19, 18, 95, 2, 2),
        (2001, 1901, 95, 2, 0),
        (1999, 1899, 95, 2, 0),
        (997, 947, 95, 2, 2),
        (300, 299, 100, 0, 2),
        (300, 300, 100, 0, 0),
    ],
)
def test_file_threshold_matches_coverage_cli(
    tmp_path, total, hits, minimum, precision, expected
):
    (tmp_path / "gate.ini").write_text(f"[report]\nprecision = {precision}\n")
    data = coverage.CoverageData(basename=str(tmp_path / ".coverage"))
    for name, count in (("pass.py", total), ("near.py", hits)):
        file = tmp_path / name
        file.write_text("v = 1\n" * total)
        data.add_arcs({str(file): [(i, i + 1) for i in range(1, count)]})
    data.write()
    options = ["--rcfile=gate.ini", f"--fail-under={minimum}"]
    reference = _run(
        tmp_path, "-m", "coverage", "report", *options, "--include=near.py"
    )
    assert reference.returncode == expected, reference.stdout + reference.stderr
    result = _run(tmp_path, str(CHECK), *options, "pass.py", "near.py")
    assert result.returncode == expected, result.stdout + result.stderr
    assert "pass.py" in result.stdout and "near.py" in result.stdout


def test_missing_empty_source_does_not_pass_as_fully_measured(tmp_path):
    (tmp_path / "gate.ini").write_text("[report]\nprecision = 2\n")
    (tmp_path / "empty.py").touch()
    measured = tmp_path / "other.py"
    measured.write_text("v = 1\n")
    data = coverage.CoverageData(basename=str(tmp_path / ".coverage"))
    data.add_arcs({str(measured): [(-1, 1), (1, -1)]})
    data.write()
    result = _run(
        tmp_path,
        str(CHECK),
        "--rcfile=gate.ini",
        "--fail-under=95",
        "other.py",
        "empty.py",
    )
    assert result.returncode != 0 and "No data to report" in result.stderr


def test_groups_cover_the_expected_source_trees(monkeypatch, tmp_path):
    from scripts.ci.coverage_files import sources

    monkeypatch.chdir(tmp_path)
    names = [
        "src/invarlock/active.py",
        "src/invarlock/sub/other.py",
        "src/invarlock/diagnostics/measure.py",
        "src/invarlock/runtime_providers/call.py",
        "src/invarlock/judge_measurements/nested/run.py",
        "examples/public.py",
        "examples/nested/other.py",
        "examples/skip.py",
        "src/invarlock/diagnostics/__init__.py",
        "examples/__init__.py",
        "src/invarlock/sub/__init__.py",
    ]
    for name in names:
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    Path("examples/coverage-exemptions.txt").write_text(
        "# rationale\nexamples/skip.py\n"
    )
    assert sources("core") == sorted(map(Path, names[:2]))
    assert sources("runtime") == sorted(map(Path, names[2:5]))
    assert sources("examples") == sorted(map(Path, names[5:7]))


def test_maintenance_inventory_includes_only_tracked_paths(monkeypatch):
    from scripts.ci.coverage_files import sources

    monkeypatch.chdir(ROOT)
    selected = sources("maintenance")
    assert set(selected) == {
        Path(name)
        for name in subprocess.check_output(["git", "ls-files"], text=True).splitlines()
        if name.endswith(".py")
        and (
            name.startswith(("scripts/ci/", "scripts/checks/", "scripts/security/"))
            or name == "scripts/prepare_qualification_suites.py"
        )
    }
    assert selected and len(selected) == len(set(selected))


@pytest.mark.parametrize("under", [-1, 101])
def test_rejects_invalid_threshold(under):
    from scripts.ci.coverage_files import main

    with pytest.raises(SystemExit, match="2"):
        main(["--rcfile=pyproject.toml", f"--fail-under={under}", "example.py"])


def test_missing_inputs_are_errors(tmp_path, monkeypatch, capsys):
    from scripts.ci.coverage_files import main

    monkeypatch.chdir(tmp_path)
    args = ["--rcfile=missing.ini", "--fail-under=95"]
    with pytest.raises(SystemExit, match="2"):
        main(args)
    assert main([*args, "example.py"]) == 1
    assert "missing.ini" in capsys.readouterr().err


def test_explicit_release_source_still_checked_when_exempt_from_discovery(
    tmp_path, monkeypatch, capsys
):
    from scripts.ci.coverage_files import main

    monkeypatch.chdir(tmp_path)
    Path("examples").mkdir()
    Path("examples/coverage-exemptions.txt").write_text("examples/skip.py\n")
    Path("gate.ini").write_text("[report]\nprecision = 2\n")
    data = coverage.CoverageData(basename=str(tmp_path / ".coverage"))
    for name in ("passed.py", "skip.py"):
        p = tmp_path / "examples" / name
        p.write_text("value = 1\n")
        data.add_arcs({str(p): [(-1, 1), (1, -1)] if name == "passed.py" else []})
        data.touch_file(str(p))
    data.write()
    monkeypatch.setenv("COVERAGE_FILE", str(tmp_path / ".coverage"))
    args = ["--rcfile=gate.ini", "--fail-under=95", "--group=examples"]
    assert main(args) == 0
    assert main([*args, "examples/skip.py"]) == 2
    assert "Coverage failure for examples/skip.py" in capsys.readouterr().err
    assert main(["--rcfile=gate.ini", "--fail-under=95", "examples/missing.py"]) == 1
    assert "No data to report" in capsys.readouterr().err
