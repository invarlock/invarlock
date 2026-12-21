"""Every installed recipient must independently execute its exact share."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
import yaml

from scripts.ci import parity

ROOT = Path(__file__).resolve().parents[2]


def test_matrix_exhausts_the_real_evaluator_grid_once_per_interpreter():
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]
    example = runpy.run_path(
        str(ROOT / "examples/integrations/evaluator-parity/run.py")
    )
    expected = {
        f"test_installed_sdk_free_recipient_signed_journey[{scorer}-{profile}-{route}]"
        for scorer in example["SCORERS"]
        for profile in example["profiles"]()
        for route in example["INPUT_FORMATS"]
    }
    assert len(expected) == 114
    supplied = {
        f"test_installed_supplied_native_captures[{scorer}-{route}]"
        for scorer in example["SCORERS"]
        for route in example["INPUT_FORMATS"]
    }
    assert len(supplied) == 6
    expected.update(supplied)
    assert sorted(parity.cases()) == sorted(expected)
    for job in ("minimum-python-parity", "evaluator-parity"):
        strategy = jobs[job]["strategy"]
        assert strategy["fail-fast"] is False
        parts = strategy["matrix"]["part"]
        assert jobs[job]["env"]["INVARLOCK_PARITY_PART"] == "${{ matrix.part }}"
        groups = [parity.cases(part) for part in parts]
        assert list(map(len, groups)) == [30, 30, 30, 30]
        assert sorted(name for group in groups for name in group) == sorted(expected)


def test_release_validation_refuses_partial_replay_before_install():
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/evaluator_parity_gate.sh")],
        env=dict(
            os.environ,
            PYTHON=sys.executable,
            INVARLOCK_PARITY_PART="1",
            INVARLOCK_REPLAY_RETAINED_CAMPAIGNS="1",
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "requires the entire parity matrix" in result.stderr


def test_grid_requires_a_unique_profile_catalog(tmp_path):
    bad = tmp_path / "catalog"
    bad.write_text(json.dumps({"profiles": [{"profile_id": "same"}] * 19}))
    with pytest.raises(ValueError, match="19 distinct"):
        parity.cases(catalog=bad)


@pytest.mark.parametrize("part", [None, 1, 2, 3, 4])
def test_selectors_use_exact_node_ids(capsys, part):
    args = [] if part is None else ["--part", str(part)]
    parity.main([*args, "--test", "sample.py"])
    assert capsys.readouterr().out.splitlines() == [
        "sample.py::" + name for name in parity.cases(part)
    ]


def test_unknown_partition_is_rejected():
    with pytest.raises(SystemExit):
        parity.main(["--part", "5", "--test", "test.py"])


@pytest.mark.parametrize(
    "status", ["missing", "extra", "duplicate", "skipped", "error", "failure", "passed"]
)
def test_receipt_requires_complete_execution(tmp_path, status):
    names = parity.cases(2)
    suite = ET.Element("testsuite")
    for name in reversed(names):
        ET.SubElement(suite, "testcase", name=name)
    if status == "missing":
        suite.remove(suite[0])
    elif status == "duplicate":
        suite[0].set("name", names[0])
    elif status == "extra":
        ET.SubElement(suite, "testcase", name="unexpected")
    elif status != "passed":
        ET.SubElement(suite[0], status)
    report = tmp_path / "result.xml"
    ET.ElementTree(suite).write(report)
    args = ["--part", "2", "--check", str(report)]
    if status == "passed":
        parity.main(args)
    else:
        with pytest.raises(ValueError, match="parity"):
            parity.main(args)


@pytest.mark.parametrize("version", ["312", "313"])
def test_tool_pins_are_drawn_from_the_interpreter_lock_without_model_packages(
    version, capsys
):
    lock = ROOT / f"requirements/workflows/ci-hf-py{version}.txt"
    parity.main(["--tools", str(lock)])
    constraints = capsys.readouterr().out
    lines = [line for line in constraints.splitlines() if "==" in line]
    assert {line.split("==")[0] for line in lines} == parity.TOOLS
    assert all(line in lock.read_text() for line in lines)
    assert {"pytest", "pytest-xdist", "build"} <= parity.TOOLS
    assert not {"torch", "numpy", "accelerate", "anyio", "idna"} & parity.TOOLS
    assert constraints.count("--hash=sha256:") >= len(lines)


@pytest.mark.parametrize("version", ["312", "313"])
def test_offline_suite_uses_locked_tools_and_provider_image_support(version, capsys):
    lock = ROOT / f"requirements/workflows/ci-hf-py{version}.txt"
    parity.main(["--suite-tools", str(lock)])
    pins = capsys.readouterr().out
    selected = {line.split("==")[0] for line in pins.splitlines() if "==" in line}
    assert selected == parity.TOOLS | {
        "anyio",
        "coverage",
        "idna",
        "pillow",
        "pytest-cov",
    }
    assert all(line in lock.read_text() for line in pins.splitlines())
    assert pins.count("--hash=sha256:") >= len(selected)


def test_incomplete_tool_lock_stops_before_install(tmp_path):
    lock = tmp_path / "broken"
    lock.write_text("unrelated==1\n")
    with pytest.raises(ValueError, match="tools"):
        parity.main(["--tools", str(lock)])
    lock.write_text("pytest==1\n")
    with pytest.raises(ValueError, match="tools"):
        parity.main(["--tools", str(lock)])
