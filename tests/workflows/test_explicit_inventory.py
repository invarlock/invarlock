"""The example generator must preserve the requested inventory exactly."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from examples.workflow_review import generate
from invarlock.workflows import preflight


@pytest.mark.parametrize(
    "selection",
    [[], (), False, ["actions", "actions"], ["intake", "missing"], ["intake", None]],
)
def test_invalid_selection_writes_nothing(tmp_path, selection):
    root = tmp_path / "output"
    with pytest.raises(ValueError, match="selection"):
        generate.generate(root, selection=selection)
    assert not root.exists()


def test_unknown_fixture_is_not_a_software_exercise():
    checks: dict[str, dict[str, int]] = {}
    with pytest.raises(ValueError, match="unknown workflow"):
        generate.fixture("missing", 0, 0, checks)
    assert not checks


@pytest.mark.parametrize("field", ["scenarios", "variants"])
@pytest.mark.parametrize("count", [0, -1, False, True, 1.5])
def test_invalid_count_writes_nothing(tmp_path, field, count):
    root = tmp_path / "output"
    with pytest.raises(ValueError, match=field):
        generate.generate(root, selection=["intake"], full=True, **{field: count})
    assert not root.exists()


@pytest.mark.parametrize(
    "options",
    [
        ["--selection", "intake", "intake"],
        ["--scenarios", "0"],
        ["--variants", "0"],
    ],
)
def test_cli_rejects_invalid_inventory(tmp_path, options):
    root = tmp_path / "output"
    result = subprocess.run(
        [sys.executable, Path(generate.__file__), root, *options],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and f"error: {options[0][2:]}" in result.stderr
    assert not root.exists()


def test_default_inventory_is_unchanged(tmp_path):
    default, _, _ = generate.generate(tmp_path / "default")
    explicit, _, _ = generate.generate(
        tmp_path / "explicit", selection=generate.WORKFLOWS, scenarios=1, variants=2
    )
    assert default.read_bytes() == explicit.read_bytes()


def test_explicit_order_and_counts_override_full_defaults(tmp_path):
    names = ["actions", "defect", "analysis"]
    path, trust, _ = generate.generate(
        tmp_path, full=True, selection=names, scenarios=2, variants=1
    )
    workflows = json.loads(path.read_bytes())["workflows"]
    assert [w["id"] for w in workflows] == names
    assert all(len(w["scenarios"]) == 2 for w in workflows)
    assert all(len(s["variants"]) == 1 for w in workflows for s in w["scenarios"])
    assert preflight(path, trust)["pairs"] == len(names) * 2
