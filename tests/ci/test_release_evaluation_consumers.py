"""Keep the public evaluation consumers in both release artifact gates."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _smoke(step, work, tag):
    # Record both installations without pip. Only the tag check runs real Python.
    (work / "scripts").symlink_to(ROOT / "scripts")
    (work / "bash").symlink_to("/bin/bash")
    python = work / "python"
    python.write_text(
        """#!/bin/bash
set -eu
echo "$*"
if [[ $1 == -m && $2 == venv ]]; then exit 0; fi
[[ $PYTHONNOUSERSITE == 1 && $PYTHONSAFEPATH == 1 && -z ${PYTHONPATH+x} ]]
if [[ $1 == - ]]; then
    exec "$TEST_PYTHON" -I -c '
import importlib.metadata, sys
importlib.metadata.version = {"invarlock": "1.2.3"}.__getitem__
exec(sys.stdin.read())'
fi
"""
    )
    python.chmod(0o755)
    for venv in (".venv", ".optional-venv"):
        bin_dir = work / venv / "bin"
        bin_dir.mkdir(parents=True)
        (bin_dir / "python").symlink_to(python)
        (bin_dir / "invarlock").symlink_to(python)
        (bin_dir / "activate").write_text(
            f'previous=$PATH\nPATH="$PWD/{venv}/bin:$PATH"\n'
            'deactivate() { PATH="$previous"; }\n'
        )
    return subprocess.run(
        ["/bin/bash", "-ec", step["run"]],
        cwd=work,
        env={
            "PATH": str(work),
            "PYTHONPATH": "src",
            "TEST_PYTHON": sys.executable,
            "INVARLOCK_RELEASE_TAG": tag,
        },
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("job", "step_name", "directory"),
    [
        ("build_check", "Install smoke from wheel", "dist"),
        (
            "published_install_smoke",
            "Install published wheels and smoke test",
            "wheelhouse",
        ),
    ],
)
@pytest.mark.parametrize("tag", ["v1.2.3", "v1.2.4"])
def test_release_consumers_run_from_the_installed_core_wheel(
    job, step_name, directory, tag, tmp_path
):
    workflow = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
    step = next(
        step for step in workflow["jobs"][job]["steps"] if step.get("name") == step_name
    )
    assert step["env"]["INVARLOCK_LIGHT_IMPORT"] == "1"
    wheel = f"{directory}/invarlock-1.2.3-py3-none-any.whl"
    (tmp_path / directory).mkdir()
    (tmp_path / wheel).touch()
    if directory == "wheelhouse":
        (tmp_path / directory / "unrelated.whl").touch()
    result = _smoke(step, tmp_path, tag)
    bootstrap = [
        "-m pip install --upgrade --require-hashes -r requirements/workflows/pip-bootstrap.txt",
        "-m pip install --require-hashes -r requirements/workflows/release-install-py313.txt",
    ]
    install = [f"-m pip install --no-deps --force-reinstall {wheel}", "-m pip check"]
    consumer = "scripts/release/core_wheel_consumers.py"
    expected = [
        "-m venv .venv",
        *bootstrap,
        *install,
        f"{consumer} --cli {tmp_path}/.venv/bin/invarlock",
        "-",
    ]
    if tag == "v1.2.3":
        assert result.returncode == 0, result.stderr
        expected.extend(
            [
                "-m venv .optional-venv",
                *bootstrap,
                "scripts/security/build_restricted_pillow_wheel.py",
                "-m pip install --require-hashes --find-links runtime/wheels -r requirements/workflows/release-options-py313.txt",
                *install,
                f"{consumer} --mode optional --cli {tmp_path}/.optional-venv/bin/invarlock",
            ]
        )
    else:
        assert result.returncode != 0
        assert (
            "release tag/version mismatch: tag=1.2.4, installed=1.2.3" in result.stderr
        )
    assert result.stdout.splitlines() == expected
    assert (
        "CoreRegistry" not in (ROOT / "scripts/ci/smoke_release_wheel.sh").read_text()
    )
