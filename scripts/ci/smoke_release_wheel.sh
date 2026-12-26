#!/usr/bin/env bash
# Smoke-test the wheels selected by the candidate or hosted release step.
set -euo pipefail

activate() {
    python -m venv "$1"
    # The runner creates the activation script above.
    # shellcheck source=/dev/null
    . "$1/bin/activate"
}

install_wheel() {
    local mode=$1
    shift
    python -m pip install --upgrade --require-hashes -r requirements/workflows/pip-bootstrap.txt
    python -m pip install --require-hashes -r requirements/workflows/release-install-py313.txt
    if [[ $mode == optional ]]; then
        python scripts/security/build_restricted_pillow_wheel.py
        python -m pip install --require-hashes --find-links runtime/wheels -r requirements/workflows/release-options-py313.txt
    fi
    python -m pip install --no-deps --force-reinstall "$@"
    python -m pip check
}

activate .venv
export PYTHONNOUSERSITE=1
export PYTHONSAFEPATH=1
unset PYTHONPATH
install_wheel core "$@"
python scripts/release/core_wheel_consumers.py --cli "$(command -v invarlock)"
python - <<'PYCODE'
import os
from importlib.metadata import version

installed_version = version("invarlock")
release_version = os.environ["INVARLOCK_RELEASE_TAG"].removeprefix("v")
if installed_version != release_version:
    raise SystemExit(
        f"release tag/version mismatch: tag={release_version}, installed={installed_version}"
    )
PYCODE
deactivate

activate .optional-venv
install_wheel optional "$@"
python scripts/release/core_wheel_consumers.py --mode optional --cli "$(command -v invarlock)"
