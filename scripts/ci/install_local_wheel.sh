#!/usr/bin/env bash
# Use the job's pinned build tools and dependencies without resolving a second environment.
set -euo pipefail

python -m build --wheel --no-isolation
python -m pip install --no-deps --force-reinstall dist/*.whl
