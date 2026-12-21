"""Load repository scripts for offline tests."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType


def load_script(name: str, path: Path) -> ModuleType:
    """Execute a fresh script module without registering it in sys.modules."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_standalone_verifier(script: Path, directory: Path, *arguments: str) -> bytes:
    """Run a copied recipient with only the standard library and cryptography."""
    import cryptography

    shutil.copyfile(script, directory / script.name)
    # Load the supported dependency, then remove site-packages before the script runs.
    bootstrap = """
import runpy, sys
sys.path.append(sys.argv[1])
from cryptography.hazmat.primitives.asymmetric import ed25519
sys.path.pop()
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    return subprocess.check_output(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            bootstrap,
            str(Path(cryptography.__file__).parents[1]),
            script.name,
            *arguments,
        ],
        cwd=directory,
    )
