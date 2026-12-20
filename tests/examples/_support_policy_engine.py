"""Policy verifier example module."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "policy-engine-interop"


def _verifier_module() -> ModuleType:
    script = EXAMPLE / "verify_envelope.py"
    spec = importlib.util.spec_from_file_location("policy_envelope_verifier", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
