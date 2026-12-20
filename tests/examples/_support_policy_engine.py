"""Policy verifier example module."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

from tests._support_scripts import load_script

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "policy-engine-interop"


def _verifier_module() -> ModuleType:
    script = EXAMPLE / "verify_envelope.py"
    return load_script("policy_envelope_verifier", script)
