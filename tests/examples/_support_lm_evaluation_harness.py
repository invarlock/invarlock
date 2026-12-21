"""Fresh Harness script loads and common fields of native run manifests."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import ModuleType

from tests._support_scripts import load_script

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "integrations" / "lm-evaluation-harness" / "example.py"


def harness_module() -> ModuleType:
    return load_script("lm_eval_example", EXAMPLE)


def sample_digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def run_manifest(module: ModuleType, role: str, samples: Path) -> dict:
    config = module.task_config("/records.jsonl")
    return {
        "format": "invarlock/lm-evaluation-harness-run-v1",
        "role": role,
        "harness_version": module.VERSION,
        "task_config": config,
        "task_config_sha256": module.digest(module.canonical_json_bytes(config)),
        "execution_config": module.execution_config(),
        "execution_config_sha256": module.digest(
            module.canonical_json_bytes(module.execution_config())
        ),
        "samples": "samples.jsonl",
        "samples_sha256": sample_digest(samples.read_bytes()),
    }
