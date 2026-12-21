"""Fresh evaluator transaction modules and inputs for the example tests."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from types import ModuleType

from invarlock.core.runtime_provider import (
    build_runtime_behavioral_schedule_from_material,
)

ROOT = Path(__file__).resolve().parents[2]


def transaction_module() -> ModuleType:
    return importlib.reload(
        importlib.import_module(
            "examples.integrations.evaluator_transaction.transaction"
        )
    )


def bridge_schedule():
    return build_runtime_behavioral_schedule_from_material(
        dataset_identity={
            "provider": "local",
            "dataset_name": "bridge-test",
            "config_name": None,
            "revision": "a" * 40,
            "split": "test",
        },
        records=[
            {
                "record_id": "stable-1",
                "input_parts": [
                    {
                        "kind": "text",
                        "role": "prompt",
                        "text": "Prompt",
                        "sha256": hashlib.sha256(b"Prompt").hexdigest(),
                    }
                ],
                "expected_output": "Answer",
            }
        ],
    )


def evaluator_sample(
    module: ModuleType,
    *,
    record_id: str = "stable-1",
    prompt: str = "Prompt",
    target: str = "Answer",
    score: float = 1.0,
) -> dict[str, object]:
    return {
        "record_id": record_id,
        "prompt": prompt,
        "target": target,
        "output": target,
        "input_sha256": module.digest(prompt.encode()),
        "target_sha256": module.digest(target.encode()),
        "output_sha256": module.digest(target.encode()),
        "reported_score": score,
        "score_detail": {"score": score},
        "status": "ok",
    }


def records_bytes(*, duplicate: bool = False) -> bytes:
    records = json.loads(
        (ROOT / "examples/integrations/lm-evaluation-harness/records.json").read_text(
            encoding="utf-8"
        )
    )
    if duplicate:
        records[-1]["id"] = records[0]["id"]
    return b"".join(
        (json.dumps(record, sort_keys=True) + "\n").encode() for record in records
    )
