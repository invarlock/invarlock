"""Create client context and compare handoff files without shared writable state."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "examples/captured-results/references/mistral-7b-likelihood"


def context(tmp_path, **changes):
    value = {
        "format": "invarlock/client-review-context-v1",
        "title": "Editorial checkpoint replacement",
        "review_date": "2026-10-27",
        "label": "Client-authored review",
        "byline": "Casey, evaluation lead",
        "context": [
            ["Intended use", "Plain-text completion"],
            ["Decision owner", "Sam"],
        ],
        "recommendation": "Retain the baseline pending review.",
        "next_action": "Sam will review the failed requirement before release.",
        "basis": [
            ["Scope", "This fixed subset does not establish production quality."]
        ],
    }
    value.update(changes)
    path = tmp_path / "context.json"
    path.write_text(json.dumps(value))
    return path


def inventory(root):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }
