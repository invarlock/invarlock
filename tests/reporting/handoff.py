"""Create client context and compare handoff files without shared writable state."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from invarlock.report_presentation import AuthoredReview

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "examples/captured-results/references/mistral-7b-likelihood"


def context(tmp_path, **changes):
    value = {
        "format": "invarlock/client-review-context-v2",
        "title": "Editorial checkpoint replacement",
        "review_date": "2026-10-27",
        "label": "Client-authored review",
        "byline": "Casey, evaluation lead",
        "context": [["Decision owner", "Sam"]],
        "intended_use": "Plain-text completion",
        "excluded_uses": "Customer traffic",
        "decision_conditions": "Review failed requirements first",
        "decision_state": "pending",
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


def pending_review(view):
    """Attach the scope and decision used by the brief's two renderers."""
    return replace(
        view,
        review=AuthoredReview(
            "Authored review",
            "Owner",
            (("Purpose", "Offline evaluation"),),
            "Review the result",
            "Pending owner decision",
            (),
            "Review the checks",
            decision_state="pending",
        ),
        owner_facts=(
            ("Owner decision state", "Recorded as pending."),
            ("Intended use", "Internal only"),
            ("Excluded uses", "Customer traffic"),
            ("Decision conditions", "Review the results first"),
        ),
    )


def inventory(root):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }
