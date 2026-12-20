"""Recipient guidance derived from bound inputs, outside the signed result."""

from __future__ import annotations

from typing import Any

from invarlock.core.scoring import _json, _pointer
from invarlock.evidence_pack_contract import EvidencePackError, canonical_json_bytes

REPLAY_NOTICE = (
    "Verifier compatibility",
    "The published v0.17.6 verifier cannot replay an unpaired Unicode surrogate "
    "in a selected JSON field. Use an updated verifier with the unchanged pack "
    "and original trust inputs.",
)


def _unpaired_field(output: object, fields: list[str]) -> bool:
    # The outer record is canonical UTF-8. Only parsing a JSON string can
    # introduce a surrogate. Skip ordinary answers without decoding them again.
    if not isinstance(output, str) or (r"\ud" not in output and r"\uD" not in output):
        return False
    try:
        document = _json(output)
    except (ValueError, RecursionError, OverflowError):
        # An unparseable answer already scored zero in the older verifier.
        return False
    for pointer in fields:
        try:
            canonical_json_bytes(_pointer(document, pointer))
        except EvidencePackError as exc:
            if isinstance(exc.__cause__, UnicodeEncodeError):
                return True
        except (
            KeyError,
            IndexError,
            TypeError,
            ValueError,
            OverflowError,
            RecursionError,
        ):
            continue
    return False


def needs_updated_verifier(
    baseline: dict[str, Any],
    subject: dict[str, Any],
    policy: dict[str, Any],
    comparison: dict[str, Any],
) -> bool:
    """Inspect only the selected answers of included pairs, without rescoring."""
    fields = {
        m["name"]: m["configuration"]["fields"]
        for m in policy["metrics"]
        if m["kind"] == "json_fields"
    }
    if not fields:
        return False
    for metric in comparison["metrics"]:
        if metric["slice"] != "overall" or metric["name"] not in fields:
            continue
        pointers = fields[metric["name"]]
        missing = set(metric["missing_ids"])
        for run in (baseline, subject):
            for row in run["records"]:
                if row["id"] not in missing and _unpaired_field(
                    row["output"], pointers
                ):
                    return True
    return False
