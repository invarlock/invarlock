"""Exact planned membership, independent of recorded outputs and execution context."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any, cast

from invarlock.evaluation_record_contracts.contracts import (
    EvaluationRecordsError,
    digest,
    validate,
)
from invarlock.evidence_pack_contract import canonical_json_bytes

CASE_SET_FORMAT = "invarlock/evaluation-case-set-v1"
_CASE_FIELDS = ("id", "input", "expected", "metadata")


def _canonical_case_set_bytes(value: dict[str, Any]) -> bytes:
    """Validate the current document and sort only the outer case list."""
    validate(value, "case_set")
    ids = [row["id"] for row in value["cases"]]
    if len(ids) != len(set(ids)):
        raise EvaluationRecordsError("planned case set has duplicate case IDs")
    ordered = {**value, "cases": sorted(value["cases"], key=lambda row: row["id"])}
    return canonical_json_bytes(ordered)


def canonical_case_set(value: dict[str, Any]) -> dict[str, Any]:
    """Return a detached planned artifact in canonical order."""
    return cast(dict[str, Any], json.loads(_canonical_case_set_bytes(value)))


def case_set_digest(value: dict[str, Any]) -> str:
    """Hash a validated, ID-sorted case set using the evidence canonical rules."""
    # Encoding can turn numeric mapping keys into strings with a different
    # sort order. Hash the parsed document so those keys sort as JSON names.
    return digest(canonical_case_set(value))


def validate_run_case_set(run: dict[str, Any], expected_digest: str) -> None:
    """Require every planned ID/input/reference/metadata entry, without filtering."""
    if (
        not isinstance(expected_digest, str)
        or re.fullmatch(r"sha256:[0-9a-f]{64}", expected_digest) is None
    ):
        raise EvaluationRecordsError(
            "expected_case_set_digest must be a lowercase sha256 digest"
        )
    validate(run, "run")
    _check_case_membership(run, expected_digest)


def _check_case_membership(run: Mapping[str, Any], expected_digest: str) -> None:
    """Check the planned fields after validating the run and digest in this call."""
    planned = {
        "format": CASE_SET_FORMAT,
        "cases": [{key: row[key] for key in _CASE_FIELDS} for row in run["records"]],
    }
    if case_set_digest(planned) != expected_digest:
        raise EvaluationRecordsError(
            f"run {run['run_id']!r} does not match the planned case set"
        )
