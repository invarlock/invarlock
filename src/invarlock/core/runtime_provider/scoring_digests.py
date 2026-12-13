"""Canonical record and observation hashes for runtime scoring evidence."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, fields
from itertools import batched

from .types import RuntimeScoringRecord, ScoringObservation

_ENCODER = json.JSONEncoder(
    ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
)


def record_mappings_sha256(records: Iterable[Mapping[str, object]]) -> str:
    """Hash one ordered JSON array without retaining the entire encoded batch."""
    digest = hashlib.sha256(b"[")
    for index, group in enumerate(batched(records, 32)):
        if index:
            digest.update(b",")
        # Each group is a canonical JSON array. Omit just its outer brackets.
        encoded = _ENCODER.encode(group).encode("utf-8")
        digest.update(memoryview(encoded)[1:-1])
    digest.update(b"]")
    return digest.hexdigest()


def scoring_records_sha256(records: Iterable[RuntimeScoringRecord]) -> str:
    """Scoring fields are scalar. Project only declared fields, one row at a time."""
    return record_mappings_sha256(
        {field.name: getattr(record, field.name) for field in fields(record)}
        for record in records
    )


def scoring_observation_sha256(observation: ScoringObservation) -> str:
    """Bind the entire observation, including schedule and aggregate digest."""
    return hashlib.sha256(
        _ENCODER.encode(asdict(observation)).encode("utf-8")
    ).hexdigest()
