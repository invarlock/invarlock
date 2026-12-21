"""Check ordered output and receipt binding for the native provider fixtures."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import asdict

import pytest

from invarlock.core.runtime_provider import (
    EvaluationBatch,
    EvaluationRecord,
    RuntimeProviderReceipt,
    RuntimeSession,
    ScoringObservation,
)
from invarlock.core.runtime_provider.behavioral_observation import (
    runtime_scoring_records_sha256,
)
from invarlock.runtime_provider_evidence import encode_scoring_observation
from tests.runtime._support import _record


def score_ordered_pair(
    session: RuntimeSession,
    make_batch: Callable[[EvaluationRecord, EvaluationRecord], EvaluationBatch],
) -> tuple[ScoringObservation, RuntimeProviderReceipt]:
    with pytest.raises(RuntimeError, match="unavailable before scoring"):
        session.runtime_receipt()
    batch = make_batch(_record("a", "alpha"), _record("b", "beta"))
    observation = session.score(batch)
    receipt = session.runtime_receipt()

    assert isinstance(session, RuntimeSession)
    assert tuple(record.record_id for record in observation.records) == ("a", "b")
    assert tuple(record.output_text for record in observation.records) == (
        "OUT:alpha",
        "OUT:beta",
    )
    return observation, receipt


def assert_receipt_binds_records(
    receipt: RuntimeProviderReceipt,
    observation: ScoringObservation,
) -> None:
    assert observation.aggregate_source_sha256 == runtime_scoring_records_sha256(
        [asdict(record) for record in observation.records]
    )
    assert (
        receipt.scoring_observation_sha256
        == hashlib.sha256(encode_scoring_observation(observation)).hexdigest()
    )
