"""Check the boundary between preflight and signed evaluation."""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path

import pytest

from invarlock import evaluation_transaction as transaction
from invarlock.evaluation_transaction import (
    EvaluationPreflightResult,
    EvaluationTransactionError,
    EvaluationTransactionResult,
    evaluate_request_file,
    preflight_evaluation_request,
)
from tests._support_evidence_pack_signing import write_signing_key
from tests._support_native import _materialize_request


def test_preflight_qualifies_sample_size_and_defers_interval_to_publication(
    tmp_path: Path,
) -> None:
    policy = {
        "delta_min_pp": -100.0,
        "minimum_record_count": 2,
        "maximum_interval_width_pp": 1.0,
    }
    material = _materialize_request(
        tmp_path,
        policy_document={"resolved_policy": {"metrics": {"exact_match": policy}}},
    )
    request = material["request"]
    assert isinstance(request, Path)
    key, _ = write_signing_key(tmp_path / "evidence.pem")

    preflight = preflight_evaluation_request(request, signing_key_path=key)

    assert isinstance(preflight, EvaluationPreflightResult)
    assert "sample_record_count" in preflight.checks
    assert preflight.sample_qualification == {
        "record_count": {"minimum": 2, "observed": 2, "status": "pass"},
        "interval_width": {
            "maximum": 1.0,
            "unit": "percentage_points",
            "status": "pending_execution",
        },
    }
    assert not (tmp_path / "artifacts").exists()

    result = evaluate_request_file(request, signing_key_path=key)
    assert isinstance(result, EvaluationTransactionResult)
    assert json.loads(result.as_json())["ok"] is True
    report = json.loads(
        (result.evidence_path / "reports/evaluation.report.json").read_bytes()
    )
    assert report["sample_qualification"]["record_count"]["passed"] is True
    assert report["sample_qualification"]["interval_width"]["passed"] is False
    assert report["verdict"] == result.policy_verdict == "fail"


@pytest.mark.parametrize("appearance", [1, 2], ids=["probe", "publication"])
def test_destination_appearing_after_open_is_left_intact_and_anchor_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, appearance: int
) -> None:
    request = _materialize_request(tmp_path)["request"]
    assert isinstance(request, Path)
    key, _ = write_signing_key(tmp_path / "evidence.pem")
    revalidate = transaction._revalidate_output_parent
    checks: list[int] = []

    def create_destination(
        anchor: transaction._OutputParentAnchor, destination: Path, *, published: bool
    ) -> None:
        assert not published
        checks.append(anchor.descriptor)
        if len(checks) == appearance:
            destination.mkdir()
            (destination / "existing").write_bytes(b"keep")
        revalidate(anchor, destination, published=published)

    monkeypatch.setattr(transaction, "_revalidate_output_parent", create_destination)
    with pytest.raises(
        EvaluationTransactionError, match="output.evidence already exists"
    ):
        evaluate_request_file(request, signing_key_path=key)

    assert len(checks) == appearance
    with pytest.raises(OSError) as failure:
        os.fstat(checks[-1])
    assert failure.value.errno == errno.EBADF
    evidence = tmp_path / "artifacts/evidence"
    assert list(evidence.iterdir()) == [evidence / "existing"]
    assert (evidence / "existing").read_bytes() == b"keep"
