"""Reject inconsistent import records, unsafe paths and unbound provider evidence."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from invarlock.cli.app import app
from invarlock.evaluation_transaction import (
    EvaluationTransactionError,
    _prepare_output_parent,
    _revalidate_output_parent,
    evaluate_request_file,
)
from invarlock.evidence_pack_contract import (
    MAX_OBSERVATION_BYTES,
    canonical_json_bytes,
)
from tests._support_evidence_pack_signing import write_signing_key as _key
from tests._support_native import _materialize_request


def _rewrite_provider_receipt(
    tmp_path: Path,
    *,
    side: str,
    mutate: Callable[[dict[str, Any]], object],
) -> None:
    """Mutate a provider receipt while preserving its transport manifest binding."""

    side_root = tmp_path / "imports" / side
    receipt_path = side_root / "runtime-provider.receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    mutate(receipt)
    receipt_path.write_bytes(canonical_json_bytes(receipt))

    manifest_path = side_root / "runtime.manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["runtime_provider"]["receipt"]["sha256"] = hashlib.sha256(
        receipt_path.read_bytes()
    ).hexdigest()
    manifest_path.write_bytes(canonical_json_bytes(manifest))


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b'{"status": "observation"}\n', "canonical JSON"),
        (b'{"status":"observation","status":"changed"}\n', "duplicate key"),
        (b'["observation"]\n', "JSON object"),
        (
            b'{"blob":"' + (b"x" * MAX_OBSERVATION_BYTES) + b'"}\n',
            "size limit",
        ),
    ],
)
def test_evaluate_rejects_invalid_observation_before_import_replay(
    tmp_path: Path,
    payload: bytes,
    message: str,
) -> None:
    material = _materialize_request(tmp_path)
    observation = tmp_path / "inputs/subject-variance.json"
    observation.write_bytes(payload)
    evidence_key, _fingerprint = _key(tmp_path / "evidence.pem")

    with pytest.raises(EvaluationTransactionError, match=message):
        evaluate_request_file(
            material["request"],  # type: ignore[arg-type]
            signing_key_path=evidence_key,
        )

    assert not (tmp_path / "artifacts/evidence").exists()


def test_import_rejects_schedule_for_a_different_task(tmp_path: Path) -> None:
    material = _materialize_request(tmp_path)
    schedule_path = tmp_path / "inputs/schedule.json"
    schedule = json.loads(schedule_path.read_bytes())
    schedule["task"] = "text_seq2seq"
    schedule_path.write_bytes(canonical_json_bytes(schedule))
    evidence_key, _fingerprint = _key(tmp_path / "evidence.pem")

    with pytest.raises(
        EvaluationTransactionError,
        match="imported schedule task does not match comparison.task",
    ):
        evaluate_request_file(
            material["request"],  # type: ignore[arg-type]
            signing_key_path=evidence_key,
        )

    assert not (tmp_path / "artifacts/evidence").exists()


def test_import_rejects_noncanonical_schedule_encoding(tmp_path: Path) -> None:
    material = _materialize_request(tmp_path)
    schedule_path = tmp_path / "inputs/schedule.json"
    schedule_path.write_bytes(schedule_path.read_bytes() + b"\n")
    evidence_key, _fingerprint = _key(tmp_path / "evidence.pem")

    with pytest.raises(EvaluationTransactionError, match="bytes are not canonical"):
        evaluate_request_file(
            material["request"],  # type: ignore[arg-type]
            signing_key_path=evidence_key,
        )

    assert not (tmp_path / "artifacts/evidence").exists()


def test_import_rejects_dataset_that_differs_from_schedule(tmp_path: Path) -> None:
    material = _materialize_request(tmp_path)
    request_path = material["request"]
    assert isinstance(request_path, Path)
    request = yaml.safe_load(request_path.read_text(encoding="utf-8"))
    dataset_path = tmp_path / "inputs/dataset.json"
    dataset_path.write_bytes((tmp_path / "inputs/schedule.json").read_bytes() + b"\n")
    request["comparison"]["dataset"] = "inputs/dataset.json"
    request_path.write_text(yaml.safe_dump(request, sort_keys=False), encoding="utf-8")
    evidence_key, _fingerprint = _key(tmp_path / "evidence.pem")

    with pytest.raises(
        EvaluationTransactionError,
        match="dataset input must be the exact canonical imported schedule",
    ):
        evaluate_request_file(request_path, signing_key_path=evidence_key)

    assert not (tmp_path / "artifacts/evidence").exists()


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda receipt: (
                receipt["plugin"].update(name="gguf_cpp"),
                receipt["capabilities"].update(provider_name="gguf_cpp"),
            ),
            "provider evidence does not match the requested runtime",
        ),
        (
            lambda receipt: receipt["capabilities"].update(tasks=["text_seq2seq"]),
            "provider evidence does not declare requested task",
        ),
        (
            lambda receipt: receipt.update(outer_image_digest=None),
            "provider receipt lacks a strict outer runtime image digest",
        ),
    ],
)
def test_import_rejects_semantically_unbound_provider_receipt(
    tmp_path: Path,
    mutate: Callable[[dict[str, Any]], object],
    message: str,
) -> None:
    material = _materialize_request(tmp_path)
    _rewrite_provider_receipt(tmp_path, side="baseline", mutate=mutate)
    evidence_key, _fingerprint = _key(tmp_path / "evidence.pem")

    with pytest.raises(EvaluationTransactionError, match=message):
        evaluate_request_file(
            material["request"],  # type: ignore[arg-type]
            signing_key_path=evidence_key,
        )

    assert not (tmp_path / "artifacts/evidence").exists()


def test_import_rejects_attacker_supplied_paired_scores(tmp_path: Path) -> None:
    material = _materialize_request(tmp_path)
    records_path = material["records"]
    assert isinstance(records_path, Path)
    records = json.loads(records_path.read_text(encoding="utf-8"))
    records["records"][0]["subject"]["score"] = 0.0
    records_path.write_bytes(canonical_json_bytes(records))
    evidence_key, _fingerprint = _key(tmp_path / "evidence.pem")

    result = CliRunner().invoke(
        app,
        ["evaluate", str(material["request"]), "--signing-key", str(evidence_key)],
    )

    assert result.exit_code == 2
    assert "do not equal verifier-derived pairs" in result.stdout
    assert not (tmp_path / "artifacts/evidence").exists()


def test_import_preflight_rejects_noncanonical_paired_record_encoding(
    tmp_path: Path,
) -> None:
    material = _materialize_request(tmp_path)
    records_path = material["records"]
    assert isinstance(records_path, Path)
    records_path.write_bytes(
        (json.dumps(json.loads(records_path.read_bytes()), indent=2) + "\n").encode()
    )
    evidence_key, _fingerprint = _key(tmp_path / "evidence.pem")

    with pytest.raises(
        EvaluationTransactionError,
        match="imported paired records must use canonical JSON",
    ):
        evaluate_request_file(
            material["request"],  # type: ignore[arg-type]
            signing_key_path=evidence_key,
        )

    assert not (tmp_path / "artifacts/evidence").exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("role", "subject"),
        ("policy_digest", "sha256:" + "9" * 64),
    ],
)
def test_import_rejects_semantically_false_runtime_config(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    material = _materialize_request(tmp_path)
    config_path = tmp_path / "imports/baseline/run.yaml"
    config = json.loads(config_path.read_bytes())
    config[field] = value
    config_path.write_bytes(canonical_json_bytes(config))
    manifest_path = tmp_path / "imports/baseline/runtime.manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["config"]["sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    manifest_path.write_bytes(canonical_json_bytes(manifest))
    evidence_key, _fingerprint = _key(tmp_path / "evidence.pem")

    result = CliRunner().invoke(
        app,
        ["evaluate", str(material["request"]), "--signing-key", str(evidence_key)],
    )

    assert result.exit_code == 2
    assert "runtime config does not bind" in result.stdout
    assert not (tmp_path / "artifacts/evidence").exists()


def test_import_rejects_metric_not_declared_by_provider_receipts(
    tmp_path: Path,
) -> None:
    material = _materialize_request(
        tmp_path,
        capability_metrics=("exact_match",),
    )
    request_path = material["request"]
    assert isinstance(request_path, Path)
    request = yaml.safe_load(request_path.read_text(encoding="utf-8"))
    request["comparison"]["metric"] = "normalized_nll_per_utf8_byte"
    request_path.write_text(yaml.safe_dump(request, sort_keys=False), encoding="utf-8")
    policy_path = material["policy"]
    assert isinstance(policy_path, Path)
    policy_path.write_bytes(
        canonical_json_bytes(
            {
                "resolved_policy": {
                    "metrics": {"normalized_nll_per_utf8_byte": {"ratio_max": 1.05}}
                }
            }
        )
    )
    evidence_key, _fingerprint = _key(tmp_path / "evidence.pem")

    result = CliRunner().invoke(
        app,
        ["evaluate", str(request_path), "--signing-key", str(evidence_key)],
    )

    assert result.exit_code == 2
    assert "does not declare requested metric" in result.stdout
    assert not (tmp_path / "artifacts/evidence").exists()


def test_import_repeats_no_follow_reads_after_request_load(tmp_path: Path) -> None:
    material = _materialize_request(tmp_path)
    records_path = material["records"]
    assert isinstance(records_path, Path)
    original = records_path.with_suffix(".real.json")
    records_path.rename(original)
    records_path.symlink_to(original.name)
    evidence_key, _fingerprint = _key(tmp_path / "evidence.pem")

    result = CliRunner().invoke(
        app,
        ["evaluate", str(material["request"]), "--signing-key", str(evidence_key)],
    )

    assert result.exit_code == 2
    assert "symlink" in result.stdout or "without following links" in result.stdout
    assert not (tmp_path / "artifacts/evidence").exists()


def test_output_parent_inode_anchor_rejects_parent_swap(tmp_path: Path) -> None:
    destination = tmp_path / "artifacts/evidence"
    anchor = _prepare_output_parent(tmp_path, destination)
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "artifacts").rename(tmp_path / "moved-artifacts")
    (tmp_path / "artifacts").symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises(EvaluationTransactionError, match="parent changed"):
            _revalidate_output_parent(anchor, destination, published=False)
    finally:
        anchor.close()
