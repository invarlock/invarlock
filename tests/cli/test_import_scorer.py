"""Exercise authorized and installed scorers throughout signed import and replay."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from invarlock.cli.app import app
from invarlock.core.scorer_extension import (
    ScorerExtensionBinding,
    ScorerExtensionRegistry,
    scorer_binding_payload,
)
from invarlock.evaluation_transaction import (
    EvaluationTransactionError,
    evaluate_request_file,
)
from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.evidence_pack_verification import verify_comparison_evidence
from invarlock.evidence_reporting import render_evidence
from invarlock.evidence_verification import verify_evidence
from tests._support_evidence_pack_signing import write_signing_key as _key
from tests._support_native import (
    _input_anchors,
    _install_casefold_scorer_entry_point,
    _materialize_request,
    _PhaseDriftTextScorer,
    _text_scorer_registry_and_binding,
)
from tests.cli._support_transactions import _verify_arguments


def _text_scorer_request(
    tmp_path: Path,
) -> tuple[dict[str, object], ScorerExtensionRegistry, ScorerExtensionBinding]:
    registry, binding = _text_scorer_registry_and_binding()
    material = _materialize_request(
        tmp_path, scorer_binding=binding, scorer_registry=registry
    )
    return material, registry, binding


def test_text_scorer_extension_evaluate_verify_report_transaction(
    tmp_path: Path,
) -> None:
    material, registry, binding = _text_scorer_request(tmp_path)
    evidence_key, evidence_fingerprint = _key(tmp_path / "evidence.pem")
    verifier_key, _verifier_fingerprint = _key(tmp_path / "verifier.pem")

    evaluated = evaluate_request_file(
        material["request"],  # type: ignore[arg-type]
        signing_key_path=evidence_key,
        scorer_registry=registry,
    )
    evidence = evaluated.evidence_path
    normalized = json.loads((evidence / "request.json").read_bytes())
    assert "metric" not in normalized["comparison"]
    assert normalized["comparison"]["scorer_extension"] == scorer_binding_payload(
        binding
    )
    paired = json.loads((evidence / "records/paired-records.json").read_bytes())
    assert paired["metric"] == binding.scorer_id
    assert set(paired["scorer_replay"]) == {"baseline", "subject"}
    report_payload = json.loads(
        (evidence / "reports/evaluation.report.json").read_bytes()
    )
    assert report_payload["baseline"]["mean_score"] == 1.0
    assert report_payload["subject"]["mean_score"] == 0.5
    assert report_payload["comparison"] == {
        "kind": "scorer_extension_delta_pp",
        "minimum": -100.0,
        "value": -50.0,
    }
    assert report_payload["verdict"] == "pass"

    anchors = _input_anchors(evidence)
    runtimes = material["runtime_digests"]
    assert isinstance(runtimes, dict)
    missing_registry = verify_comparison_evidence(
        evidence,
        policy_path=material["policy"],  # type: ignore[arg-type]
        expected_artifact_digests={
            "baseline": anchors["baseline"],
            "subject": anchors["subject"],
        },
        expected_schedule_digest=anchors["dataset"],
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=evidence_fingerprint,
    )
    assert missing_registry.payload["ok"] is False
    assert any(
        "explicitly authorized scorer registry" in str(error)
        for error in missing_registry.payload["errors"]
    )
    verified = verify_evidence(
        evidence,
        policy_path=material["policy"],  # type: ignore[arg-type]
        expected_baseline_artifact=anchors["baseline"],
        expected_subject_artifact=anchors["subject"],
        expected_schedule=anchors["dataset"],
        expected_baseline_runtime=str(runtimes["baseline"]),
        expected_subject_runtime=str(runtimes["subject"]),
        expected_signer=evidence_fingerprint,
        receipt_path=tmp_path / "extension.receipt.json",
        verifier_signing_key_path=verifier_key,
        verifier_identity="invarlock-verifier/extension-fixture",
        scorer_registry=registry,
    )
    assert verified.payload["ok"] is True
    rendered = render_evidence(evidence)
    assert "finite-schedule" in rendered.text
    assert binding.scorer_id in rendered.text


def test_text_scorer_extension_fails_closed_without_authorized_registry(
    tmp_path: Path,
) -> None:
    material, _registry, _binding = _text_scorer_request(tmp_path)
    evidence_key, _fingerprint = _key(tmp_path / "evidence.pem")
    with pytest.raises(
        EvaluationTransactionError, match="explicitly authorized scorer registry"
    ):
        evaluate_request_file(
            material["request"],  # type: ignore[arg-type]
            signing_key_path=evidence_key,
        )


def test_text_scorer_extension_fails_closed_when_authorized_scorer_is_unavailable(
    tmp_path: Path,
) -> None:
    material, _registry, _binding = _text_scorer_request(tmp_path)
    evidence_key, _fingerprint = _key(tmp_path / "evidence.pem")

    with pytest.raises(EvaluationTransactionError, match="not installed or enabled"):
        evaluate_request_file(
            material["request"],  # type: ignore[arg-type]
            signing_key_path=evidence_key,
            scorer_registry=ScorerExtensionRegistry(),
        )


@pytest.mark.parametrize("pin", ["descriptor_sha256", "configuration_sha256"])
def test_text_scorer_extension_rejects_policy_pin_mismatch(
    tmp_path: Path, pin: str
) -> None:
    material, registry, _binding = _text_scorer_request(tmp_path)
    policy_path = material["policy"]
    assert isinstance(policy_path, Path)
    policy = json.loads(policy_path.read_bytes())
    policy["resolved_policy"]["metrics"]["scorer_extension"][pin] = "f" * 64
    policy_path.write_bytes(canonical_json_bytes(policy))
    evidence_key, _fingerprint = _key(tmp_path / "evidence.pem")
    with pytest.raises(EvaluationTransactionError, match="pin does not match"):
        evaluate_request_file(
            material["request"],  # type: ignore[arg-type]
            signing_key_path=evidence_key,
            scorer_registry=registry,
        )


def test_text_scorer_extension_rejects_cross_phase_state_drift(
    tmp_path: Path,
) -> None:
    material, _registry, _binding = _text_scorer_request(tmp_path)
    drift_registry = ScorerExtensionRegistry(
        allow_installed=False,
        authorized=(_PhaseDriftTextScorer(),),
    )
    evidence_key, _fingerprint = _key(tmp_path / "evidence.pem")

    with pytest.raises(
        EvaluationTransactionError,
        match="publication paired records do not match transaction-derived records",
    ):
        evaluate_request_file(
            material["request"],  # type: ignore[arg-type]
            signing_key_path=evidence_key,
            scorer_registry=drift_registry,
        )


def test_installed_text_scorer_runs_through_public_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    material, _registry, _binding = _text_scorer_request(tmp_path)
    _install_casefold_scorer_entry_point(tmp_path, monkeypatch)
    evidence_key, evidence_fingerprint = _key(tmp_path / "evidence.pem")
    verifier_key, _verifier_fingerprint = _key(tmp_path / "verifier.pem")
    runner = CliRunner()

    evaluated = runner.invoke(
        app,
        [
            "evaluate",
            str(material["request"]),
            "--signing-key",
            str(evidence_key),
            "--allow-installed-scorers",
        ],
    )
    assert evaluated.exit_code == 0, evaluated.stdout
    evidence = tmp_path / "artifacts/evidence"
    anchors = _input_anchors(evidence)
    runtimes = material["runtime_digests"]
    assert isinstance(runtimes, dict)
    receipt = tmp_path / "installed-scorer.receipt.json"

    verified = runner.invoke(
        app,
        _verify_arguments(
            evidence,
            policy=material["policy"],
            anchors=anchors,
            runtimes=runtimes,
            evidence_fingerprint=evidence_fingerprint,
            receipt=receipt,
            verifier_key=verifier_key,
            verifier_identity="invarlock-verifier/installed-scorer",
        )
        + ["--allow-installed-scorers"],
    )
    assert verified.exit_code == 0, verified.stdout
    assert receipt.is_file()

    rendered = runner.invoke(app, ["report", str(evidence)])
    assert rendered.exit_code == 0, rendered.stdout
    assert "finite-schedule" in rendered.stdout


@pytest.mark.parametrize(
    "relative",
    ["records/paired-records.json", "reports/evaluation.report.json"],
)
def test_text_scorer_extension_rejects_stored_result_tampering(
    tmp_path: Path, relative: str
) -> None:
    material, registry, _binding = _text_scorer_request(tmp_path)
    evidence_key, evidence_fingerprint = _key(tmp_path / "evidence.pem")
    evidence = evaluate_request_file(
        material["request"],  # type: ignore[arg-type]
        signing_key_path=evidence_key,
        scorer_registry=registry,
    ).evidence_path
    target = evidence / relative
    payload = json.loads(target.read_bytes())
    if relative.startswith("records/"):
        payload["records"][0]["subject"]["score"] = 0.25
    else:
        payload["comparison"]["value"] = 25.0
    target.chmod(0o644)
    target.write_bytes(canonical_json_bytes(payload))

    anchors = _input_anchors(evidence)
    runtimes = material["runtime_digests"]
    assert isinstance(runtimes, dict)
    verified = verify_comparison_evidence(
        evidence,
        policy_path=material["policy"],  # type: ignore[arg-type]
        expected_artifact_digests={
            "baseline": anchors["baseline"],
            "subject": anchors["subject"],
        },
        expected_schedule_digest=anchors["dataset"],
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=evidence_fingerprint,
        scorer_registry=registry,
    )
    assert verified.payload["ok"] is False
    assert verified.payload["errors"]
