"""Authenticate captured verification outcomes and publish receipts safely."""

import base64
import copy
import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest
from jsonschema import Draft202012Validator

from invarlock import captured_contracts as contract
from invarlock import captured_verification as verification
from invarlock.captured_evidence_publication import publish_captured_evidence
from invarlock.evaluation_comparison.comparison import compare_runs
from invarlock.evaluation_record_contracts.contracts import (
    EvaluationRecordsError,
    digest,
)
from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.evidence_reporting import (
    EvidenceReportV2,
    render_evidence,
)
from invarlock.filesystem import atomic_file
from invarlock.public_contracts import load_evidence_verification_receipt_v3_schema
from tests.core._support_captured_handoff import _read_receipt
from tests.core._support_captured_handoff import handoff as handoff
from tests.core._support_captured_transactions import _rebind, _replace


def _assert_rejection_receipt(handoff, *, status, replay_status):
    authenticated = _read_receipt(handoff)
    assert authenticated.ok
    assert authenticated.statement["verdict"] == {
        "ok": False,
        "integrity_ok": False,
        "decision": None,
        "policy_verdict": None,
        "verification_status": status,
    }
    assert authenticated.statement["scoring_assurance"] is None
    assert authenticated.statement["replay_status"] == replay_status


def _resign_receipt(handoff, mutate):
    _, kwargs, _, key, _ = handoff
    receipt = json.loads(kwargs["receipt_path"].read_bytes())
    mutate(receipt["statement"])
    receipt["signature"]["value"] = base64.b64encode(
        key.sign(canonical_json_bytes(receipt["statement"]))
    ).decode("ascii")
    kwargs["receipt_path"].write_bytes(canonical_json_bytes(receipt))


def test_success_receipt_compact_assurance_and_byte_trust_inputs(handoff):
    pack, kwargs, _, _, pem = handoff
    result = verification.verify_captured_evidence(
        pack,
        **{
            **kwargs,
            "policy_path": Path("not-opened-policy"),
            "verifier_signing_key_path": None,
            "policy_bytes": kwargs["policy_path"].read_bytes(),
            "verifier_signing_key_bytes": pem,
        },
    )
    assert result["ok"] is True
    receipt = json.loads(kwargs["receipt_path"].read_bytes())
    Draft202012Validator(load_evidence_verification_receipt_v3_schema()).validate(
        receipt
    )
    statement = receipt["statement"]
    assert statement["verdict"]["verification_status"] == 0
    assert statement["verification_scope"] == "captured_comparison"
    assert statement["subject"] == {
        "kind": "captured_run",
        "run_digest": kwargs["expected_subject_run"],
    }
    assert all(
        set(metric) == {"name", "slice", "kind", "scoring_assurance"}
        for metric in statement["scoring_assurance"]
    )
    assert _read_receipt(handoff).ok
    assert kwargs["receipt_path"].stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize(
    "anchor",
    [
        "expected_request_digest",
        "expected_baseline_run",
        "expected_subject_run",
        "expected_signer",
        "policy_path",
    ],
)
def test_rejection_authenticates_expected_a_not_examined_b(handoff, anchor):
    pack, kwargs, args, _, _ = handoff
    if anchor == "policy_path":
        changed_policy = copy.deepcopy(args["policy"])
        changed_policy["metrics"][0]["maximum_regression"] = 0.123
        kwargs[anchor].write_bytes(canonical_json_bytes(changed_policy))
    else:
        kwargs[anchor] = "sha256:" + "0" * 64
    with pytest.raises(verification.CapturedVerificationError):
        verification.verify_captured_evidence(pack, **kwargs)
    # Receipt authentication must not load even one rejected payload.
    (pack / "request.json").unlink()
    _assert_rejection_receipt(handoff, status=6, replay_status="not_started")
    assert not _read_receipt(handoff, expected_verifier_identity="unauthorized").ok
    assert not _read_receipt(handoff, expected_profile_digest="sha256:" + "1" * 64).ok


def test_completed_mismatch_is_authentic_rejection_with_null_assurance(handoff):
    pack, kwargs, _, key, _ = handoff
    report_path = pack / "reports/evaluation.report.json"
    report = json.loads(report_path.read_bytes())
    report["decision"] = "regression"
    _replace(report_path, canonical_json_bytes(report))
    _rebind(pack, key)
    with pytest.raises(verification.CapturedVerificationError, match="disagrees"):
        verification.verify_captured_evidence(pack, **kwargs)
    _assert_rejection_receipt(handoff, status=6, replay_status="completed")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.update(extra=True),
        lambda s: s.update(verification_scope="model_execution"),
        lambda s: s.update(replay_status="not_started"),
        lambda s: s.update(scoring_assurance=[]),
        lambda s: s["scoring_assurance"].pop(),
        lambda s: s["scoring_assurance"][0].update(scoring_assurance="recorded"),
        lambda s: s["verdict"].update(ok=False),
        lambda s: s["verdict"].update(integrity_ok=False),
        lambda s: s["verdict"].update(verification_status=7),
        lambda s: s["verdict"].update(policy_verdict="fail"),
        lambda s: s["subject"].update(run_digest="sha256:" + "0" * 64),
    ],
)
def test_authorized_resigning_cannot_certify_contradictory_statement(handoff, mutate):
    verification.verify_captured_evidence(handoff[0], **handoff[1])
    _resign_receipt(handoff, mutate)
    assert not _read_receipt(handoff).ok


@pytest.mark.parametrize("decision", ["regression", "insufficient_evidence"])
def test_completed_policy_rejection_retains_assurance(handoff, decision):
    pack, kwargs, args, _, _ = handoff
    changed = copy.deepcopy(args)
    if decision == "regression":
        changed["policy"]["metrics"][0]["subject_minimum"] = 1
        for row in changed["subject"]["records"]:
            row["output"] = "wrong"
    else:
        changed["policy"]["metrics"][0]["minimum_count"] = 50000
    changed["comparison"] = compare_runs(
        changed["baseline"], changed["subject"], changed["policy"]
    )
    changed["normalized_request"]["comparison"]["policy_digest"] = digest(
        changed["policy"]
    )
    changed["normalized_request"]["comparison"]["subject"]["run_digest"] = digest(
        changed["subject"]
    )
    changed["request_digest"] = digest(changed["normalized_request"])
    kwargs.update(
        expected_subject_run=digest(changed["subject"]),
        expected_request_digest=changed["request_digest"],
    )
    kwargs["policy_path"].write_bytes(canonical_json_bytes(changed["policy"]))
    new_pack = pack.parent / "adverse"
    publish_captured_evidence(new_pack, **changed)
    result = verification.verify_captured_evidence(new_pack, **kwargs)
    assert result["ok"] is False and result["decision"] == decision
    authenticated = _read_receipt((new_pack, *handoff[1:]))
    assert authenticated.ok
    assert authenticated.statement["verdict"]["verification_status"] == 7
    assert authenticated.statement["scoring_assurance"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("algorithm", "other"),
        ("format", "other"),
        ("extra", True),
        ("public_key", {"encoding": "other", "value": "anything"}),
    ],
)
def test_receipt_signature_container_is_closed(handoff, field, value):
    verification.verify_captured_evidence(handoff[0], **handoff[1])
    path = handoff[1]["receipt_path"]
    receipt = json.loads(path.read_bytes())
    receipt["signature"][field] = value
    path.write_bytes(canonical_json_bytes(receipt))
    assert not _read_receipt(handoff).ok


def test_signed_rejection_cannot_claim_positive_ok_or_assurance(handoff):
    pack, kwargs, _, _, _ = handoff
    kwargs["expected_request_digest"] = "sha256:" + "0" * 64
    with pytest.raises(verification.CapturedVerificationError):
        verification.verify_captured_evidence(pack, **kwargs)
    _resign_receipt(handoff, lambda s: s["verdict"].update(ok=True))
    assert not _read_receipt(handoff).ok


def test_positive_receipt_must_match_manifest_reference_expectations(handoff):
    pack, kwargs, _, _, _ = handoff
    verification.verify_captured_evidence(pack, **kwargs)
    manifest = json.loads((pack / "manifest.json").read_bytes())
    manifest["files"]["request"]["digest"] = "sha256:" + "0" * 64
    manifest["request_digest"] = manifest["files"]["request"]["digest"]
    raw = canonical_json_bytes(manifest)
    _replace(pack / "manifest.json", raw)
    _resign_receipt(handoff, lambda s: s.update(pack_manifest_digest=contract.sha(raw)))
    assert not _read_receipt(handoff).ok


@pytest.mark.parametrize("side", ["baseline", "subject"])
@pytest.mark.parametrize(
    "fault, message, status",
    [
        ("schema", "invalid run", 4),
        ("duplicate", "duplicate record IDs", 6),
        ("projection", "input projection binding has invalid fields", 6),
        ("binding", "captured request contradicts its bound inputs", 6),
    ],
)
def test_resigned_run_keeps_schema_and_integrity_failures_distinct(
    handoff, side, fault, message, status
):
    pack, kwargs, _, key, _ = handoff
    path = pack / contract.PAYLOADS[side]
    run = json.loads(path.read_bytes())
    records = run["records"]
    if fault == "schema":
        records[0]["extra"] = True
    elif fault == "duplicate":
        records[-1]["id"] = records[0]["id"]
    elif fault == "projection":
        records[0]["context"] = {"input_projection": {}}
    else:
        records[0]["output"] = "changed after normalization"
    _replace(path, canonical_json_bytes(run))
    _rebind(pack, key)
    with contract.captured_snapshot(pack) as snapshot:
        with pytest.raises(contract.CapturedContractError, match=message) as failure:
            contract.load_payloads(snapshot)
    assert failure.value.exit_code == status
    with pytest.raises(verification.CapturedVerificationError) as error:
        verification.verify_captured_evidence(pack, **kwargs)
    assert error.value.exit_code == status
    _assert_rejection_receipt(handoff, status=status, replay_status="not_started")


def test_stable_schema_rejection_has_status_four_receipt(handoff):
    pack, kwargs, _, _, _ = handoff
    path = pack / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["extra"] = True
    _replace(path, canonical_json_bytes(manifest))
    with pytest.raises(verification.CapturedVerificationError) as error:
        verification.verify_captured_evidence(pack, **kwargs)
    assert error.value.exit_code == 4
    _assert_rejection_receipt(handoff, status=4, replay_status="not_started")


@pytest.mark.parametrize(
    "error,reason",
    [
        (OSError("disk failed"), "verification_io_error"),
        (RuntimeError("bug"), "verification_internal_error"),
        (ValueError("unexpected bug"), "verification_internal_error"),
    ],
)
def test_replay_operational_errors_never_issue_rejection_receipts(
    handoff, monkeypatch, error, reason
):
    monkeypatch.setattr(verification, "_score_plan", Mock(side_effect=error))
    with pytest.raises(verification.CapturedVerificationIncomplete, match=reason):
        verification.verify_captured_evidence(handoff[0], **handoff[1])
    assert not handoff[1]["receipt_path"].exists()


def test_deterministic_replay_failure_issues_failed_rejection(handoff, monkeypatch):
    monkeypatch.setattr(
        verification,
        "_score_plan",
        Mock(side_effect=EvaluationRecordsError("reference is invalid")),
    )
    with pytest.raises(verification.CapturedVerificationError, match="replay failed"):
        verification.verify_captured_evidence(handoff[0], **handoff[1])
    _assert_rejection_receipt(handoff, status=6, replay_status="failed")


@pytest.mark.parametrize("budget", [0, -1, True, "100", 1.5])
def test_work_refusal_precedes_scoring_and_never_issues_receipt(
    handoff, monkeypatch, budget
):
    forbidden = Mock(side_effect=AssertionError("scoring on refused work"))
    monkeypatch.setattr(verification, "_score_plan", forbidden)
    with pytest.raises(verification.CapturedVerificationIncomplete):
        verification.verify_captured_evidence(
            handoff[0], **{**handoff[1], "max_bootstrap_draws": budget}
        )
    forbidden.assert_not_called()
    assert not handoff[1]["receipt_path"].exists()


def test_unsupported_unicode_environment_is_incomplete_not_corruption(
    handoff, monkeypatch
):
    pack, kwargs, _, _, _ = handoff
    monkeypatch.setattr(verification.unicodedata, "unidata_version", "0.0.0")
    scorer = Mock(side_effect=AssertionError("unsupported environment scored"))
    monkeypatch.setattr(verification, "_score_plan", scorer)
    with pytest.raises(
        verification.CapturedVerificationIncomplete,
        match="unsupported_scoring_environment",
    ):
        verification.verify_captured_evidence(pack, **kwargs)
    scorer.assert_not_called()
    assert not kwargs["receipt_path"].exists()
    rendered = render_evidence(pack)
    assert isinstance(rendered, EvidenceReportV2)
    assert "Not performed by report" in rendered.text


def test_read_io_failure_has_no_integrity_finding(handoff, monkeypatch):
    original = contract._read_at

    def fail(parent, name, limit):
        if name == "baseline.json":
            raise OSError("read failed")
        return original(parent, name, limit)

    monkeypatch.setattr(contract, "_read_at", fail)
    with pytest.raises(
        verification.CapturedVerificationIncomplete, match="verification_io_error"
    ):
        verification.verify_captured_evidence(handoff[0], **handoff[1])
    assert not handoff[1]["receipt_path"].exists()


@pytest.mark.parametrize("target", ["inside", "symlink", "exists"])
def test_receipt_destination_rejects_unsafe_or_existing_target(handoff, target):
    pack, kwargs, _, _, _ = handoff
    if target == "inside":
        kwargs["receipt_path"] = pack / "receipt.json"
    elif target == "symlink":
        alias = pack.parent / "alias"
        alias.symlink_to(pack, target_is_directory=True)
        kwargs["receipt_path"] = alias / "receipt.json"
    else:
        kwargs["receipt_path"].write_bytes(b"keep")
    with pytest.raises(verification.CapturedVerificationIncomplete):
        verification.verify_captured_evidence(pack, **kwargs)
    assert not (pack / "receipt.json").exists()
    if target == "exists":
        assert kwargs["receipt_path"].read_bytes() == b"keep"


def test_atomic_receipt_failure_leaves_no_partial_or_positive_file(
    handoff, monkeypatch
):
    original = os.fsync

    def fail_directory(fd):
        import stat

        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("directory fsync failed")
        original(fd)

    monkeypatch.setattr(contract.os, "fsync", fail_directory)
    with pytest.raises(
        verification.CapturedVerificationIncomplete, match="publication_failed"
    ):
        verification.verify_captured_evidence(handoff[0], **handoff[1])
    assert not handoff[1]["receipt_path"].exists()
    assert not list(handoff[0].parent.glob(".captured-*"))


def test_atomic_receipt_parent_replacement_does_not_risk_foreign_output(
    handoff, monkeypatch
):
    pack, kwargs, _, _, _ = handoff
    output = pack.parent / "output"
    output.mkdir()
    kwargs["receipt_path"] = output / "receipt.json"
    original = atomic_file._rename_no_replace
    renamed = pack.parent / "moved-output"

    def replace(**kwargs):
        result = original(**kwargs)
        output.rename(renamed)
        output.mkdir()
        return result

    monkeypatch.setattr(atomic_file, "_rename_no_replace", replace)
    with pytest.raises(
        verification.CapturedVerificationIncomplete, match="publication_failed"
    ):
        verification.verify_captured_evidence(pack, **kwargs)
    assert (renamed / "receipt.json").is_file()
    assert not kwargs["receipt_path"].exists()
    assert not list(renamed.glob(".invarlock-write-*"))
