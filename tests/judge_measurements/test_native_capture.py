"""Native answers retain and replay the exact provider evidence boundary."""

import base64
import copy
import json
from html import unescape

import pytest

from invarlock.evidence_pack_contract import canonical_json_bytes, sha256_digest
from tests.judge_measurements._support_native import _capture, _publication


def test_capture_replays_exact_bytes_and_deterministic_answers(tmp_path):
    from invarlock.judge_measurements.native_capture import validate_native_capture

    capture = _capture(tmp_path)
    first = validate_native_capture(capture)
    assert first == validate_native_capture(json.loads(json.dumps(capture)))
    assert first[0]["records"][0]["output"] == "A"
    assert first[0]["source"]["name"] == "invarlock-native-judge"
    assert first[0]["source_digest"] == sha256_digest(
        canonical_json_bytes(capture, newline=False)
    )


@pytest.mark.parametrize(
    "field",
    [
        "run_report",
        "runtime_manifest",
        "runtime_config",
        "artifact_identity",
        "provider_receipt",
        "scoring_observation",
    ],
)
def test_capture_rejects_tampered_original_side_bytes(tmp_path, field):
    from invarlock.judge_measurements.native_capture import validate_native_capture

    capture = _capture(tmp_path)
    capture["baseline"][field] = base64.b64encode(b"{}").decode()
    with pytest.raises(ValueError):
        validate_native_capture(capture)


def test_capture_rejects_policy_schedule_and_request_substitution(tmp_path):
    from invarlock.judge_measurements.native_capture import validate_native_capture

    capture = _capture(tmp_path)
    for mutate in (
        lambda c: c["recipe"].update(extra=True),
        lambda c: c.update(policy_base64=base64.b64encode(b"{}").decode()),
        lambda c: c["schedule"]["records"][0].update(expected_output="C"),
        lambda c: c["normalized_request"]["comparison"]["baseline"]["runtime"].update(
            provider="other"
        ),
        lambda c: c.update(unrecognized=True),
    ):
        changed = copy.deepcopy(capture)
        mutate(changed)
        with pytest.raises(ValueError):
            validate_native_capture(changed)


def test_native_publication_replay_and_receipt_retain_capture(tmp_path, monkeypatch):
    import socket

    from invarlock.judge_measurements.acceptance import verify_judge_evidence
    from invarlock.judge_measurements.evidence import (
        object_sha256,
        replay_judge_evidence,
    )
    from invarlock.judge_measurements.reporting import _snapshot
    from tests.judge_measurements.support import _write

    publication = _publication(tmp_path)
    recipient = {
        "format": "invarlock/judge-measurement-recipient-policy-v1",
        "decision_scope": publication.envelope["decision_scope"],
        "intended_subject": publication.envelope["intended_subject"],
        "required_metric_name": "factual-correctness",
        "trusted_signer": {
            key: publication.envelope["signer"][key]
            for key in ("identity", "public_key_sha256")
        },
        "bindings": publication.envelope["bindings"],
        "required_decision": "pass",
    }
    policy_path = tmp_path / "recipient.json"
    _write(policy_path, recipient)
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda *_a, **_k: pytest.fail("network during replay"),
    )
    assert replay_judge_evidence(publication.path).envelope == publication.envelope
    result = verify_judge_evidence(publication.path, recipient_policy_path=policy_path)
    assert result.verified and result.authenticated and result.replayed, result.errors
    capture = json.loads((publication.path / "native_capture.json").read_text())
    assert result.to_dict()["bindings"]["native_capture_sha256"] == object_sha256(
        capture
    )
    assert _snapshot(publication.path)[1]["native_capture"] == capture

    from invarlock.judge_measurements.acceptance import (
        verify_signed_judge_verification_receipt,
        write_signed_judge_verification_receipt,
    )
    from tests.judge_measurements.support import _verifier_key_path

    receipt_path = tmp_path / "receipt.json"
    fingerprint = write_signed_judge_verification_receipt(
        publication.path,
        result,
        receipt_path,
        recipient_policy_path=policy_path,
        verifier_identity="recipient",
        verifier_signing_key_path=_verifier_key_path(tmp_path),
    )
    verified = verify_signed_judge_verification_receipt(
        receipt_path,
        expected_verifier_identity="recipient",
        expected_verifier_fingerprint=fingerprint,
        expected_recipient_policy_sha256=object_sha256(recipient),
    )
    assert verified.ok, verified.errors
    assert verified.result.to_dict()["bindings"][
        "native_capture_sha256"
    ] == object_sha256(capture)


def test_native_capture_cannot_be_stripped_or_replaced(tmp_path):
    from invarlock.judge_measurements.evidence import (
        JudgeEvidenceError,
        replay_judge_evidence,
    )
    from tests.judge_measurements.support import _write

    publication = _publication(tmp_path)
    capture_path = publication.path / "native_capture.json"
    capture_path.unlink()
    with pytest.raises((OSError, ValueError)):
        replay_judge_evidence(publication.path)
    envelope = copy.deepcopy(publication.envelope)
    del envelope["bindings"]["native_capture_sha256"]
    _write(publication.path / "envelope.json", envelope)
    with pytest.raises(JudgeEvidenceError, match="require their original capture"):
        replay_judge_evidence(publication.path)


def test_native_replay_rejects_resigned_tampered_capture(tmp_path):
    from invarlock.judge_measurements.evidence import (
        object_sha256,
        replay_judge_evidence,
    )
    from tests.judge_measurements.support import _write

    publication = _publication(tmp_path)
    path = publication.path / "native_capture.json"
    capture = json.loads(path.read_text())
    capture["baseline"]["runtime_config"] = base64.b64encode(b"{}").decode()
    _write(path, capture)
    # Even recomputing all direct hashes cannot replace the original provider files.
    envelope = copy.deepcopy(publication.envelope)
    envelope["bindings"]["native_capture_sha256"] = object_sha256(capture)
    _write(publication.path / "envelope.json", envelope)
    with pytest.raises(ValueError):
        replay_judge_evidence(publication.path)


def test_native_capture_retains_and_authenticates_observations(tmp_path):
    from invarlock.evidence_pack_contract import EvidenceObservation
    from invarlock.judge_measurements.native_capture import validate_native_capture

    payload = canonical_json_bytes({"runtime_note": "retained diagnostic"})
    capture = _capture(
        tmp_path,
        observations=(
            EvidenceObservation("diagnostic", "baseline", "runtime.note", payload),
        ),
    )
    assert base64.b64decode(capture["observations"][0]["payload_base64"]) == payload
    validate_native_capture(capture)
    for mutate in (
        lambda c: c["observations"][0].update(scope="subject"),
        lambda c: c["observations"][0].update(
            payload_base64=base64.b64encode(b"{}\n").decode()
        ),
        lambda c: c.update(observations=[]),
        lambda c: c["observations"].append(c["observations"][0]),
    ):
        changed = copy.deepcopy(capture)
        mutate(changed)
        with pytest.raises(ValueError):
            validate_native_capture(changed)


@pytest.mark.parametrize("artifact", ["plan.json", "analysis_policy.json"])
def test_native_capture_rejects_changed_analysis_choices(tmp_path, artifact):
    from invarlock.judge_measurements.evidence import (
        object_sha256,
        replay_judge_evidence,
    )
    from tests.judge_measurements.support import _write

    publication = _publication(tmp_path)
    path = publication.path / artifact
    value = json.loads(path.read_text())
    if artifact == "plan.json":
        value["sampling"]["case_units"][0]["unit_id"] = "changed-unit"
        binding = "plan_sha256"
    else:
        value["allowed_degradation"] = "0.1"
        binding = "analysis_policy_sha256"
    _write(path, value)
    envelope = copy.deepcopy(publication.envelope)
    envelope["bindings"][binding] = object_sha256(value)
    _write(publication.path / "envelope.json", envelope)
    with pytest.raises(ValueError, match="differs from the captured recipe"):
        replay_judge_evidence(publication.path)


def test_native_report_names_models_and_replayed_execution_provenance(tmp_path):
    from invarlock.evidence_pack_contract import EvidenceObservation
    from invarlock.judge_measurements.reporting import render_judge_evidence

    publication = _publication(
        tmp_path,
        observations=(
            EvidenceObservation(
                "diagnostic",
                "baseline",
                "runtime.note",
                canonical_json_bytes({"note": "retained"}),
            ),
        ),
    )
    markdown = tmp_path / "report.md"
    html = tmp_path / "report.html"
    report = render_judge_evidence(
        publication.path, markdown_path=markdown, html_path=html
    )
    assert not report.errors
    assert report.facts["baseline"] == "model-c.gguf"
    assert report.facts["subject"] == "model-d.gguf"
    native = report.facts["native_capture"]
    assert native["same_artifact"] is False
    assert native["same_runtime_settings"] is False
    assert report.facts["comparison"]["baseline"]["runtime"]["provider"] == "llama_cpp"
    for rendered in (markdown.read_text(), html.read_text()):
        assert "model-c.gguf" in rendered and "model-d.gguf" in rendered
        assert "Native runtime provenance" in rendered
        assert "diagnostic (baseline, runtime.note)" in unescape(rendered)
        assert "Different artifacts; different runtime settings" in rendered
        assert "does not establish model execution" not in rendered
        assert "Rate factual correctness." in rendered
        assert "example-judge" in rendered
