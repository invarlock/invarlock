from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

import invarlock.evidence_pack_publication as evidence_pack_publication
from invarlock.evidence_pack_contract import sha256_digest
from invarlock.evidence_pack_support import EvidencePackStatus
from invarlock.evidence_verification import (
    EvidenceVerificationError,
    verify_evidence,
)
from tests.evidence_packs.test_evidence_pack import _publish


def _verifier_key(tmp_path: Path) -> Path:
    path = tmp_path / "verifier-key.pem"
    key = ed25519.Ed25519PrivateKey.generate()
    path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    path.chmod(0o600)
    return path


def _verify_kwargs(
    tmp_path: Path,
    *,
    delta_min_pp: float = -100.0,
) -> tuple[Path, dict[str, object]]:
    pack, policy, signer, runtimes, _evidence_key, arguments = _publish(
        tmp_path, delta_min_pp=delta_min_pp
    )
    baseline = arguments["baseline"]
    subject = arguments["subject"]
    dataset = arguments["dataset"]
    return pack, {
        "policy_path": policy,
        "expected_baseline_artifact": baseline.digest,
        "expected_subject_artifact": subject.digest,
        "expected_schedule": dataset.digest,
        "expected_baseline_runtime": runtimes["baseline"],
        "expected_subject_runtime": runtimes["subject"],
        "expected_signer": signer,
        "expected_request_digest": sha256_digest((pack / "request.json").read_bytes()),
        "receipt_path": tmp_path / "verification.receipt.json",
        "verifier_signing_key_path": _verifier_key(tmp_path),
        "verifier_identity": "invarlock-verifier/release",
    }


@pytest.mark.parametrize("version", [1, 2])
def test_signed_retired_comparison_has_no_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: int
) -> None:
    original = evidence_pack_publication.build_comparison_report

    def retired_report(**kwargs: Any) -> dict[str, Any]:
        report = original(**kwargs)
        report["format"] = f"invarlock/comparison-report-v{version}"
        return report

    monkeypatch.setattr(
        evidence_pack_publication, "build_comparison_report", retired_report
    )
    pack, kwargs = _verify_kwargs(tmp_path)
    with pytest.raises(
        EvidenceVerificationError, match="comparison-report-v3"
    ) as caught:
        verify_evidence(pack, **kwargs)  # type: ignore[arg-type]

    error = caught.value
    assert error.exit_code == EvidencePackStatus.FORMAT
    assert not error.payload["integrity_ok"]
    assert not error.payload["reports_verified"]
    assert error.payload["policy_verdict"] is None
    assert error.receipt_path is None
    assert not error.payload.get("signed_receipt")
    assert not Path(kwargs["receipt_path"]).exists()


def test_independent_verification_user_journey_emits_a_signed_external_receipt(
    tmp_path: Path,
) -> None:
    pack, kwargs = _verify_kwargs(tmp_path)

    verified = verify_evidence(pack, **kwargs)  # type: ignore[arg-type]

    receipt = Path(kwargs["receipt_path"])
    assert verified.evidence_path == pack.resolve()
    assert verified.receipt_path == receipt.resolve()
    assert receipt.is_file()
    assert verified.payload["ok"] is True
    assert verified.payload["pack"] == pack.name
    assert verified.payload["signed_receipt"] == receipt.name
    receipt_payload = json.loads(receipt.read_text(encoding="utf-8"))
    assert (
        verified.payload["pack_manifest_digest"]
        == receipt_payload["statement"]["pack_manifest_digest"]
    )
    assert "policy_path" not in verified.payload["anchors"]
    assert str(tmp_path) not in verified.as_json()
    assert verified.payload["verifier_identity"] == "invarlock-verifier/release"
    assert "Evidence:" in verified.summary
    assert "Comparison: single-comparison" in verified.summary
    assert "Evidence signer:" in verified.summary
    assert "Verifier signer:" in verified.summary
    assert "Receipt:" in verified.summary
    assert '"ok":true' in verified.as_json()


def test_generic_verification_leaves_signer_role_separation_to_the_caller(
    tmp_path: Path,
) -> None:
    pack, policy, signer, runtimes, evidence_key, arguments = _publish(tmp_path)
    baseline = arguments["baseline"]
    subject = arguments["subject"]
    dataset = arguments["dataset"]

    receipt = tmp_path / "same-signer.receipt.json"
    verified = verify_evidence(
        pack,
        policy_path=policy,
        expected_baseline_artifact=baseline.digest,
        expected_subject_artifact=subject.digest,
        expected_schedule=dataset.digest,
        expected_baseline_runtime=runtimes["baseline"],
        expected_subject_runtime=runtimes["subject"],
        expected_signer=signer,
        expected_request_digest=sha256_digest((pack / "request.json").read_bytes()),
        receipt_path=receipt,
        verifier_signing_key_path=evidence_key,
        verifier_identity="invarlock-verifier/release",
    )

    assert verified.receipt_path == receipt.resolve()
    assert receipt.is_file()


def test_failed_policy_is_reported_after_signing_the_verification_receipt(
    tmp_path: Path,
) -> None:
    pack, kwargs = _verify_kwargs(tmp_path, delta_min_pp=-10.0)

    with pytest.raises(EvidenceVerificationError) as caught:
        verify_evidence(pack, **kwargs)  # type: ignore[arg-type]

    assert caught.value.exit_code == int(EvidencePackStatus.REPORTS)
    assert caught.value.payload["integrity_ok"] is True
    assert caught.value.payload["policy_verdict"] == "fail"
    assert Path(kwargs["receipt_path"]).is_file()
    assert '"ok":false' in caught.value.as_json()


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"policy_path": None}, "independent policy is required"),
        ({"expected_baseline_artifact": None}, "baseline artifact anchor"),
        ({"expected_subject_artifact": ""}, "subject artifact anchor"),
        ({"expected_schedule": None}, "schedule anchor"),
        ({"expected_baseline_runtime": None}, "baseline runtime anchor"),
        ({"expected_subject_runtime": ""}, "subject runtime anchor"),
        ({"expected_signer": None}, "evidence signer"),
        ({"receipt_path": None}, "receipt destination"),
        ({"verifier_signing_key_path": None}, "signing key is required"),
        ({"verifier_identity": " "}, "verifier identity"),
    ],
)
def test_verification_requires_every_independent_root(
    tmp_path: Path, mutation: dict[str, object], message: str
) -> None:
    pack, kwargs = _verify_kwargs(tmp_path)
    kwargs.update(mutation)

    with pytest.raises(EvidenceVerificationError, match=message):
        verify_evidence(pack, **kwargs)  # type: ignore[arg-type]


def test_verification_rejects_unsafe_evidence_policy_key_and_receipt_paths(
    tmp_path: Path,
) -> None:
    pack, kwargs = _verify_kwargs(tmp_path)
    evidence_link = tmp_path / "evidence-link"
    evidence_link.symlink_to(pack, target_is_directory=True)
    with pytest.raises(EvidenceVerificationError, match="real directory"):
        verify_evidence(evidence_link, **kwargs)  # type: ignore[arg-type]

    policy = Path(kwargs["policy_path"])
    policy_link = tmp_path / "policy-link.json"
    policy_link.symlink_to(policy)
    with pytest.raises(EvidenceVerificationError, match="real regular file"):
        verify_evidence(
            pack,
            **{**kwargs, "policy_path": policy_link},  # type: ignore[arg-type]
        )

    key = Path(kwargs["verifier_signing_key_path"])
    key_link = tmp_path / "key-link.pem"
    key_link.symlink_to(key)
    with pytest.raises(EvidenceVerificationError, match="real regular file"):
        verify_evidence(
            pack,
            **{**kwargs, "verifier_signing_key_path": key_link},  # type: ignore[arg-type]
        )

    with pytest.raises(EvidenceVerificationError, match="outside"):
        verify_evidence(
            pack,
            **{**kwargs, "receipt_path": pack / "receipt.json"},  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("policy_path", "independent policy"),
        (
            "verifier_signing_key_path",
            "verifier Ed25519 signing key",
        ),
    ],
)
def test_file_backed_trust_material_must_remain_outside_submitted_evidence(
    tmp_path: Path,
    field: str,
    message: str,
) -> None:
    pack, kwargs = _verify_kwargs(tmp_path)
    kwargs[field] = pack / "manifest.json"

    with pytest.raises(
        EvidenceVerificationError,
        match=rf"{message} must remain outside",
    ):
        verify_evidence(pack, **kwargs)  # type: ignore[arg-type]


def test_verification_maps_receipt_write_failure_to_public_error(
    tmp_path: Path,
) -> None:
    pack, kwargs = _verify_kwargs(tmp_path)
    receipt = Path(kwargs["receipt_path"])
    receipt.write_text("caller-owned\n", encoding="utf-8")

    with pytest.raises(EvidenceVerificationError, match="already exists") as caught:
        verify_evidence(pack, **kwargs)  # type: ignore[arg-type]

    assert caught.value.exit_code == 2
    assert caught.value.payload["errors"] == [str(caught.value)]


def test_verification_error_default_payload_is_stable_json() -> None:
    error = EvidenceVerificationError("unsafe evidence")

    assert error.exit_code == 2
    assert error.payload == {
        "format_version": "invarlock/evidence-verification-error-v1",
        "ok": False,
        "errors": ["unsafe evidence"],
        "warnings": [],
    }
    assert error.as_json() == (
        '{"errors":["unsafe evidence"],'
        '"format_version":"invarlock/evidence-verification-error-v1",'
        '"ok":false,"warnings":[]}'
    )


def test_captured_policy_and_key_bytes_do_not_require_live_paths(
    tmp_path: Path,
) -> None:
    pack, kwargs = _verify_kwargs(tmp_path)
    policy_bytes = Path(kwargs["policy_path"]).read_bytes()
    key_bytes = Path(kwargs["verifier_signing_key_path"]).read_bytes()
    kwargs.update(
        {
            "policy_path": None,
            "policy_bytes": policy_bytes,
            "verifier_signing_key_path": None,
            "verifier_signing_key_bytes": key_bytes,
        }
    )

    verified = verify_evidence(pack, **kwargs)  # type: ignore[arg-type]

    assert verified.payload["ok"] is True
    assert Path(kwargs["receipt_path"]).is_file()


def test_captured_bytes_do_not_reopen_or_validate_source_label_paths(
    tmp_path: Path,
) -> None:
    pack, kwargs = _verify_kwargs(tmp_path)
    policy_bytes = Path(kwargs["policy_path"]).read_bytes()
    key_bytes = Path(kwargs["verifier_signing_key_path"]).read_bytes()
    # Captured bytes are already the caller's authenticated trust material. The
    # optional paths are labels only in this mode and must not be reopened.
    kwargs.update(
        {
            "policy_path": pack / "captured-policy-label.json",
            "policy_bytes": policy_bytes,
            "verifier_signing_key_path": pack / "captured-key-label.pem",
            "verifier_signing_key_bytes": key_bytes,
        }
    )

    verified = verify_evidence(pack, **kwargs)  # type: ignore[arg-type]

    assert verified.payload["ok"] is True
    assert Path(kwargs["receipt_path"]).is_file()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"policy_bytes": "{}"}, "policy bytes must be exact bytes"),
        (
            {"verifier_signing_key_bytes": "private-key"},
            "signing key bytes must be exact bytes",
        ),
        (
            {"policy_bytes": b"x" * (4 * 1024 * 1024 + 1)},
            "size limit",
        ),
        ({"policy_bytes": b"not-json"}, "not valid JSON"),
    ],
)
def test_captured_trust_material_rejects_wrong_type_size_and_format(
    tmp_path: Path, overrides: dict[str, object], message: str
) -> None:
    pack, kwargs = _verify_kwargs(tmp_path)
    kwargs.update(overrides)

    with pytest.raises(EvidenceVerificationError, match=message):
        verify_evidence(pack, **kwargs)  # type: ignore[arg-type]
