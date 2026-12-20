from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from invarlock import evidence_receipt as receipt_module
from invarlock.evidence_pack_support import EvidencePackResult, EvidencePackStatus
from invarlock.evidence_receipt import (
    EvidenceReceiptError,
    verify_signed_verification_receipt,
    write_signed_verification_receipt,
)
from invarlock.filesystem import atomic_file
from tests.evidence_packs.test_evidence_receipt import (
    _digest,
    _input_anchor_kwargs,
    _inputs,
    _key,
    _result,
    _write,
)


def _verify(
    receipt: Path,
    pack: Path,
    policy: Path,
    runtimes: dict[str, str],
    pack_signer: str,
    verifier: str,
    **overrides: object,
):
    kwargs: dict[str, object] = {
        "policy_path": policy,
        **_input_anchor_kwargs(),
        "expected_runtime_digests": runtimes,
        "expected_pack_signer_fingerprint": pack_signer,
        "expected_verifier_identity": "invarlock-verifier/release",
        "expected_verifier_fingerprint": verifier,
    }
    kwargs.update(overrides)
    return verify_signed_verification_receipt(
        receipt,
        pack,
        **kwargs,  # type: ignore[arg-type]
    )


def _mutate_receipt(receipt: Path, mutate: object) -> None:
    receipt.chmod(0o644)
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    assert callable(mutate)
    mutate(payload)
    receipt.write_text(json.dumps(payload), encoding="utf-8")


def test_receipt_no_clobber_race_never_removes_the_other_writer_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipt = tmp_path / "receipt.json"
    real_publish = atomic_file._rename_no_replace

    def raced_publish(**kwargs):
        assert not receipt.exists()
        receipt.write_bytes(b"other writer")
        return real_publish(**kwargs)

    monkeypatch.setattr(atomic_file, "_rename_no_replace", raced_publish)

    with pytest.raises(receipt_module.EvidenceReceiptError, match="already exists"):
        receipt_module._write_no_clobber(receipt, b"ours")

    assert receipt.read_bytes() == b"other writer"


def test_receipt_writer_allows_caller_managed_signer_roles(
    tmp_path: Path,
) -> None:
    pack, policy, runtimes, _pack_signer = _inputs(tmp_path)
    verifier_key, verifier_fingerprint = _key(tmp_path, "same-signer")
    receipt = tmp_path / "receipt.json"
    result = _result(pack, policy, runtimes, verifier_fingerprint)

    written = write_signed_verification_receipt(
        pack,
        result,
        receipt,
        policy_path=policy,
        **_input_anchor_kwargs(),
        expected_runtime_digests=runtimes,
        expected_pack_signer_fingerprint=verifier_fingerprint,
        verifier_identity="invarlock-verifier/release",
        verifier_signing_key_path=verifier_key,
    )

    assert written == verifier_fingerprint
    assert receipt.is_file()


def test_receipt_writer_never_publishes_file_after_durable_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "receipt.json"
    monkeypatch.setattr(
        atomic_file.os,
        "fsync",
        lambda _descriptor: (_ for _ in ()).throw(OSError("storage failure")),
    )

    with pytest.raises(EvidenceReceiptError, match="could not write"):
        receipt_module._write_no_clobber(destination, b"partial")

    assert not destination.exists()


def test_receipt_writer_maps_destination_open_failure_without_cleanup_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "receipt.json"
    real_open = atomic_file.os.open

    def denied_open(path, flags, *args, **kwargs):
        if path == "payload":
            raise OSError("permission denied")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(atomic_file.os, "open", denied_open)
    with pytest.raises(EvidenceReceiptError, match="could not write"):
        receipt_module._write_no_clobber(destination, b"receipt")
    assert not destination.exists()


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda value: value["statement"].update(extra=True), "statement fields"),
        (lambda value: value["statement"].update(format="other"), "receipt format"),
        (
            lambda value: value["statement"].update(pack_manifest_digest="bad"),
            "manifest digest is invalid",
        ),
        (lambda value: value["signature"].update(extra=True), "signature fields"),
        (lambda value: value["signature"].update(format="other"), "signature format"),
        (lambda value: value["signature"].update(algorithm="rsa"), "algorithm"),
        (lambda value: value["statement"].update(verifier=[]), "verifier fields"),
        (lambda value: value["statement"].update(verdict=[]), "verdict fields"),
        (
            lambda value: value["statement"]["verdict"].update(ok="yes"),
            "verdict booleans",
        ),
        (
            lambda value: value["statement"]["verdict"].update(
                policy_verdict="unknown"
            ),
            "policy verdict",
        ),
        (
            lambda value: value["statement"]["verdict"].update(policy_verdict=None),
            "successful verdict is inconsistent",
        ),
        (
            lambda value: value["statement"]["verdict"].update(policy_verdict=[]),
            "policy verdict",
        ),
        (
            lambda value: value["statement"]["verdict"].update(
                verification_status=True
            ),
            "verification status",
        ),
        (
            lambda value: value["statement"]["verdict"].update(
                ok=True, integrity_ok=False
            ),
            "successful verdict is inconsistent",
        ),
        (
            lambda value: value["signature"].update(public_key=[]),
            "public key is invalid",
        ),
        (
            lambda value: value["signature"].update(value=None),
            "signature verification failed",
        ),
    ],
)
def test_receipt_verifier_rejects_every_open_or_inconsistent_signed_field(
    tmp_path: Path, mutate: object, message: str
) -> None:
    receipt, pack, policy, runtimes, pack_signer, verifier = _write(tmp_path)
    _mutate_receipt(receipt, mutate)

    result = _verify(receipt, pack, policy, runtimes, pack_signer, verifier)

    assert result.ok is False
    assert result.signed is True
    assert message in " ".join(result.errors)


def test_receipt_verifier_rejects_invalid_external_verifier_roots(
    tmp_path: Path,
) -> None:
    receipt, pack, policy, runtimes, pack_signer, verifier = _write(tmp_path)

    bad_fingerprint = _verify(
        receipt,
        pack,
        policy,
        runtimes,
        pack_signer,
        verifier,
        expected_verifier_fingerprint="invalid",
    )
    bad_identity = _verify(
        receipt,
        pack,
        policy,
        runtimes,
        pack_signer,
        verifier,
        expected_verifier_identity="identity with spaces",
    )

    assert "expected verifier fingerprint is invalid" in bad_fingerprint.errors
    assert "expected verifier identity is invalid" in " ".join(bad_identity.errors)


def test_receipt_binds_current_pack_and_policy_bytes(tmp_path: Path) -> None:
    receipt, pack, policy, runtimes, pack_signer, verifier = _write(tmp_path)
    manifest = json.loads((pack / "manifest.json").read_bytes())
    manifest["tampered"] = True
    (pack / "manifest.json").write_text(json.dumps(manifest))
    policy.write_text('{"policy":"changed"}\n', encoding="utf-8")

    result = _verify(receipt, pack, policy, runtimes, pack_signer, verifier)

    joined = " ".join(result.errors)
    assert "does not bind the supplied pack manifest" in joined
    assert "anchors do not match" in joined


def test_receipt_inside_pack_and_unsigned_diagnostic_are_never_trusted(
    tmp_path: Path,
) -> None:
    receipt, pack, policy, runtimes, pack_signer, verifier = _write(tmp_path)
    inside = pack / "verification.receipt.json"
    inside.write_bytes(receipt.read_bytes())

    result = _verify(inside, pack, policy, runtimes, pack_signer, verifier)

    assert result.ok is False
    assert "inside the evidence pack" in " ".join(result.errors)

    unsigned = tmp_path / "diagnostic.json"
    unsigned.write_text('{"ok":true}\n', encoding="utf-8")
    inputs = (unsigned, pack, policy, runtimes, pack_signer, verifier)
    diagnostic = _verify(*inputs)
    assert diagnostic.ok is False
    assert diagnostic.signed is False
    assert diagnostic.statement is None
    assert diagnostic.errors == ("signed verification receipt is required",)
    with pytest.raises(TypeError, match="require_signed"):
        _verify(*inputs, require_signed=False)


def test_receipt_loader_rejects_missing_nonobject_and_duplicate_json(
    tmp_path: Path,
) -> None:
    pack, policy, runtimes, pack_signer = _inputs(tmp_path)
    _key_path, verifier = _key(tmp_path, "verifier")

    missing = _verify(
        tmp_path / "missing.json",
        pack,
        policy,
        runtimes,
        pack_signer,
        verifier,
    )
    assert "unavailable" in " ".join(missing.errors)

    for payload, message in (("[]", "JSON object"), ('{"x":1,"x":2}', "duplicate")):
        path = tmp_path / f"{len(payload)}.json"
        path.write_text(payload, encoding="utf-8")
        result = _verify(path, pack, policy, runtimes, pack_signer, verifier)
        assert message in " ".join(result.errors)


def test_receipt_writer_rejects_invalid_key_identity_and_anchors(
    tmp_path: Path,
) -> None:
    pack, policy, runtimes, pack_signer = _inputs(tmp_path)
    key, _verifier = _key(tmp_path, "verifier")
    base = _result(pack, policy, runtimes, pack_signer)

    invalid_cases = [
        (
            {"expected_artifact_digests": {"baseline": _digest("a")}},
            "exactly",
        ),
        ({"expected_schedule_digest": "invalid"}, "schedule anchor"),
        ({"expected_runtime_digests": {"baseline": _digest("a")}}, "exactly"),
        (
            {
                "expected_runtime_digests": {
                    "baseline": "invalid",
                    "subject": _digest("b"),
                }
            },
            "sha256",
        ),
        ({"expected_pack_signer_fingerprint": "invalid"}, "pack signer"),
        ({"verifier_identity": "identity with spaces"}, "identity is invalid"),
    ]
    for index, (overrides, message) in enumerate(invalid_cases):
        kwargs: dict[str, object] = {
            "policy_path": policy,
            **_input_anchor_kwargs(),
            "expected_runtime_digests": runtimes,
            "expected_pack_signer_fingerprint": pack_signer,
            "verifier_identity": "invarlock-verifier/release",
            "verifier_signing_key_path": key,
        }
        kwargs.update(overrides)
        with pytest.raises(EvidenceReceiptError, match=message):
            write_signed_verification_receipt(
                pack,
                base,
                tmp_path / f"invalid-{index}.json",
                **kwargs,  # type: ignore[arg-type]
            )


@pytest.mark.parametrize(
    ("changes", "message"),
    (
        ({"policy_verdict": "unknown"}, "policy verdict"),
        ({"policy_verdict": []}, "policy verdict"),
        ({"policy_verdict": None}, "successful verdict is inconsistent"),
        ({"ok": "false"}, "verdict booleans"),
        ({"integrity_ok": "false"}, "verdict booleans"),
    ),
)
def test_receipt_writer_rejects_invalid_verdict(
    tmp_path: Path, changes: dict[str, object], message: str
) -> None:
    pack, policy, runtimes, pack_signer = _inputs(tmp_path)
    key, _verifier = _key(tmp_path, "verifier")
    base = _result(pack, policy, runtimes, pack_signer)
    invalid_verdict = EvidencePackResult(
        payload={**base.payload, **changes},
        status=EvidencePackStatus.OK,
        manifest_digest=base.manifest_digest,
    )
    with pytest.raises(EvidenceReceiptError, match=message):
        write_signed_verification_receipt(
            pack,
            invalid_verdict,
            tmp_path / "bad-verdict.json",
            policy_path=policy,
            **_input_anchor_kwargs(),
            expected_runtime_digests=runtimes,
            expected_pack_signer_fingerprint=pack_signer,
            verifier_identity="invarlock-verifier/release",
            verifier_signing_key_path=key,
        )


def test_receipt_writer_rejects_non_ed25519_private_key(tmp_path: Path) -> None:
    pack, policy, runtimes, pack_signer = _inputs(tmp_path)
    private_key = ec.generate_private_key(ec.SECP256R1())
    key_path = tmp_path / "ec-key.pem"
    key_path.write_bytes(
        private_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )

    with pytest.raises(EvidenceReceiptError, match="must be Ed25519"):
        write_signed_verification_receipt(
            pack,
            _result(pack, policy, runtimes, pack_signer),
            tmp_path / "receipt.json",
            policy_path=policy,
            **_input_anchor_kwargs(),
            expected_runtime_digests=runtimes,
            expected_pack_signer_fingerprint=pack_signer,
            verifier_identity="invarlock-verifier/release",
            verifier_signing_key_path=key_path,
        )


@pytest.mark.parametrize(
    ("captured", "message"),
    [
        ({"policy_bytes": "{}"}, "policy bytes must be exact bytes"),
        (
            {"policy_bytes": b"x" * (4 * 1024 * 1024 + 1)},
            "policy anchor exceeds",
        ),
        (
            {"verifier_signing_key_bytes": "private-key"},
            "signing key bytes must be exact bytes",
        ),
        (
            {"verifier_signing_key_bytes": b"x" * (64 * 1024 + 1)},
            "signing key exceeds",
        ),
        ({"verifier_signing_key_bytes": b"not-a-key"}, "could not load"),
    ],
)
def test_receipt_writer_rejects_unsafe_captured_trust_material(
    tmp_path: Path, captured: dict[str, object], message: str
) -> None:
    pack, policy, runtimes, pack_signer = _inputs(tmp_path)
    key, _verifier = _key(tmp_path, "verifier")
    kwargs: dict[str, object] = {
        "policy_path": policy,
        **_input_anchor_kwargs(),
        "expected_runtime_digests": runtimes,
        "expected_pack_signer_fingerprint": pack_signer,
        "verifier_identity": "invarlock-verifier/release",
        "verifier_signing_key_path": key,
        **captured,
    }

    with pytest.raises(EvidenceReceiptError, match=message):
        write_signed_verification_receipt(
            pack,
            _result(pack, policy, runtimes, pack_signer),
            tmp_path / "receipt.json",
            **kwargs,  # type: ignore[arg-type]
        )


def test_receipt_writer_rejects_captured_non_ed25519_private_key(
    tmp_path: Path,
) -> None:
    pack, policy, runtimes, pack_signer = _inputs(tmp_path)
    key, _verifier = _key(tmp_path, "verifier")
    private_key = ec.generate_private_key(ec.SECP256R1())
    captured_key = private_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )

    with pytest.raises(EvidenceReceiptError, match="must be Ed25519"):
        write_signed_verification_receipt(
            pack,
            _result(pack, policy, runtimes, pack_signer),
            tmp_path / "receipt.json",
            policy_path=policy,
            **_input_anchor_kwargs(),
            expected_runtime_digests=runtimes,
            expected_pack_signer_fingerprint=pack_signer,
            verifier_identity="invarlock-verifier/release",
            verifier_signing_key_path=key,
            verifier_signing_key_bytes=captured_key,
        )


@pytest.mark.parametrize(
    ("result_request", "expected_request", "message"),
    [
        (None, _digest("1"), "does not match caller request"),
        (_digest("1"), None, "unexpected request anchor"),
    ],
)
def test_receipt_writer_rejects_request_anchor_disagreement_with_result(
    tmp_path: Path,
    result_request: str | None,
    expected_request: str | None,
    message: str,
) -> None:
    pack, policy, runtimes, pack_signer = _inputs(tmp_path)
    key, _verifier = _key(tmp_path, "verifier")

    with pytest.raises(EvidenceReceiptError, match=message):
        write_signed_verification_receipt(
            pack,
            _result(pack, policy, runtimes, pack_signer, result_request),
            tmp_path / "receipt.json",
            policy_path=policy,
            **_input_anchor_kwargs(),
            expected_runtime_digests=runtimes,
            expected_pack_signer_fingerprint=pack_signer,
            expected_request_digest=expected_request,
            verifier_identity="invarlock-verifier/release",
            verifier_signing_key_path=key,
        )


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("policy_digest", _digest("0"), "policy anchor"),
        (
            "artifact_digests",
            {"baseline": _digest("0"), "subject": _digest("e")},
            "artifact anchors",
        ),
        ("schedule_digest", _digest("0"), "schedule anchor"),
        ("signer_fingerprint", _digest("0"), "signer anchor"),
        (
            "runtime_digests",
            {"baseline": _digest("0"), "subject": _digest("b")},
            "runtime anchors",
        ),
    ],
)
def test_receipt_writer_rejects_result_anchor_drift(
    tmp_path: Path,
    field: str,
    replacement: object,
    message: str,
) -> None:
    pack, policy, runtimes, pack_signer = _inputs(tmp_path)
    key, _verifier = _key(tmp_path, "verifier")
    original = _result(pack, policy, runtimes, pack_signer)
    anchors = dict(original.payload["anchors"])
    anchors[field] = replacement
    drifted = EvidencePackResult(
        payload={**original.payload, "anchors": anchors},
        status=original.status,
        manifest_digest=original.manifest_digest,
    )

    with pytest.raises(EvidenceReceiptError, match=message):
        write_signed_verification_receipt(
            pack,
            drifted,
            tmp_path / "receipt.json",
            policy_path=policy,
            **_input_anchor_kwargs(),
            expected_runtime_digests=runtimes,
            expected_pack_signer_fingerprint=pack_signer,
            verifier_identity="invarlock-verifier/release",
            verifier_signing_key_path=key,
        )


def test_v1_receipt_rejects_unexpected_independent_request_anchor(
    tmp_path: Path,
) -> None:
    receipt, pack, policy, runtimes, pack_signer, verifier = _write(tmp_path)

    result = _verify(
        receipt,
        pack,
        policy,
        runtimes,
        pack_signer,
        verifier,
        expected_request_digest=_digest("1"),
    )

    assert result.ok is False
    assert "request anchors require signed receipt format v2" in result.errors
    assert "request anchor does not match the supplied pack request" in result.errors


@pytest.mark.parametrize(
    ("reference_path", "reference_digest", "request_payload", "message"),
    [
        ("other.json", _digest("0"), None, "reference path is invalid"),
        ("request.json", _digest("0"), {}, "digest does not match manifest"),
        ("request.json", None, {"not_comparison": {}}, "comparison is invalid"),
    ],
)
def test_receipt_verifier_rejects_malformed_pack_request_binding(
    tmp_path: Path,
    reference_path: str,
    reference_digest: str | None,
    request_payload: dict[str, object] | None,
    message: str,
) -> None:
    receipt, pack, policy, runtimes, pack_signer, verifier = _write(tmp_path)
    request_bytes = b""
    if request_payload is not None:
        request_bytes = (
            json.dumps(request_payload, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        (pack / "request.json").write_bytes(request_bytes)
    digest = reference_digest or ("sha256:" + hashlib.sha256(request_bytes).hexdigest())
    (pack / "manifest.json").write_text(
        json.dumps(
            {
                "format": "invarlock/evidence-pack-v1",
                "evidence": {"request": {"path": reference_path, "digest": digest}},
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )

    result = _verify(receipt, pack, policy, runtimes, pack_signer, verifier)

    assert result.ok is False
    assert message in " ".join(result.errors)


@pytest.mark.parametrize("version", [1, 2])
def test_signed_receipt_rejects_retired_native_report(
    tmp_path: Path, version: int
) -> None:
    result = _verify(*_write(tmp_path, report_version=version))
    assert not result.ok
    assert "comparison-report-v3" in " ".join(result.errors)


def test_receipt_checks_the_bound_report_before_trusting_its_format(
    tmp_path: Path,
) -> None:
    args = _write(tmp_path, report_version=2)
    report = args[1] / "reports/evaluation.report.json"
    report.write_text('{"format":"invarlock/comparison-report-v3"}')
    result = _verify(*args)
    assert not result.ok
    assert "digest does not match manifest" in " ".join(result.errors)


@pytest.mark.parametrize(
    "broken,message",
    [
        ("pack", "manifest format"),
        ("evidence", "evidence references"),
        ("report_path", "evaluation report reference path"),
        ("list", "must be a JSON object"),
        ("symlink", "directory is unavailable or unsafe"),
    ],
)
def test_receipts_require_the_native_report_reference(
    tmp_path: Path, broken: str, message: str
) -> None:
    args = _write(tmp_path)
    pack = args[1]
    manifest_path = pack / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    entry = manifest["evidence"]["evaluation_report"]
    if broken == "pack":
        manifest["format"] = "invarlock/evidence-pack-v2"
    elif broken == "evidence":
        del manifest["evidence"]
    elif broken == "report_path":
        entry["path"] = "other.json"
    elif broken == "list":
        (pack / entry["path"]).write_bytes(b"[]")
        entry["digest"] = "sha256:" + hashlib.sha256(b"[]").hexdigest()
    else:
        outside = tmp_path / "reports"
        (pack / "reports").rename(outside)
        (pack / "reports").symlink_to(outside, target_is_directory=True)
    manifest_path.write_text(json.dumps(manifest))
    result = _verify(*args)
    assert not result.ok
    assert message in " ".join(result.errors)
