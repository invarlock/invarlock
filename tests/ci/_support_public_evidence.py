"""Public evidence index fixtures for signed local and external publications."""

from __future__ import annotations

import base64
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from invarlock.engine import evaluate_request_file, verify_evidence
from invarlock.evidence_pack_integrity import public_key_fingerprint

DIGEST = "sha256:" + "a" * 64


def _load() -> ModuleType:
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts" / "checks" / "check_public_evidence.py"
    spec = importlib.util.spec_from_file_location("public_evidence_audit", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_index(root: Path, **updates: object) -> None:
    payload: dict[str, object] = {
        "format_version": "invarlock/public-evidence-index-v1",
        "status": "not_created",
        "status_label": "Evidence not yet created",
        "carrier_policy": {"installed_wheel": "compact_index_only"},
        "evidence_count": 0,
        "evidence_file_count": 0,
        "evidence_size_bytes": 0,
        "entries": [],
    }
    payload.update(updates)
    root.mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_text("# Public evidence\n", encoding="utf-8")
    (root / "evidence_index.json").write_text(json.dumps(payload), encoding="utf-8")


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _private_key_bytes(key: ed25519.Ed25519PrivateKey) -> bytes:
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def _sign_rejection(receipt: Path, verifier_key: ed25519.Ed25519PrivateKey) -> None:
    receipt.chmod(0o644)
    receipt_value = json.loads(receipt.read_text(encoding="utf-8"))
    statement = receipt_value["statement"]
    statement["verdict"] = {
        "ok": False,
        "integrity_ok": True,
        "policy_verdict": "fail",
        "verification_status": 7,
    }
    receipt_value["signature"]["value"] = base64.b64encode(
        verifier_key.sign(_canonical_json_bytes(statement))
    ).decode("ascii")
    receipt.write_bytes(_canonical_json_bytes(receipt_value))


def _index_local_publication(
    module: ModuleType, root: Path, pack: Path, receipt: Path
) -> None:
    entry_root = pack.parent
    (entry_root / "evidence.meta.json").write_text(
        json.dumps(
            {
                "format_version": "invarlock/public-evidence-meta-v1",
                "summary": "Authenticated example comparison",
                "artifact_paths": {
                    "evidence_pack": "evidence",
                    "verification_receipt": "verification.receipt.json",
                },
            }
        ),
        encoding="utf-8",
    )
    pack_summary = module._artifact_summary(pack, source_root=root)
    receipt_summary = module._artifact_summary(receipt, source_root=root)
    _write_index(
        root,
        status="available",
        status_label="Evidence available",
        evidence_count=1,
        evidence_file_count=pack_summary["file_count"] + 1,
        evidence_size_bytes=(
            pack_summary["size_bytes"] + receipt_summary["size_bytes"]
        ),
        entries=[
            {
                "slug": "local",
                "path": "public_evidence/evidence/local",
                "evidence_class": "signed_evidence_pack",
                "summary": "Local evidence",
                "artifacts": {
                    "evidence_pack": pack_summary,
                    "verification_receipt": receipt_summary,
                },
            }
        ],
    )


def _write_local_publication(
    module: ModuleType,
    root: Path,
    *,
    successful_receipt: bool = True,
) -> tuple[Path, Path]:
    repository = Path(__file__).resolve().parents[2]
    evaluation = root.parent / "evaluation"
    evaluation.mkdir(parents=True)
    for directory in ("inputs", "policy", "import"):
        shutil.copytree(repository / "examples" / directory, evaluation / directory)
    shutil.copy2(repository / "examples" / "request.yaml", evaluation / "request.yaml")
    evidence_signing_key = ed25519.Ed25519PrivateKey.generate()
    evidence_signing_key_path = evaluation / "evidence-signer.pem"
    evidence_signing_key_path.write_bytes(_private_key_bytes(evidence_signing_key))
    evidence_signing_key_path.chmod(0o600)
    evaluated = evaluate_request_file(
        evaluation / "request.yaml",
        signing_key_path=evidence_signing_key_path,
    )

    entry_root = root / "evidence" / "local"
    pack = entry_root / "evidence"
    entry_root.mkdir(parents=True)
    shutil.copytree(evaluated.evidence_path, pack)
    verifier_key = ed25519.Ed25519PrivateKey.generate()
    verifier_key_path = root.parent / "verifier.pem"
    verifier_key_path.write_bytes(_private_key_bytes(verifier_key))
    verifier_key_path.chmod(0o600)
    receipt = entry_root / "verification.receipt.json"
    expected_inputs = {
        role: json.loads(
            (pack / "inputs" / f"{role}.json").read_text(encoding="utf-8")
        )["digest"]
        for role in ("baseline", "subject", "dataset")
    }
    verify_evidence(
        pack,
        policy_path=evaluation / "policy" / "acceptance.json",
        expected_baseline_artifact=expected_inputs["baseline"],
        expected_subject_artifact=expected_inputs["subject"],
        expected_schedule=expected_inputs["dataset"],
        expected_baseline_runtime="sha256:" + "1" * 64,
        expected_subject_runtime="sha256:" + "2" * 64,
        expected_signer=public_key_fingerprint(evidence_signing_key.public_key()),
        receipt_path=receipt,
        verifier_signing_key_path=verifier_key_path,
        verifier_identity="tests.public-evidence-audit",
    )
    if not successful_receipt:
        _sign_rejection(receipt, verifier_key)
    _index_local_publication(module, root, pack, receipt)
    return pack, receipt


def _valid_receipt_anchors() -> dict[str, object]:
    return {
        "policy_digest": DIGEST,
        "artifact_digests": {"baseline": DIGEST, "subject": DIGEST},
        "schedule_digest": DIGEST,
        "runtime_digests": {"baseline": DIGEST, "subject": DIGEST},
        "pack_signer_fingerprint": DIGEST,
    }


def _write_external_publication(
    root: Path,
    *,
    pack_url: str = "https://example.com/evidence.tar.zst",
    receipt_url: str = "https://example.com/verification.receipt.json",
) -> None:
    entry = {
        "slug": "external",
        "path": "public_evidence/evidence/external",
        "evidence_class": "signed_evidence_pack",
        "summary": "External evidence",
        "artifacts": {
            "evidence_pack": {
                "kind": "directory",
                "path": "public_evidence/evidence/external/evidence",
                "file_count": 3,
                "size_bytes": 30,
                "control_hashes": {"manifest.json": DIGEST},
                "external_asset": {
                    "url": pack_url,
                    "sha256": DIGEST,
                },
            },
            "verification_receipt": {
                "kind": "file",
                "path": "public_evidence/evidence/external/verification.receipt.json",
                "size_bytes": 10,
                "sha256": DIGEST,
                "external_asset": {
                    "url": receipt_url,
                    "sha256": DIGEST,
                },
            },
        },
    }
    _write_index(
        root,
        status="available",
        status_label="Evidence available",
        evidence_count=1,
        evidence_file_count=4,
        evidence_size_bytes=40,
        entries=[entry],
    )
    (root / "evidence").mkdir()
