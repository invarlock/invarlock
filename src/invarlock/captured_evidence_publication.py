"""Atomic publication for the first captured-evaluation evidence handoff."""

from __future__ import annotations

import hashlib
import os
import secrets
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from invarlock.captured_contracts import (
    PAYLOADS,
    CapturedContractError,
    CapturedSnapshot,
    _checksum_ledger,
    check_sizes,
    load_payloads,
    manifest_signature,
    read_file,
    secure_directory,
    sha,
    validate_contract,
)
from invarlock.captured_normalization import captured_comparison_id
from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.evidence_pack_integrity import public_key_fingerprint
from invarlock.filesystem import (
    AtomicDirectoryExistsError,
    AtomicDirectoryPublicationError,
    publish_directory_no_replace,
)
from invarlock.filesystem.paths import entry_identity


@contextmanager
def _opened_directory(parent: int, name: str) -> Iterator[int]:
    """Own one descriptor for the complete surrounding publication scope."""
    descriptor = os.open(
        name,
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        dir_fd=parent,
    )
    try:
        yield descriptor
    finally:
        _close_descriptor(descriptor)


def _close_descriptor(descriptor: int) -> None:
    # Never retry an uncertain close. The descriptor may already be reused.
    with suppress(OSError):
        os.close(descriptor)


def _retain(opened: ExitStack, descriptor: int) -> int:
    duplicate = os.dup(descriptor)
    opened.callback(_close_descriptor, duplicate)
    return duplicate


def _create_child(opened: ExitStack, stage: int, name: str) -> int:
    os.mkdir(name, mode=0o700, dir_fd=stage)
    try:
        return opened.enter_context(_opened_directory(stage, name))
    except OSError:
        # A transient open failure can leave just this empty child unclaimed.
        with suppress(OSError), _opened_directory(stage, name) as child:
            _remove_empty_bound_directory(stage, name, child)
        raise


class CapturedEvidenceError(ValueError):
    """Raised when captured evidence cannot be safely published."""


def _private_key(path: Path) -> ed25519.Ed25519PrivateKey:
    try:
        key = serialization.load_pem_private_key(
            read_file(path, 65536),
            password=None,
        )
    except (OSError, TypeError, ValueError) as exc:
        raise CapturedEvidenceError(f"could not load signing key: {exc}") from exc
    if not isinstance(key, ed25519.Ed25519PrivateKey):
        raise CapturedEvidenceError("captured evidence signing key must be Ed25519")
    return key


def _remove_empty_bound_directory(parent: int, name: str, descriptor: int) -> None:
    """Check retained identity before best-effort removal of an empty entry."""
    named = os.stat(name, dir_fd=parent, follow_symlinks=False)
    opened = os.fstat(descriptor)
    if (named.st_dev, named.st_ino) == (opened.st_dev, opened.st_ino):
        os.rmdir(name, dir_fd=parent)


def _file_parent(stage: int, directories: dict[str, int], path: Path) -> int:
    return stage if path.parent == Path(".") else directories[str(path.parent)]


def _cleanup_staging(
    parent: int,
    name: str,
    stage: int,
    directories: dict[str, int],
    created: dict[str, int],
) -> None:
    """Best-effort bounded cleanup through descriptors owned by this attempt.

    Never recursively traverse a staged pathname: it may now name another tree.
    Same-user mutation within the retained directories remains a trust boundary.
    """
    # A moved stage may already be published when a post-rename check fails.
    # Leave such trees intact; cleanup only uses the retained descriptors below.
    named = os.stat(name, dir_fd=parent, follow_symlinks=False)
    opened = os.fstat(stage)
    if (named.st_dev, named.st_ino) != (opened.st_dev, opened.st_ino):
        return
    for filename, payload_fd in created.items():
        path = Path(filename)
        descriptor = _file_parent(stage, directories, path)
        with suppress(OSError):
            current = os.stat(path.name, dir_fd=descriptor, follow_symlinks=False)
            if entry_identity(current) == entry_identity(os.fstat(payload_fd)):
                os.unlink(path.name, dir_fd=descriptor)
    for directory, descriptor in directories.items():
        with suppress(OSError):
            _remove_empty_bound_directory(stage, directory, descriptor)
    with suppress(OSError):
        _remove_empty_bound_directory(parent, name, stage)


def publish_captured_evidence(
    destination: Path,
    *,
    baseline: dict[str, Any],
    subject: dict[str, Any],
    policy: dict[str, Any],
    comparison: dict[str, Any],
    request_digest: str,
    signing_key_path: Path | None,
    unsigned: bool,
    normalized_request: dict[str, Any] | None = None,
) -> Path:
    """Publish one fixed, no-clobber captured evidence directory."""
    if unsigned and signing_key_path is not None:
        raise CapturedEvidenceError("--unsigned cannot be combined with a signing key")
    if not unsigned and signing_key_path is None:
        raise CapturedEvidenceError(
            "captured evaluation requires a signing key unless unsigned mode is explicit"
        )

    payloads = {
        "baseline": canonical_json_bytes(baseline),
        "subject": canonical_json_bytes(subject),
        "policy": canonical_json_bytes(policy),
        "report": canonical_json_bytes(comparison),
    }
    digests = {role: sha(raw) for role, raw in payloads.items()}
    request = normalized_request or {
        "format": "invarlock/evaluation-request-v2-normalized",
        "execution": {"mode": "captured"},
        "comparison": {"policy_digest": digests["policy"].removeprefix("sha256:")},
    }
    payloads["request"] = canonical_json_bytes(request)
    digests["request"] = sha(payloads["request"])
    if request_digest != digests["request"]:
        raise CapturedEvidenceError("request digest does not match normalized request")
    files = {name: payloads[role] for role, name in PAYLOADS.items()}
    checksums = _checksum_ledger(
        {name: digests[role] for role, name in PAYLOADS.items()}
    )
    manifest: dict[str, Any] = {
        "format": "invarlock/evidence-pack-v2",
        "kind": "captured",
        "authentication": "unsigned_local" if unsigned else "signed",
        "comparison_id": captured_comparison_id(
            request_digest=request_digest,
            baseline_run_digest=digests["baseline"],
            subject_run_digest=digests["subject"],
            policy_digest=digests["policy"],
        ),
        "request_digest": request_digest,
        "signing_key_fingerprint": None,
        "files": {
            role: {"path": name, "digest": digests[role]}
            for role, name in PAYLOADS.items()
        },
        "checksums": "checksums.sha256",
        "checksums_sha256_digest": hashlib.sha256(checksums).hexdigest(),
    }
    key = None
    if not unsigned:
        assert signing_key_path is not None
        key = _private_key(signing_key_path)
        manifest["signing_key_fingerprint"] = public_key_fingerprint(key.public_key())
        manifest["signature"] = "manifest.signature.json"
    manifest_bytes = canonical_json_bytes(manifest)
    files["checksums.sha256"] = checksums
    files["manifest.json"] = manifest_bytes
    if key is not None:
        files["manifest.signature.json"] = canonical_json_bytes(
            manifest_signature(manifest_bytes, key)
        )

    destination = Path(destination).absolute()
    return _stage_and_publish(destination, files, manifest)


def _write_staged_files(
    stage: int,
    directories: dict[str, int],
    files: dict[str, bytes],
    created: dict[str, int],
    resources: ExitStack,
) -> None:
    """Write through retained descriptors and check directory bindings before rename."""
    for name, payload in files.items():
        path = Path(name)
        output_parent = _file_parent(stage, directories, path)
        descriptor = os.open(
            path.name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=output_parent,
        )
        resources.callback(_close_descriptor, descriptor)
        created[name] = descriptor
        with os.fdopen(descriptor, "wb", closefd=False) as handle:
            handle.write(payload)
            handle.flush()
            os.fchmod(handle.fileno(), 0o444)
            os.fsync(handle.fileno())
        os.fsync(output_parent)
    for directory, descriptor in directories.items():
        named = os.stat(directory, dir_fd=stage, follow_symlinks=False)
        if entry_identity(named) != entry_identity(os.fstat(descriptor)):
            raise CapturedEvidenceError("captured staging directory identity changed")


def _publish_files(
    destination: Path, files: dict[str, bytes], opened: ExitStack
) -> None:
    """Retain each binding until publication or rollback has finished."""
    staging = destination.parent / (".captured-evidence-" + secrets.token_hex(16))
    retained_stage: int | None = None
    directories: dict[str, int] = {}
    created: dict[str, int] = {}
    try:
        with secure_directory(destination.parent, create=True) as parent:
            retained_parent = _retain(opened, parent)
            os.mkdir(staging.name, mode=0o700, dir_fd=parent)
            with secure_directory(staging) as stage:
                try:
                    retained_stage = _retain(opened, stage)
                except OSError:
                    with suppress(OSError):
                        _remove_empty_bound_directory(parent, staging.name, stage)
                    raise
                for name in ("inputs", "records", "reports"):
                    directories[name] = _create_child(opened, stage, name)
        # Both secure contexts must verify their original names before rename.
        _write_staged_files(retained_stage, directories, files, created, opened)
        publish_directory_no_replace(
            staging,
            destination,
            expected_source_fd=retained_stage,
            expected_source_parent_fd=retained_parent,
        )
    except BaseException:
        if retained_stage is not None:
            with suppress(OSError):
                _cleanup_staging(
                    retained_parent, staging.name, retained_stage, directories, created
                )
        raise


def _stage_and_publish(
    destination: Path, files: dict[str, bytes], manifest: dict[str, Any]
) -> Path:
    try:
        check_sizes(files)
        validate_contract(manifest)
        load_payloads(CapturedSnapshot(files))
        with ExitStack() as opened:
            _publish_files(destination, files, opened)
    except AtomicDirectoryExistsError as exc:
        raise CapturedEvidenceError(
            f"captured evidence destination already exists: {destination}"
        ) from exc
    except (AtomicDirectoryPublicationError, CapturedContractError) as exc:
        raise CapturedEvidenceError(
            f"could not publish captured evidence: {exc}"
        ) from exc
    except CapturedEvidenceError:
        raise
    except OSError as exc:
        raise CapturedEvidenceError(
            f"could not publish captured evidence: {exc}"
        ) from exc
    return destination


__all__ = ["CapturedEvidenceError", "publish_captured_evidence"]
