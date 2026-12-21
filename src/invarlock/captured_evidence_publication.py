"""Atomic publication for the first captured-evaluation evidence handoff."""

from __future__ import annotations

import hashlib
import os
import secrets
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import Any, NamedTuple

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


def _close_descriptor(descriptor: int) -> None:
    # Never retry an uncertain close. The descriptor may already be reused.
    with suppress(OSError):
        os.close(descriptor)


def _own(opened: ExitStack, descriptor: int) -> int:
    """Close each staging descriptor once, after publication or rollback."""
    opened.callback(_close_descriptor, descriptor)
    return descriptor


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


class _Stage(NamedTuple):
    parent: int
    name: str
    descriptor: int

    def bound(self) -> bool:
        """A moved stage may already be published after a failed rename check."""
        named = os.stat(self.name, dir_fd=self.parent, follow_symlinks=False)
        retained = os.fstat(self.descriptor)
        return (named.st_dev, named.st_ino) == (retained.st_dev, retained.st_ino)

    @contextmanager
    def child(self, name: str) -> Iterator[int]:
        """Own one new child through the write and any rollback."""
        os.mkdir(name, mode=0o700, dir_fd=self.descriptor)
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        try:
            child = os.open(name, flags, dir_fd=self.descriptor)
        except OSError:
            # Reacquire an empty directory only to clean up a failed first open.
            with suppress(OSError):
                retry = os.open(name, flags, dir_fd=self.descriptor)
                try:
                    self.remove_child(name, retry)
                finally:
                    os.close(retry)
            raise
        try:
            yield child
        except BaseException:
            self.remove_child(name, child)
            raise
        finally:
            with suppress(OSError):
                os.close(child)

    def remove_child(self, name: str, child: int) -> None:
        with suppress(OSError):
            if self.bound():
                _remove_empty_bound_directory(self.descriptor, name, child)


def _discard_payloads(
    stage: _Stage,
    directories: dict[str, int],
    created: dict[str, int],
) -> None:
    """Best-effort bounded cleanup through descriptors owned by this attempt.

    Never recursively traverse a staged pathname: it may now name another tree.
    Same-user mutation within the retained directories remains a trust boundary.
    """
    if not stage.bound():
        return
    for filename, payload_fd in created.items():
        path = Path(filename)
        descriptor = _file_parent(stage.descriptor, directories, path)
        with suppress(OSError):
            current = os.stat(path.name, dir_fd=descriptor, follow_symlinks=False)
            if entry_identity(current) == entry_identity(os.fstat(payload_fd)):
                os.unlink(path.name, dir_fd=descriptor)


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
        created[name] = _own(resources, descriptor)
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


def _populate_and_publish(
    stage: _Stage, destination: Path, files: dict[str, bytes], opened: ExitStack
) -> None:
    created: dict[str, int] = {}
    with (
        stage.child("inputs") as inputs,
        stage.child("records") as records,
        stage.child("reports") as reports,
    ):
        directories = {"inputs": inputs, "records": records, "reports": reports}
        try:
            _write_staged_files(stage.descriptor, directories, files, created, opened)
            publish_directory_no_replace(
                destination.parent / stage.name,
                destination,
                expected_source_fd=stage.descriptor,
                expected_source_parent_fd=stage.parent,
            )
        except BaseException:
            with suppress(OSError):
                _discard_payloads(stage, directories, created)
            raise


def _publish_files(
    destination: Path, files: dict[str, bytes], opened: ExitStack
) -> None:
    """Verify both original names before renaming through retained descriptors."""
    name = ".captured-evidence-" + secrets.token_hex(16)
    stage: _Stage | None = None
    try:
        with secure_directory(destination.parent, create=True) as parent:
            retained_parent = _own(opened, os.dup(parent))
            os.mkdir(name, mode=0o700, dir_fd=parent)
            with secure_directory(destination.parent / name) as directory:
                try:
                    stage = _Stage(
                        retained_parent, name, _own(opened, os.dup(directory))
                    )
                except OSError:
                    with suppress(OSError):
                        _remove_empty_bound_directory(parent, name, directory)
                    raise
        _populate_and_publish(stage, destination, files, opened)
    except BaseException:
        if stage is not None:
            with suppress(OSError):
                _remove_empty_bound_directory(stage.parent, name, stage.descriptor)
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
