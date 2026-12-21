"""Launch settings, mount validation and isolated OCI worker commands."""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal

from invarlock._optional_runtime_profiles import OPTIONAL_RUNTIME_PROVIDER_PROFILES
from invarlock.runtime_security_helpers import (
    ALLOW_NETWORK_ENV,
    ALLOW_REMOTE_CODE_ENV,
    ALLOW_THIRD_PARTY_PLUGINS_ENV,
    CONTAINER_EXECUTION_ENV,
    RUNTIME_IMAGE_DIGEST_ENV,
    RUNTIME_IMAGE_ENV,
)

type ContainerEngine = Literal["docker", "podman"]
type EntrypointProfile = Literal["auto", "python", "nvidia"]

_CPU_LIMIT_RE = re.compile(r"^(?:0|[1-9][0-9]{0,3})(?:\.[0-9]{1,3})?$")
_NUMERIC_USER_RE = re.compile(r"^(?P<uid>[1-9][0-9]{0,9}):(?P<gid>[1-9][0-9]{0,9})$")
_GIBIBYTE = 1024**3
_DEFAULT_WORKER_CPUS = "4"
_DEFAULT_WORKER_MEMORY_MIB = 65536
_DEFAULT_WORKER_USER = "65532:65532"
_MAX_WORKER_CPUS = Decimal("4096")
_MIN_WORKER_MEMORY_MIB = 128
_MAX_WORKER_MEMORY_MIB = 4 * 1024 * 1024
_CONTAINER_STOP_SECONDS = 5
_DEFAULT_WORKER_TMPFS_GIB = 4
_MAX_WORKER_TMPFS_GIB = 64
_TENSORRT_ENGINE_COPY_FACTOR = 2
_TENSORRT_SCRATCH_RESERVE_BYTES = _GIBIBYTE

# This stdlib-only program must also run in an older selected runtime image.
# O_PATH pins mode-000 directories before chmod; no symlink target or regular
# file is chmod'ed. Only this run's output mount is writable in the helper.
_OUTPUT_CLEANUP_SCRIPT = """
import os, stat, sys
remaining = 4096
root = os.open(sys.argv[1], os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
device = os.fstat(root).st_dev
def remove_entries(parent, depth):
    global remaining
    if depth > 64:
        raise RuntimeError('worker output cleanup exceeds depth limit')
    with os.scandir(parent) as entries:
        for entry in entries:
            remaining -= 1
            if remaining < 0:
                raise RuntimeError('worker output cleanup exceeds entry limit')
            descriptor = os.open(entry.name, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC,
                                 dir_fd=parent)
            try:
                facts = os.fstat(descriptor)
                if stat.S_ISDIR(facts.st_mode):
                    if facts.st_dev != device:
                        raise RuntimeError('worker output cleanup crosses filesystem')
                    pinned = '/proc/self/fd/' + str(descriptor)
                    os.chmod(pinned, 0o700)
                    child = os.open(pinned, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
                    try:
                        remove_entries(child, depth + 1)
                    finally:
                        os.close(child)
                    os.rmdir(entry.name, dir_fd=parent)
                else:
                    os.unlink(entry.name, dir_fd=parent)
            finally:
                os.close(descriptor)
try:
    remove_entries(root, 0)
finally:
    os.close(root)
"""


class OciEvaluationError(ValueError):
    """Raised before or after an unsafe, ambiguous, or failed side launch."""


@dataclass(frozen=True)
class OciSideLaunch:
    """Caller-owned OCI binding for exactly one comparison side."""

    image_ref: str
    image_digest: str
    device: str
    entrypoint: EntrypointProfile = "auto"


def _cpu_limit(value: object) -> str:
    if not isinstance(value, str) or _CPU_LIMIT_RE.fullmatch(value) is None:
        raise OciEvaluationError(
            "runtime CPU limit must be a positive decimal with at most three places"
        )
    try:
        parsed = Decimal(value)
    except InvalidOperation as exc:  # pragma: no cover - regex excludes this
        raise OciEvaluationError("runtime CPU limit is invalid") from exc
    if parsed <= 0 or parsed > _MAX_WORKER_CPUS:
        raise OciEvaluationError(
            "runtime CPU limit must be greater than 0 and at most 4096"
        )
    return value


def _memory_limit_mib(value: object) -> int:
    if isinstance(value, bool):
        raise OciEvaluationError("runtime memory limit must be an integer MiB value")
    if isinstance(value, str):
        if re.fullmatch(r"[1-9][0-9]{0,7}", value) is None:
            raise OciEvaluationError(
                "runtime memory limit must be a canonical integer MiB value"
            )
        parsed = int(value)
    elif isinstance(value, int):
        parsed = value
    else:
        raise OciEvaluationError("runtime memory limit must be an integer MiB value")
    if not _MIN_WORKER_MEMORY_MIB <= parsed <= _MAX_WORKER_MEMORY_MIB:
        raise OciEvaluationError(
            "runtime memory limit must be between 128 and 4194304 MiB"
        )
    return parsed


def _runtime_user(value: object) -> str:
    if (
        not isinstance(value, str)
        or (match := _NUMERIC_USER_RE.fullmatch(value)) is None
    ):
        raise OciEvaluationError("runtime user must be a non-root numeric UID:GID pair")
    if (
        int(match.group("uid")) > 4_294_967_294
        or int(match.group("gid")) > 4_294_967_294
    ):
        raise OciEvaluationError(
            "runtime UID and GID must fit the portable 32-bit range"
        )
    return value


@dataclass(frozen=True)
class OciWorkerLimits:
    """Caller-owned hard limits applied independently to every side worker."""

    cpus: str = _DEFAULT_WORKER_CPUS
    memory_mib: int = _DEFAULT_WORKER_MEMORY_MIB
    user: str = _DEFAULT_WORKER_USER

    def __post_init__(self) -> None:
        object.__setattr__(self, "cpus", _cpu_limit(self.cpus))
        object.__setattr__(self, "memory_mib", _memory_limit_mib(self.memory_mib))
        object.__setattr__(self, "user", _runtime_user(self.user))


@dataclass(frozen=True)
class OciEvaluationLaunch:
    """Closed launch policy for two independently pinned runtime images."""

    engine: ContainerEngine
    baseline: OciSideLaunch
    subject: OciSideLaunch
    worker_limits: OciWorkerLimits = OciWorkerLimits()
    engine_path: str | None = None


def _mount_source(path: Path, *, label: str, directory_only: bool) -> Path:
    try:
        entry = path.lstat()
    except OSError as exc:
        raise OciEvaluationError(f"{label} is unavailable") from exc
    if not stat.S_ISDIR(entry.st_mode):
        if directory_only:
            raise OciEvaluationError(f"{label} must be a directory, not a symlink")
        if not stat.S_ISREG(entry.st_mode):
            raise OciEvaluationError(
                f"{label} must be a regular file or directory, not a symlink"
            )
    resolved = path.resolve(strict=True)
    if "," in str(resolved) or any(ord(character) < 32 for character in str(resolved)):
        raise OciEvaluationError(f"{label} path cannot be represented as an OCI mount")
    return resolved


def _directory_mount_source(path: Path, *, label: str) -> Path:
    return _mount_source(path, label=label, directory_only=True)


def _artifact_mount_source(path: Path, *, label: str) -> Path:
    return _mount_source(path, label=label, directory_only=False)


def _mount(source: Path, target: str, *, read_only: bool) -> list[str]:
    fields = ["type=bind", f"source={source}", f"target={target}"]
    if read_only:
        fields.append("readonly")
    return ["--mount", ",".join(fields)]


def _worker_readable_artifact_mount_source(
    path: Path, *, user: str, label: str
) -> Path:
    resolved = _artifact_mount_source(path, label=label)
    _assert_worker_readable(resolved, user=user, label=label)
    return resolved


def _worker_grants_read(
    entry: os.stat_result, *, uid: int, gid: int, directory: bool
) -> bool:
    if entry.st_uid == uid:
        read, search = stat.S_IRUSR, stat.S_IXUSR
    elif entry.st_gid == gid:
        read, search = stat.S_IRGRP, stat.S_IXGRP
    else:
        read, search = stat.S_IROTH, stat.S_IXOTH
    if not entry.st_mode & read:
        return False
    return not directory or bool(entry.st_mode & search)


def _assert_worker_readable(source: Path, *, user: str, label: str) -> None:
    """Reject mount sources the non-root worker user cannot read."""

    uid, _, gid = user.partition(":")
    worker_uid, worker_gid = int(uid), int(gid)
    unreadable: list[str] = []

    def visit(path: Path, *, directory: bool) -> None:
        try:
            entry = path.lstat()
        except OSError:
            unreadable.append(str(path.relative_to(source) if path != source else "."))
            return
        if stat.S_ISLNK(entry.st_mode):
            unreadable.append(str(path.relative_to(source) if path != source else "."))
            return
        if not _worker_grants_read(
            entry, uid=worker_uid, gid=worker_gid, directory=directory
        ):
            unreadable.append(str(path.relative_to(source) if path != source else "."))

    if source.is_dir():
        visit(source, directory=True)
        for root, directories, files in os.walk(source):
            for name in directories:
                visit(Path(root) / name, directory=True)
            for name in files:
                visit(Path(root) / name, directory=False)
    else:
        visit(source, directory=False)

    if unreadable:
        shown = ", ".join(sorted(unreadable)[:3])
        remainder = len(unreadable) - min(len(unreadable), 3)
        if remainder:
            shown = f"{shown} and {remainder} more"
        raise OciEvaluationError(
            f"{label} is not readable by the runtime worker user {user}: {shown}; "
            "grant world-readable permissions (for example "
            f"chmod -R a+rX {source}) or select a runtime user able to read it"
        )


def _gpu_arguments(engine: ContainerEngine, device: str) -> list[str]:
    if device == "cpu":
        return []
    index = device.split(":", 1)[1] if ":" in device else None
    if engine == "docker":
        return ["--gpus", "all" if index is None else f"device={index}"]
    return [
        "--device",
        "nvidia.com/gpu=all" if index is None else f"nvidia.com/gpu={index}",
    ]


def _worker_tmpfs_size_gib(*, provider_name: str, artifact_source: Path) -> int:
    """Size bounded worker scratch, including TensorRT engine snapshots."""

    profile = OPTIONAL_RUNTIME_PROVIDER_PROFILES.get(provider_name)
    if profile is None or profile.scratch_profile == "default":
        return _DEFAULT_WORKER_TMPFS_GIB
    source = _directory_mount_source(artifact_source, label="TensorRT engine bundle")
    total = 0
    try:
        for root, directories, files in os.walk(source, followlinks=False):
            root_path = Path(root)
            for name in (*directories, *files):
                facts = (root_path / name).lstat()
                if stat.S_ISLNK(facts.st_mode):
                    raise OciEvaluationError(
                        "TensorRT engine bundle must not contain symbolic links"
                    )
                if stat.S_ISREG(facts.st_mode):
                    total += facts.st_size
                elif not stat.S_ISDIR(facts.st_mode):
                    raise OciEvaluationError(
                        "TensorRT engine bundle contains an unsupported entry"
                    )
    except OSError as exc:
        raise OciEvaluationError(
            "TensorRT engine bundle size could not be determined"
        ) from exc
    required = total * _TENSORRT_ENGINE_COPY_FACTOR + _TENSORRT_SCRATCH_RESERVE_BYTES
    size_gib = max(
        _DEFAULT_WORKER_TMPFS_GIB,
        (required + _GIBIBYTE - 1) // _GIBIBYTE,
    )
    if size_gib > _MAX_WORKER_TMPFS_GIB:
        raise OciEvaluationError(
            "TensorRT engine bundle exceeds the bounded worker scratch capacity"
        )
    return size_gib


def _resolved_entrypoint(
    side_launch: OciSideLaunch, provider_name: str
) -> EntrypointProfile:
    if side_launch.entrypoint != "auto":
        return side_launch.entrypoint
    profile = OPTIONAL_RUNTIME_PROVIDER_PROFILES.get(provider_name)
    return profile.automatic_entrypoint if profile is not None else "python"


def _isolated_run_arguments(
    launch: OciEvaluationLaunch,
    cidfile: Path,
    *,
    pids_limit: int,
    cpus: str,
    memory_mib: int,
) -> list[str]:
    """Keep worker and cleanup isolation identical while bounding each separately."""
    return [
        launch.engine_path or launch.engine,
        "run",
        "--rm",
        "--init",
        "--pull=never",
        "--cidfile",
        str(cidfile),
        "--stop-timeout",
        str(_CONTAINER_STOP_SECONDS),
        "--network",
        "none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        str(pids_limit),
        "--cpus",
        cpus,
        "--memory",
        f"{memory_mib}m",
        "--user",
        launch.worker_limits.user,
    ]


def compose_side_worker_command(
    *,
    launch: OciEvaluationLaunch,
    side_launch: OciSideLaunch,
    provider_name: str,
    artifact_source: Path,
    support_sources: Mapping[str, Path],
    job_root: Path,
    output_root: Path | None = None,
) -> list[str]:
    """Compose one argv-only model-worker launch with no signing-key mount."""

    profile = _resolved_entrypoint(side_launch, provider_name)
    output_parent = job_root / "output-root" if output_root is None else output_root
    cidfile = job_root / "container.cid"
    if cidfile.exists() or cidfile.is_symlink():
        raise OciEvaluationError("worker container ID destination already exists")
    tmpfs_size_gib = _worker_tmpfs_size_gib(
        provider_name=provider_name,
        artifact_source=artifact_source,
    )
    worker_uid = launch.worker_limits.user.partition(":")[0]
    command = [
        *_isolated_run_arguments(
            launch,
            cidfile,
            pids_limit=1024,
            cpus=launch.worker_limits.cpus,
            memory_mib=launch.worker_limits.memory_mib,
        ),
        "--tmpfs",
        f"/tmp:rw,noexec,nosuid,nodev,size={tmpfs_size_gib}g",
        *_gpu_arguments(launch.engine, side_launch.device),
        *_mount(
            _worker_readable_artifact_mount_source(
                artifact_source,
                user=launch.worker_limits.user,
                label="side artifact",
            ),
            "/invarlock-resources/artifact",
            read_only=True,
        ),
        *_mount(job_root, "/invarlock/job", read_only=True),
        *_mount(output_parent, "/invarlock/output-root", read_only=False),
        "-e",
        f"{CONTAINER_EXECUTION_ENV}=1",
        "-e",
        f"{RUNTIME_IMAGE_ENV}={side_launch.image_ref}",
        "-e",
        f"{RUNTIME_IMAGE_DIGEST_ENV}={side_launch.image_digest}",
        "-e",
        f"{ALLOW_NETWORK_ENV}=0",
        "-e",
        f"{ALLOW_REMOTE_CODE_ENV}=0",
        "-e",
        f"{ALLOW_THIRD_PARTY_PLUGINS_ENV}=0",
        "-e",
        "HOME=/tmp",
        "-e",
        "HF_HOME=/tmp/huggingface",
        "-e",
        f"LOGNAME={worker_uid}",
        "-e",
        "TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor",
        "-e",
        "TRITON_CACHE_DIR=/tmp/triton",
        "-e",
        f"USER={worker_uid}",
    ]
    for index, (_name, source) in enumerate(sorted(support_sources.items())):
        command.extend(
            _mount(
                _worker_readable_artifact_mount_source(
                    source,
                    user=launch.worker_limits.user,
                    label="side support resource",
                ),
                f"/invarlock-resources/support-{index}",
                read_only=True,
            )
        )
    if profile == "nvidia":
        command.extend(
            [
                "--entrypoint",
                "/opt/nvidia/nvidia_entrypoint.sh",
                side_launch.image_ref,
                "/opt/invarlock/cli-venv/bin/python",
            ]
        )
    else:
        command.extend(["--entrypoint", "python", side_launch.image_ref])
    command.extend(
        ["-m", "invarlock.evaluation_side_worker", "/invarlock/job/job.json"]
    )
    return command


def _output_cleanup_command(
    root: Path,
    directory: Path,
    launch: OciEvaluationLaunch,
    side_launch: OciSideLaunch,
    provider_name: str,
) -> list[str]:
    profile = _resolved_entrypoint(side_launch, provider_name)
    executable = (
        "/opt/invarlock/cli-venv/bin/python" if profile == "nvidia" else "python"
    )
    return [
        *_isolated_run_arguments(
            launch,
            root / f"{directory.name}-cleanup.cid",
            pids_limit=32,
            cpus="1",
            memory_mib=128,
        ),
        *_mount(directory, "/invarlock/output-root", read_only=False),
        "--entrypoint",
        executable,
        side_launch.image_ref,
        "-I",
        "-S",
        "-c",
        _OUTPUT_CLEANUP_SCRIPT,
        "/invarlock/output-root",
    ]
