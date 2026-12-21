"""Digest-pinned OCI execution for independently isolated evaluation sides."""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast

from invarlock._bounded_subprocess import communicate_bounded
from invarlock._oci_commands import (
    _CONTAINER_STOP_SECONDS,
    OciEvaluationError,
    OciEvaluationLaunch,
    OciSideLaunch,
    OciWorkerLimits,
    _directory_mount_source,
    _output_cleanup_command,
    compose_side_worker_command,
)
from invarlock._oci_commands import _OUTPUT_CLEANUP_SCRIPT as _OUTPUT_CLEANUP_SCRIPT
from invarlock._oci_commands import ContainerEngine as ContainerEngine
from invarlock._oci_commands import EntrypointProfile as EntrypointProfile
from invarlock._oci_commands import _artifact_mount_source as _artifact_mount_source
from invarlock._oci_commands import _assert_worker_readable as _assert_worker_readable
from invarlock._oci_commands import _gpu_arguments as _gpu_arguments
from invarlock._oci_commands import _memory_limit_mib as _memory_limit_mib
from invarlock._oci_commands import _runtime_user as _runtime_user
from invarlock._oci_commands import _worker_grants_read as _worker_grants_read
from invarlock._oci_commands import _worker_tmpfs_size_gib as _worker_tmpfs_size_gib
from invarlock._optional_runtime_profiles import OPTIONAL_RUNTIME_PROVIDER_PROFILES
from invarlock.core.evaluation_request import (
    MAX_EVALUATION_REQUEST_BYTES,
    ComparisonSideRequest,
    EvaluationRequest,
    _load_yaml,
    _reject_include_directives,
    _validate_schema,
)
from invarlock.core.registry import CoreRegistry
from invarlock.core.runtime_provider import (
    RuntimeArtifactResources,
    RuntimeProvider,
    parse_runtime_behavioral_schedule_json,
)
from invarlock.evaluation_run import EvaluationRunResult, load_runtime_side_evidence
from invarlock.evaluation_runtime import (
    CallerRuntimeResources,
    ProviderResourceBinding,
    ResolvedRuntimeConfig,
    ResolvedRuntimeSide,
    RuntimeSideRole,
)
from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.evidence_pack_json import (
    StrictJsonError,
    parse_json_bytes,
    read_regular_file_bytes,
)
from invarlock.runtime_provider_evidence import decode_runtime_provider_receipt

CONTAINER_ENGINE_ENV = "INVARLOCK_CONTAINER_ENGINE"
RUNTIME_DEVICE_ENV = "INVARLOCK_RUNTIME_DEVICE"
BASELINE_RUNTIME_DEVICE_ENV = "INVARLOCK_BASELINE_RUNTIME_DEVICE"
SUBJECT_RUNTIME_DEVICE_ENV = "INVARLOCK_SUBJECT_RUNTIME_DEVICE"
BASELINE_RUNTIME_IMAGE_ENV = "INVARLOCK_BASELINE_RUNTIME_IMAGE"
SUBJECT_RUNTIME_IMAGE_ENV = "INVARLOCK_SUBJECT_RUNTIME_IMAGE"
BASELINE_RUNTIME_IMAGE_DIGEST_ENV = "INVARLOCK_BASELINE_RUNTIME_IMAGE_DIGEST"
SUBJECT_RUNTIME_IMAGE_DIGEST_ENV = "INVARLOCK_SUBJECT_RUNTIME_IMAGE_DIGEST"
RUNTIME_ENTRYPOINT_ENV = "INVARLOCK_RUNTIME_ENTRYPOINT"
BASELINE_RUNTIME_ENTRYPOINT_ENV = "INVARLOCK_BASELINE_RUNTIME_ENTRYPOINT"
SUBJECT_RUNTIME_ENTRYPOINT_ENV = "INVARLOCK_SUBJECT_RUNTIME_ENTRYPOINT"
RUNTIME_CPUS_ENV = "INVARLOCK_RUNTIME_CPUS"
RUNTIME_MEMORY_MIB_ENV = "INVARLOCK_RUNTIME_MEMORY_MIB"
RUNTIME_USER_ENV = "INVARLOCK_RUNTIME_USER"

_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_CUDA_DEVICE_RE = re.compile(r"^cuda(?::(0|[1-9][0-9]*))?$")
_CONTAINER_ID_RE = re.compile(r"^[0-9a-f]{12,64}$")
_BARE_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_IMAGE_INSPECT_BYTES = 1024 * 1024
_MAX_WORKER_DIAGNOSTIC_BYTES = 64 * 1024
_MAX_OUTER_WORKER_TIMEOUT_SECONDS = 24 * 60 * 60
_WORKER_TIMEOUT_ALLOWANCE_CALLS = 2
_CONTAINER_CONTROL_TIMEOUT_SECONDS = 10
_WORKER_DRAIN_JOIN_SECONDS = 0.5
_WORKER_DRAIN_POLL_SECONDS = 0.01
_WORKER_CANCELLATION_POLL_SECONDS = 0.1
_WORKER_CANCELLED_STATUS = 125
_WORKER_CANCELLED_MESSAGE = "worker cancelled after paired side failure"
_ROLES: tuple[RuntimeSideRole, RuntimeSideRole] = ("baseline", "subject")
_OUTPUT_CLEANUP_TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class _LocalImageInspection:
    """Local config identity and immutable repository-manifest identities."""

    config_id: str
    repo_digests: tuple[str, ...]


def evaluation_request_execution_mode(path: Path) -> str | None:
    """Read only the schema-validated execution discriminator for CLI dispatch."""

    try:
        payload = read_regular_file_bytes(
            Path(path),
            label="evaluation request",
            max_bytes=MAX_EVALUATION_REQUEST_BYTES,
        )
        value = _load_yaml(payload)
        _reject_include_directives(value)
        value = _validate_schema(value)
    except (OSError, StrictJsonError, ValueError):
        return None
    execution = value.get("execution")
    if not isinstance(execution, dict):
        return None
    mode = execution.get("mode")
    return mode if mode in {"run", "import"} else None


def _inspect_output_bytes(value: object, *, label: str) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8")
    raise OciEvaluationError(f"runtime image inspect {label} is invalid")


def _terminate_bounded_process(process: subprocess.Popen[bytes]) -> None:
    """Terminate one bounded control subprocess without leaving it behind."""

    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=_CONTAINER_STOP_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=_CONTAINER_STOP_SECONDS)


def _run_bounded_command(
    command: Sequence[str],
    *,
    timeout_seconds: int,
    stdout_limit: int,
    stderr_limit: int = _MAX_WORKER_DIAGNOSTIC_BYTES,
    stdout_path: Path | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Run one engine control command with bounded pipes and optional streaming."""

    destination = None
    completed = False
    try:
        if stdout_path is not None:
            stdout_path.parent.mkdir(parents=True, exist_ok=True)
            destination = stdout_path.open("xb")
        process = subprocess.Popen(
            list(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        returncode, stdout, stderr = communicate_bounded(
            process,
            input_bytes=b"",
            timeout_seconds=timeout_seconds,
            stdout_limit=stdout_limit,
            stderr_limit=stderr_limit,
            stdout_destination=destination,
            error_type=OciEvaluationError,
            timeout_label="bounded engine command",
            output_label="bounded engine command",
            pipes_message="bounded engine command did not expose pipes",
            terminate=_terminate_bounded_process,
        )
        completed = True
        return subprocess.CompletedProcess(list(command), returncode, stdout, stderr)
    except OciEvaluationError:
        raise
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise OciEvaluationError("bounded engine command could not complete") from exc
    finally:
        try:
            if destination is not None:
                destination.close()
        finally:
            if not completed and stdout_path is not None:
                stdout_path.unlink(missing_ok=True)


def _normalized_config_id(value: object) -> str:
    if not isinstance(value, str):
        raise OciEvaluationError("runtime image inspect config ID is invalid")
    if _DIGEST_RE.fullmatch(value) is not None:
        return value
    if _BARE_SHA256_RE.fullmatch(value) is not None:
        return f"sha256:{value}"
    raise OciEvaluationError("runtime image inspect config ID is invalid")


def _repository_digest(value: object) -> tuple[str, str, str]:
    if (
        not isinstance(value, str)
        or value != value.strip()
        or value.count("@") != 1
        or any(ord(character) < 32 or character.isspace() for character in value)
    ):
        raise OciEvaluationError("runtime image inspect repository digest is invalid")
    repository, digest = value.rsplit("@", 1)
    if not repository or repository.startswith(("-", "/", "\\")):
        raise OciEvaluationError("runtime image inspect repository digest is invalid")
    if _DIGEST_RE.fullmatch(digest) is None:
        raise OciEvaluationError("runtime image inspect repository digest is invalid")
    return repository, digest, value


def _inspect_local_image(engine_path: str, image: str) -> _LocalImageInspection:
    """Read one bounded Docker- or Podman-shaped local image inspection."""

    try:
        completed = _run_bounded_command(
            [engine_path, "image", "inspect", image],
            timeout_seconds=30,
            stdout_limit=_MAX_IMAGE_INSPECT_BYTES,
        )
    except OciEvaluationError as exc:
        raise OciEvaluationError(
            "runtime image could not be inspected locally"
        ) from exc
    stdout = _inspect_output_bytes(completed.stdout, label="stdout")
    stderr = _inspect_output_bytes(completed.stderr, label="stderr")
    if completed.returncode != 0:
        diagnostic = stderr.decode("utf-8", errors="replace").strip()[:512]
        diagnostic = diagnostic or "image is unavailable"
        raise OciEvaluationError(f"runtime image could not be inspected: {diagnostic}")
    if len(stdout) > _MAX_IMAGE_INSPECT_BYTES:
        raise OciEvaluationError(
            "runtime image inspect output exceeds the bounded size limit"
        )
    try:
        decoded = parse_json_bytes(stdout, label="runtime image inspect output")
    except StrictJsonError as exc:
        raise OciEvaluationError(str(exc)) from exc
    if isinstance(decoded, list):
        if len(decoded) != 1 or not isinstance(decoded[0], dict):
            raise OciEvaluationError(
                "runtime image inspect must return exactly one image object"
            )
        payload = decoded[0]
    elif isinstance(decoded, dict):
        # Podman JSON format can expose the single inspection object directly.
        payload = decoded
    else:
        raise OciEvaluationError(
            "runtime image inspect must return exactly one image object"
        )
    config_id = _normalized_config_id(payload.get("Id"))
    raw_repo_digests = payload.get("RepoDigests")
    if raw_repo_digests is None:
        raw_repo_digests = []
    if not isinstance(raw_repo_digests, list):
        raise OciEvaluationError("runtime image inspect RepoDigests are invalid")
    repo_digests = tuple(
        sorted({_repository_digest(value)[2] for value in raw_repo_digests})
    )
    return _LocalImageInspection(config_id=config_id, repo_digests=repo_digests)


def _tag_repository(image: str) -> str:
    last_slash = image.rfind("/")
    last_colon = image.rfind(":")
    repository = image[:last_colon] if last_colon > last_slash else image
    if not repository:
        raise OciEvaluationError("runtime image must include a repository name")
    return repository


def _resolve_inspected_image(
    image: str,
    digest: str,
    inspection: _LocalImageInspection,
    *,
    allow_tag: bool,
) -> str:
    if image == digest:
        if inspection.config_id != digest:
            raise OciEvaluationError(
                "runtime local config ID and supplied digest do not agree"
            )
        return digest
    if "@" in image:
        repository, embedded = image.rsplit("@", 1)
        if embedded != digest or image not in inspection.repo_digests:
            raise OciEvaluationError(
                "runtime repository manifest and supplied digest do not agree"
            )
        return f"{repository}@{digest}"
    if not allow_tag:
        raise OciEvaluationError(
            "runtime image execution reference must be an immutable config ID or "
            "repository manifest"
        )
    repository = _tag_repository(image)
    selected = f"{repository}@{digest}"
    if selected in inspection.repo_digests:
        return selected
    if inspection.config_id == digest:
        raise OciEvaluationError(
            "tagged runtime images cannot declare a local config ID; use the "
            "config ID as both the image reference and digest"
        )
    raise OciEvaluationError(
        "runtime image tag does not resolve to the supplied repository manifest"
    )


def _portable_image_ref(image_ref: str, image_digest: str, *, engine_path: str) -> str:
    image = image_ref.strip()
    digest = image_digest.strip()
    if _DIGEST_RE.fullmatch(digest) is None:
        raise OciEvaluationError(
            "runtime image digest: INVARLOCK_RUNTIME_IMAGE_DIGEST or its per-side "
            "override must use lowercase sha256:<64 hex>"
        )
    if (
        not image
        or image != image_ref
        or image.startswith(("-", "/", "\\"))
        or any(ord(character) < 32 or character.isspace() for character in image)
        or image.count("@") > 1
    ):
        raise OciEvaluationError("runtime image must be a portable OCI reference")
    if image == digest:
        return image
    if _DIGEST_RE.fullmatch(image) is not None:
        raise OciEvaluationError(
            "runtime image reference and supplied digest do not agree"
        )
    if "@" in image:
        repository, embedded = image.rsplit("@", 1)
        if not repository or embedded != digest:
            raise OciEvaluationError(
                "runtime image reference and supplied digest do not agree"
            )
    inspection = _inspect_local_image(engine_path, image)
    return _resolve_inspected_image(image, digest, inspection, allow_tag=True)


def _engine_binary(engine: str) -> tuple[ContainerEngine, str]:
    if engine not in {"docker", "podman"}:
        raise OciEvaluationError("container engine must be docker or podman")
    executable = shutil.which(engine)
    if executable is None:
        raise OciEvaluationError(f"container engine {engine!r} is not available")
    return cast(ContainerEngine, engine), str(Path(executable).resolve())


def _device(value: str, *, label: str) -> str:
    device = value.strip().lower()
    if device == "cpu" or _CUDA_DEVICE_RE.fullmatch(device) is not None:
        return device
    raise OciEvaluationError(f"{label} must be cpu, cuda, or cuda:<index>")


def _entrypoint(value: str, *, label: str) -> EntrypointProfile:
    profile = value.strip().lower()
    if profile not in {"auto", "python", "nvidia"}:
        raise OciEvaluationError(f"{label} must be auto, python, or nvidia")
    return cast(EntrypointProfile, profile)


def launch_from_resolved_config(config: ResolvedRuntimeConfig) -> OciEvaluationLaunch:
    """Validate and bind a complete selection without defaults or environment reads."""
    if not isinstance(config, ResolvedRuntimeConfig):
        raise TypeError("runtime launch requires a ResolvedRuntimeConfig")
    if config.engine not in {"docker", "podman"}:
        raise OciEvaluationError("container engine must be docker or podman")
    selected_engine = cast(ContainerEngine, config.engine)
    engine_path = config.engine_path
    if engine_path is None:
        raise OciEvaluationError(f"container engine {config.engine!r} is not available")
    if not Path(engine_path).is_absolute():
        raise OciEvaluationError("resolved container engine path must be absolute")

    def side_launch(
        side: ResolvedRuntimeSide, *, role: RuntimeSideRole
    ) -> OciSideLaunch:
        if not side.image_digest:
            raise OciEvaluationError(f"{role} runtime image digest is required")
        return OciSideLaunch(
            image_ref=_portable_image_ref(
                side.image_ref, side.image_digest, engine_path=engine_path
            ),
            image_digest=side.image_digest,
            device=_device(side.device, label=f"{role} runtime device"),
            entrypoint=_entrypoint(side.entrypoint, label=f"{role} runtime entrypoint"),
        )

    return OciEvaluationLaunch(
        engine=selected_engine,
        engine_path=engine_path,
        worker_limits=OciWorkerLimits(
            cpus=config.cpus,
            memory_mib=config.memory_mib,
            user=config.user,
        ),
        baseline=side_launch(config.baseline, role="baseline"),
        subject=side_launch(config.subject, role="subject"),
    )


def _provider_bindings(
    environment: Mapping[str, str],
) -> dict[str, ProviderResourceBinding]:
    bindings: dict[str, ProviderResourceBinding] = {}
    for profile in OPTIONAL_RUNTIME_PROVIDER_PROFILES.values():
        provider_name = profile.provider_name
        root_variable = profile.resource_root_environment
        support_variables = dict(profile.support_resource_environment)
        root_value = environment.get(root_variable)
        support = {
            name: value
            for name, variable in support_variables.items()
            if (value := environment.get(variable)) is not None
        }
        if root_value is None:
            if support:
                raise OciEvaluationError(
                    f"{root_variable} is required when provider support is configured"
                )
            continue
        missing = sorted(set(support_variables) - set(support))
        if missing:
            raise OciEvaluationError(
                f"{support_variables[missing[0]]} is required for the configured provider"
            )
        root = _directory_mount_source(
            Path(root_value), label=f"{provider_name} resource root"
        )
        bindings[provider_name] = ProviderResourceBinding(
            root=root, support_resources=support
        )
    return bindings


def _provider_binding_environment_snapshot(
    environment: Mapping[str, str],
) -> MappingProxyType[str, str]:
    names: set[str] = set()
    for profile in OPTIONAL_RUNTIME_PROVIDER_PROFILES.values():
        names.add(profile.resource_root_environment)
        names.update(dict(profile.support_resource_environment).values())
    return MappingProxyType(
        {name: environment[name] for name in sorted(names) if name in environment}
    )


def _inner_device(device: str) -> str:
    return "cuda" if device.startswith("cuda") else "cpu"


def _workers_may_run_parallel(launch: OciEvaluationLaunch) -> bool:
    """Allow concurrency only when the two workers cannot contend for one GPU."""

    baseline = launch.baseline.device
    subject = launch.subject.device
    if baseline == subject == "cpu":
        return True
    if baseline.startswith("cuda:") and subject.startswith("cuda:"):
        return baseline.split(":", 1)[1] != subject.split(":", 1)[1]
    return False


def preflight_oci_launch(launch: OciEvaluationLaunch) -> dict[str, str]:
    """Confirm both pinned images are local without starting a container."""

    engine_path = launch.engine_path
    if engine_path is None:
        _engine, engine_path = _engine_binary(launch.engine)
    observed: dict[str, str] = {}
    inspected: dict[str, _LocalImageInspection] = {}
    for role in _ROLES:
        side = getattr(launch, role)
        image = side.image_ref
        inspection = inspected.get(image)
        if inspection is None:
            inspection = _inspect_local_image(engine_path, image)
            inspected[image] = inspection
        try:
            selected = _resolve_inspected_image(
                image,
                side.image_digest,
                inspection,
                allow_tag=False,
            )
        except OciEvaluationError as exc:
            raise OciEvaluationError(
                f"{role} runtime image is unavailable at its pinned digest"
            ) from exc
        if selected != image:
            raise OciEvaluationError(
                f"{role} runtime image execution reference is not immutable"
            )
        # Return the caller-declared identity. Repository manifests and local
        # config IDs are distinct namespaces even when they identify one image.
        observed[role] = side.image_digest
    return observed


def _read_bounded_stream(
    stream: object, destination: bytearray, stop: threading.Event
) -> None:
    """Drain one worker pipe while retaining only bounded diagnostics."""

    reader = getattr(stream, "read", None)
    if not callable(reader):
        return
    fileno = getattr(stream, "fileno", None)
    if callable(fileno):
        try:
            os.set_blocking(fileno(), False)
        except (OSError, ValueError):
            pass
    while not stop.is_set():
        try:
            chunk = reader(8192)
        except BlockingIOError:
            stop.wait(_WORKER_DRAIN_POLL_SECONDS)
            continue
        except (OSError, ValueError):
            return
        if chunk is None:
            stop.wait(_WORKER_DRAIN_POLL_SECONDS)
            continue
        if not chunk:
            return
        if len(destination) < _MAX_WORKER_DIAGNOSTIC_BYTES:
            destination.extend(chunk[: _MAX_WORKER_DIAGNOSTIC_BYTES - len(destination)])


def _join_worker_drains(drains: Sequence[threading.Thread]) -> None:
    deadline = time.monotonic() + _WORKER_DRAIN_JOIN_SECONDS
    for drain in drains:
        drain.join(timeout=max(0.0, deadline - time.monotonic()))


def _worker_cidfile(command: Sequence[str]) -> Path | None:
    indexes = [index for index, value in enumerate(command) if value == "--cidfile"]
    if len(indexes) != 1 or indexes[0] + 1 >= len(command):
        return None
    return Path(command[indexes[0] + 1])


def _read_worker_container_id(cidfile: Path | None) -> str | None:
    if cidfile is None or not cidfile.is_file() or cidfile.is_symlink():
        return None
    try:
        value = cidfile.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None
    return value if _CONTAINER_ID_RE.fullmatch(value) is not None else None


def _worker_container_handle(
    command: Sequence[str], cidfile: Path | None
) -> str | None:
    del command
    return _read_worker_container_id(cidfile)


def _container_control(
    engine_path: str,
    action: Literal["stop", "kill"],
    container_handle: str,
) -> None:
    command = [engine_path, action]
    if action == "stop":
        command.extend(["--time", str(_CONTAINER_STOP_SECONDS)])
    command.append(container_handle)
    try:
        _run_bounded_command(
            command,
            timeout_seconds=_CONTAINER_CONTROL_TIMEOUT_SECONDS,
            stdout_limit=_MAX_WORKER_DIAGNOSTIC_BYTES,
        )
    except OciEvaluationError:
        return


def _terminate_worker(
    process: subprocess.Popen[bytes],
    command: Sequence[str],
    cidfile: Path | None,
) -> None:
    container_handle = _worker_container_handle(command, cidfile)
    if container_handle is not None and command:
        _container_control(command[0], "stop", container_handle)
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=_CONTAINER_STOP_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=_CONTAINER_STOP_SECONDS)
    # The engine may create its cidfile immediately before it exits in response
    # to termination. Re-read only after reaping the launcher so cancellation
    # cannot discard the sole handle to a still-running container.
    late_container_handle = _worker_container_handle(command, cidfile)
    if late_container_handle is not None and command:
        if late_container_handle != container_handle:
            _container_control(command[0], "stop", late_container_handle)
        _container_control(command[0], "kill", late_container_handle)


def _wait_for_worker(
    process: subprocess.Popen[bytes],
    command: Sequence[str],
    timeout_seconds: int,
    cancellation_event: threading.Event | None,
) -> int | None:
    """Return a real exit status, or None if a running worker needs cancellation."""
    if cancellation_event is None:
        return process.wait(timeout=timeout_seconds)

    deadline = time.monotonic() + timeout_seconds
    while True:
        observed = process.poll()
        if observed is not None:
            return observed
        if cancellation_event.is_set():
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, timeout_seconds)
        try:
            return process.wait(
                timeout=min(_WORKER_CANCELLATION_POLL_SECONDS, remaining)
            )
        except subprocess.TimeoutExpired:
            continue


def run_side_worker(
    command: Sequence[str],
    *,
    timeout_seconds: int,
    cancellation_event: threading.Event | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run one precomposed worker with bounded logs and a hard outer deadline."""

    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, int)
        or timeout_seconds <= 0
        or timeout_seconds > _MAX_OUTER_WORKER_TIMEOUT_SECONDS
    ):
        raise OciEvaluationError("worker outer timeout is invalid")

    if cancellation_event is not None and cancellation_event.is_set():
        return subprocess.CompletedProcess(
            list(command),
            _WORKER_CANCELLED_STATUS,
            "",
            _WORKER_CANCELLED_MESSAGE,
        )

    cidfile = _worker_cidfile(command)
    try:
        process = subprocess.Popen(
            list(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
    except OSError as exc:
        raise OciEvaluationError(
            f"container engine could not be started: {exc}"
        ) from exc
    stdout = bytearray()
    stderr = bytearray()
    stop_drains = threading.Event()
    assert process.stdout is not None
    assert process.stderr is not None
    drains = (
        threading.Thread(
            target=_read_bounded_stream,
            args=(process.stdout, stdout, stop_drains),
            name="invarlock-worker-stdout",
            daemon=True,
        ),
        threading.Thread(
            target=_read_bounded_stream,
            args=(process.stderr, stderr, stop_drains),
            name="invarlock-worker-stderr",
            daemon=True,
        ),
    )
    started_drains: list[threading.Thread] = []
    diagnostic: str | None = None
    try:
        for drain in drains:
            drain.start()
            started_drains.append(drain)
        try:
            returncode = _wait_for_worker(
                process, command, timeout_seconds, cancellation_event
            )
            if returncode is None:
                _terminate_worker(process, command, cidfile)
                returncode = _WORKER_CANCELLED_STATUS
                diagnostic = _WORKER_CANCELLED_MESSAGE
        except subprocess.TimeoutExpired:
            _terminate_worker(process, command, cidfile)
            returncode = 124
            diagnostic = f"worker exceeded its {timeout_seconds}-second outer deadline"
        _join_worker_drains(drains)
    except BaseException:
        _terminate_worker(process, command, cidfile)
        raise
    finally:
        stop_drains.set()
        with ExitStack() as cleanup:
            if cidfile is not None:
                cleanup.callback(cidfile.unlink, missing_ok=True)
            cleanup.callback(_join_worker_drains, started_drains)
            cleanup.callback(process.stderr.close)
            cleanup.callback(process.stdout.close)
    if diagnostic is not None:
        if stderr:
            stderr.extend(b"\n")
        stderr.extend(diagnostic.encode("utf-8"))
    return subprocess.CompletedProcess(
        list(command),
        returncode,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )


def _worker_outer_timeout_seconds(
    settings: Mapping[str, object],
    *,
    record_count: int,
) -> int:
    """Bound one worker from its validated per-record timeout and schedule size."""

    timeout = settings.get("timeout_seconds")
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise OciEvaluationError(
            "runtime timeout_seconds must be a positive integer before OCI launch"
        )
    if record_count <= 0:
        raise OciEvaluationError("canonical schedule must contain at least one record")
    calculated = timeout * (record_count + _WORKER_TIMEOUT_ALLOWANCE_CALLS)
    return min(calculated, _MAX_OUTER_WORKER_TIMEOUT_SECONDS)


def _remove_collectible_output(directory: Path) -> None:
    """Remove a bounded flat output without opening files or following links."""

    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    descriptor = os.open(directory, flags)
    try:
        with os.scandir(descriptor) as entries:
            first = next(entries, None)
            if first is None:
                return
            if first.name != "side" or next(entries, None) is not None:
                raise OSError("worker output requires bounded container cleanup")
        side = os.open("side", flags, dir_fd=descriptor)
        try:
            names: list[str] = []
            with os.scandir(side) as entries:
                for entry in entries:
                    if len(names) == 6 or entry.is_dir(follow_symlinks=False):
                        raise OSError(
                            "worker output requires bounded container cleanup"
                        )
                    names.append(entry.name)
            for name in names:
                os.unlink(name, dir_fd=side)
        finally:
            os.close(side)
        os.rmdir("side", dir_fd=descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def _worker_cleanup_access(directory: Path, expected: os.stat_result) -> Iterator[None]:
    """Give the worker listing access only to its original output directory."""

    descriptor = os.open(
        directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    )
    try:
        if not os.path.samestat(expected, os.fstat(descriptor)):
            raise OciEvaluationError("worker output root changed before cleanup")
        # The private host parent remains mode 0700. Restrict both permission
        # changes to the verified directory, even if the worker is interrupted.
        try:
            os.fchmod(descriptor, 0o777)
            yield
        finally:
            os.fchmod(descriptor, 0o733)
    finally:
        os.close(descriptor)


def _run_output_cleanup(command: list[str], role: RuntimeSideRole) -> None:
    result = run_side_worker(command, timeout_seconds=_OUTPUT_CLEANUP_TIMEOUT_SECONDS)
    if result.returncode:
        raise OciEvaluationError(
            f"{role} output cleanup exited with status {result.returncode}: "
            + (result.stderr.strip() or "no diagnostic")
        )


def _cleanup_worker_directory(
    root: Path,
    launch: OciEvaluationLaunch,
    providers: Mapping[RuntimeSideRole, str],
) -> None:
    """Clean only this run's outputs after both worker launchers have settled."""

    failures: list[str] = []
    for role in _ROLES:
        directory = root / f"{role}-output"
        try:
            try:
                facts = directory.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISDIR(facts.st_mode):
                raise OciEvaluationError(
                    "worker output root must remain a real directory"
                )
            try:
                _remove_collectible_output(directory)
            except OSError:
                with _worker_cleanup_access(directory, facts):
                    command = _output_cleanup_command(
                        root, directory, launch, getattr(launch, role), providers[role]
                    )
                    _run_output_cleanup(command, role)
                    _remove_collectible_output(directory)
            directory.rmdir()
        except (OSError, OciEvaluationError) as exc:
            failures.append(f"{role}: {exc}")
    if failures:
        raise OciEvaluationError("worker output cleanup failed: " + "; ".join(failures))
    # Only bounded, host-created job files remain; worker trees were handled above.
    shutil.rmtree(root)


@contextmanager
def _worker_directory(
    launch: OciEvaluationLaunch, providers: Mapping[RuntimeSideRole, str]
) -> Iterator[Path]:
    root = Path(tempfile.mkdtemp(prefix="invarlock-side-workers-"))
    original_error: BaseException | None = None
    try:
        yield root
    except BaseException as exc:
        original_error = exc
        raise
    finally:
        try:
            _cleanup_worker_directory(root, launch, providers)
        except (OSError, OciEvaluationError) as exc:
            diagnostic = f"worker temporary cleanup failed; retained {root}: {exc}"
            if original_error is None:
                raise OciEvaluationError(diagnostic) from exc
            original_error.add_note(diagnostic)
            logging.getLogger(__name__).error(diagnostic)


@dataclass(frozen=True)
class OciRuntimeExecutor:
    """Host-side coordinator for two isolated model workers."""

    launch: OciEvaluationLaunch
    environment: Mapping[str, str] | None = None
    _provider_bindings_snapshot: Mapping[str, ProviderResourceBinding] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        observed = os.environ if self.environment is None else self.environment
        object.__setattr__(
            self,
            "_provider_bindings_snapshot",
            MappingProxyType(
                dict(
                    _provider_bindings(_provider_binding_environment_snapshot(observed))
                )
            ),
        )

    def resolve(
        self,
        *,
        request_root: Path,
        role: RuntimeSideRole,
        side: ComparisonSideRequest,
        provider: RuntimeProvider,
    ) -> RuntimeArtifactResources:
        """Resolve the exact side resources used by preflight and execution."""

        side_launch = getattr(self.launch, role)
        resolver = CallerRuntimeResources(
            container_image_digest=side_launch.image_digest,
            default_device=_inner_device(side_launch.device),
            provider_bindings=self._provider_bindings_snapshot,
        )
        return resolver.resolve(
            request_root=request_root,
            role=role,
            side=side,
            provider=provider,
        )

    def execute(
        self,
        request: EvaluationRequest,
        *,
        registry: CoreRegistry,
        schedule_bytes: bytes,
        policy_digest: str,
    ) -> EvaluationRunResult:
        try:
            schedule = parse_runtime_behavioral_schedule_json(
                schedule_bytes.decode("utf-8")
            )
        except (UnicodeError, ValueError) as exc:
            raise OciEvaluationError(
                "canonical schedule is invalid before OCI launch"
            ) from exc
        record_count = len(schedule.records)
        sides = {
            "baseline": (request.comparison.baseline, self.launch.baseline),
            "subject": (request.comparison.subject, self.launch.subject),
        }
        providers: dict[RuntimeSideRole, str] = {
            cast(RuntimeSideRole, role): side.runtime.provider
            for role, (side, _side_launch) in sides.items()
        }
        with _worker_directory(self.launch, providers) as root:
            commands: dict[RuntimeSideRole, list[str]] = {}
            outputs: dict[RuntimeSideRole, Path] = {}
            timeouts: dict[RuntimeSideRole, int] = {}
            for role, (side, side_launch) in sides.items():
                provider: RuntimeProvider = registry.get_runtime_provider(
                    side.runtime.provider
                )
                resources: RuntimeArtifactResources = self.resolve(
                    request_root=request.root,
                    role=cast(RuntimeSideRole, role),
                    side=side,
                    provider=provider,
                )
                job_root = root / role
                job_root.mkdir()
                job_root.joinpath("schedule.json").write_bytes(schedule_bytes)
                output_parent = root / f"{role}-output"
                output_parent.mkdir()
                output_parent.chmod(0o733)
                output = output_parent / "side"
                projected_support = {
                    name: f"support-{index}"
                    for index, name in enumerate(sorted(resources.support_resources))
                }
                support_sources = {
                    name: resources.support_path(name)
                    for name in sorted(resources.support_resources)
                }
                job = {
                    "format_version": "invarlock/runtime-side-job-v1",
                    "role": role,
                    "provider": provider.name,
                    "model_id": side.artifact.model_id,
                    "settings": dict(side.runtime.settings),
                    "metric": request.comparison.collection_metric,
                    "policy_digest": policy_digest,
                    "resource_root": "/invarlock-resources",
                    "primary_artifact": "artifact",
                    "support_resources": projected_support,
                    "device_kind": _inner_device(side_launch.device),
                    "image_digest": side_launch.image_digest,
                    "schedule": "/invarlock/job/schedule.json",
                    "output": "/invarlock/output-root/side",
                }
                job_root.joinpath("job.json").write_bytes(canonical_json_bytes(job))
                commands[cast(RuntimeSideRole, role)] = compose_side_worker_command(
                    launch=self.launch,
                    side_launch=side_launch,
                    provider_name=provider.name,
                    artifact_source=resources.primary_path(),
                    support_sources=support_sources,
                    job_root=job_root,
                    output_root=output_parent,
                )
                outputs[cast(RuntimeSideRole, role)] = output
                timeouts[cast(RuntimeSideRole, role)] = _worker_outer_timeout_seconds(
                    cast(Mapping[str, object], side.runtime.settings),
                    record_count=record_count,
                )

            completed: dict[RuntimeSideRole, subprocess.CompletedProcess[str]] = {}
            if _workers_may_run_parallel(self.launch):
                cancellation_event = threading.Event()
                primary_error: Exception | None = None
                with ThreadPoolExecutor(
                    max_workers=2, thread_name_prefix="invarlock-side"
                ) as pool:
                    futures = {
                        pool.submit(
                            run_side_worker,
                            command,
                            timeout_seconds=timeouts[role],
                            cancellation_event=cancellation_event,
                        ): role
                        for role, command in commands.items()
                    }
                    try:
                        for future in as_completed(futures):
                            role = futures[future]
                            try:
                                result = future.result()
                            except Exception as exc:
                                if primary_error is None:
                                    primary_error = exc
                                cancellation_event.set()
                                continue
                            completed[role] = result
                            if result.returncode != 0:
                                cancellation_event.set()
                    except (KeyboardInterrupt, SystemExit):
                        cancellation_event.set()
                        raise
                if primary_error is not None:
                    raise primary_error
            else:
                for role in _ROLES:
                    result = run_side_worker(
                        commands[role], timeout_seconds=timeouts[role]
                    )
                    completed[role] = result
                    if result.returncode != 0:
                        diagnostic = result.stderr.strip() or "no diagnostic"
                        raise OciEvaluationError(
                            f"{role} worker exited with status {result.returncode}: "
                            f"{diagnostic}"
                        )
            failures = [
                f"{role} worker exited with status {completed[role].returncode}: "
                + (completed[role].stderr.strip() or "no diagnostic")
                for role in _ROLES
                if completed[role].returncode != 0
            ]
            if failures:
                raise OciEvaluationError("; ".join(failures))
            evidence = {
                role: load_runtime_side_evidence(outputs[role]) for role in _ROLES
            }
            digests = {
                role: decode_runtime_provider_receipt(
                    evidence[role].provider_receipt
                ).outer_image_digest
                for role in _ROLES
            }
            for role in _ROLES:
                expected = getattr(self.launch, role).image_digest
                if digests[role] != expected:
                    raise OciEvaluationError(
                        f"{role} worker receipt does not bind its selected runtime image"
                    )
            return EvaluationRunResult(
                baseline=evidence["baseline"],
                subject=evidence["subject"],
                baseline_runtime_digest=cast(str, digests["baseline"]),
                subject_runtime_digest=cast(str, digests["subject"]),
            )


__all__ = [
    "BASELINE_RUNTIME_DEVICE_ENV",
    "BASELINE_RUNTIME_ENTRYPOINT_ENV",
    "BASELINE_RUNTIME_IMAGE_DIGEST_ENV",
    "BASELINE_RUNTIME_IMAGE_ENV",
    "CONTAINER_ENGINE_ENV",
    "OciEvaluationError",
    "OciEvaluationLaunch",
    "OciRuntimeExecutor",
    "OciSideLaunch",
    "OciWorkerLimits",
    "RUNTIME_CPUS_ENV",
    "RUNTIME_DEVICE_ENV",
    "RUNTIME_ENTRYPOINT_ENV",
    "RUNTIME_MEMORY_MIB_ENV",
    "RUNTIME_USER_ENV",
    "SUBJECT_RUNTIME_DEVICE_ENV",
    "SUBJECT_RUNTIME_ENTRYPOINT_ENV",
    "SUBJECT_RUNTIME_IMAGE_DIGEST_ENV",
    "SUBJECT_RUNTIME_IMAGE_ENV",
    "compose_side_worker_command",
    "evaluation_request_execution_mode",
    "launch_from_resolved_config",
    "preflight_oci_launch",
    "run_side_worker",
]
