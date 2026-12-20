"""Bounded process-isolated session support for the GGUF provider."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

from invarlock._bounded_subprocess import communicate_bounded
from invarlock._bounded_subprocess import kill_process_group as _kill_process_group
from invarlock.core.runtime_provider import (
    EvaluationBatch,
    EvaluationRecord,
    GGUFArtifactIdentity,
    RuntimeBackendIdentity,
    RuntimeDeviceFacts,
    RuntimeExecutionSettings,
    RuntimeProviderCapabilities,
    RuntimeProviderPluginIdentity,
    RuntimeProviderReceipt,
    ScoringObservation,
    artifact_identity_sha256,
    exact_match_output_text,
)
from invarlock.core.runtime_provider.scoring_digests import (
    scoring_observation_sha256,
    scoring_records_sha256,
)
from invarlock.runtime_providers._pinned_file import PinnedFile, directory_identity
from invarlock.runtime_providers._text_scoring import (
    matches_batch,
    require_text_prompts,
    scored_text,
)
from invarlock.runtime_providers.gguf_identity import read_gguf_artifact_identity

_MAX_INPUT_BYTES = 1024 * 1024
_MAX_BATCH_RECORDS = 1024
_MAX_STDOUT_BYTES = 1024 * 1024
_MAX_STDERR_BYTES = 256 * 1024
_MAX_VERSION_BYTES = 16 * 1024
_VERSION_TIMEOUT_SECONDS = 5
_LLAMA_CPP_FINAL_FRAMING = b"\n\n"
_LLAMA_CPP_EOG_MARKER = " [end of text]\n"
_BACKEND_VERSION = re.compile(
    r"^version: (?:0|[1-9][0-9]{0,9}) "
    r"\([A-Za-z0-9][A-Za-z0-9._+-]{0,63}\) "
    r"built with [A-Za-z0-9][A-Za-z0-9 ._(),=@~+-]{0,383} "
    r"for [A-Za-z0-9][A-Za-z0-9 ._(),=@~+-]{0,127}$"
)
_SENSITIVE_VERSION_TEXT = re.compile(
    r"(?i)(?:api[_.-]?key|bearer|credential|password|private[_.-]?key|secret|token)"
)


class LlamaCppExecutionError(RuntimeError):
    """Raised when a pinned llama.cpp execution cannot be authenticated."""


@dataclass(frozen=True)
class LlamaCppRuntimeBindings:
    """Ephemeral host bindings excluded from public specs and object reprs."""

    gguf_path: Path = field(repr=False, compare=False)
    executable_path: Path = field(repr=False, compare=False)
    source_archive_path: Path = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "gguf_path", Path(self.gguf_path))
        object.__setattr__(self, "executable_path", Path(self.executable_path))
        object.__setattr__(self, "source_archive_path", Path(self.source_archive_path))


@dataclass(frozen=True)
class LlamaCppBackendInspection:
    """Path-free identities observed from one pinned llama.cpp backend."""

    binary_sha256: str
    source_sha256: str
    version: str


class _PinnedFile(PinnedFile):
    error_type = LlamaCppExecutionError
    executable_label = "llama.cpp binary"

    @property
    def fd_path(self) -> str:
        self._require_open()
        for root in ("/proc/self/fd", "/dev/fd"):
            if os.path.isdir(root):
                return f"{root}/{self.descriptor}"
        raise LlamaCppExecutionError("descriptor-backed execution path is unavailable")


@dataclass
class _RunDirectory:
    path: Path = field(repr=False)
    descriptor: int = field(repr=False)
    initial_stat: os.stat_result = field(repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    @classmethod
    def create(cls) -> _RunDirectory:
        path = Path(tempfile.mkdtemp(prefix="invarlock-llama-cpp-"))
        path.chmod(0o700)
        try:
            descriptor = os.open(
                path,
                os.O_RDONLY
                | getattr(os, "O_CLOEXEC", 0)
                | os.O_DIRECTORY
                | os.O_NOFOLLOW,
            )
        except OSError:
            shutil.rmtree(path, ignore_errors=True)
            raise
        try:
            initial_stat = os.fstat(descriptor)
        except OSError:
            os.close(descriptor)
            shutil.rmtree(path, ignore_errors=True)
            raise
        return cls(path=path, descriptor=descriptor, initial_stat=initial_stat)

    def recheck(self) -> None:
        if self._closed:
            raise LlamaCppExecutionError("isolated runtime directory is closed")
        try:
            opened = os.fstat(self.descriptor)
            named = self.path.lstat()
        except OSError as exc:
            raise LlamaCppExecutionError(
                "isolated runtime directory became unavailable"
            ) from exc
        if (
            not stat.S_ISDIR(opened.st_mode)
            or directory_identity(opened) != directory_identity(self.initial_stat)
            or directory_identity(named) != directory_identity(self.initial_stat)
        ):
            raise LlamaCppExecutionError("isolated runtime directory changed")

    def environment(self) -> dict[str, str]:
        self.recheck()
        rendered = str(self.path)
        return {
            "HOME": rendered,
            "LANG": "C",
            "LC_ALL": "C",
            "NO_COLOR": "1",
            "TMPDIR": rendered,
            "XDG_CACHE_HOME": rendered,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            os.close(self.descriptor)
        finally:
            shutil.rmtree(self.path, ignore_errors=True)


def _run_bounded_process(
    *,
    executable: _PinnedFile,
    arguments: Sequence[str],
    input_bytes: bytes,
    pass_fds: tuple[int, ...],
    run_directory: _RunDirectory,
    timeout_seconds: int,
    stdout_limit: int,
    stderr_limit: int,
) -> tuple[int, bytes, bytes]:
    run_directory.recheck()
    executable.recheck()
    executable_path = executable.fd_path
    inherited_fds = tuple(sorted({executable.descriptor, *pass_fds}))
    try:
        process = subprocess.Popen(
            [executable_path, *arguments],
            executable=executable_path,
            stdin=subprocess.PIPE if input_bytes else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=run_directory.path,
            env=run_directory.environment(),
            shell=False,
            close_fds=True,
            pass_fds=inherited_fds,
            start_new_session=True,
            bufsize=0,
        )
    except OSError as exc:
        raise LlamaCppExecutionError(
            "descriptor-backed llama.cpp execution is unavailable"
        ) from exc
    return communicate_bounded(
        process,
        input_bytes=input_bytes,
        timeout_seconds=timeout_seconds,
        stdout_limit=stdout_limit,
        stderr_limit=stderr_limit,
        error_type=LlamaCppExecutionError,
        timeout_label="llama.cpp record",
        output_label="llama.cpp",
        pipes_message="llama.cpp pipes could not be established",
        terminate=_kill_process_group,
    )


def validate_llama_cpp_backend_version(value: object) -> str:
    """Return one privacy-safe canonical llama.cpp version or fail closed."""

    if not isinstance(value, str) or not value:
        raise ValueError("llama.cpp backend version must be non-empty text")
    try:
        value.encode("ascii", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError("llama.cpp backend version must be canonical ASCII") from exc
    if " ".join(value.split()) != value or _BACKEND_VERSION.fullmatch(value) is None:
        raise ValueError("llama.cpp backend version does not match the closed grammar")
    if _SENSITIVE_VERSION_TEXT.search(value) is not None:
        raise ValueError("llama.cpp backend version contains sensitive-looking text")
    return value


def _normalize_version_output(stdout: bytes, stderr: bytes) -> str:
    try:
        decoded = (stdout + b"\n" + stderr).decode("ascii", errors="strict")
    except UnicodeDecodeError as exc:
        raise LlamaCppExecutionError(
            "llama.cpp version output is not canonical ASCII"
        ) from exc
    lines = [line for line in decoded.splitlines() if line]
    if (
        len(lines) != 2
        or not lines[0].startswith("version: ")
        or not lines[1].startswith("built with ")
    ):
        raise LlamaCppExecutionError(
            "llama.cpp version output lacks exact version/build lines"
        )
    version = f"{lines[0]} {lines[1]}"
    try:
        return validate_llama_cpp_backend_version(version)
    except ValueError as exc:
        raise LlamaCppExecutionError(str(exc)) from exc


def probe_llama_cpp_version(
    executable: _PinnedFile,
    run_directory: _RunDirectory,
) -> str:
    status, stdout, stderr = _run_bounded_process(
        executable=executable,
        arguments=("--version",),
        input_bytes=b"",
        pass_fds=(executable.descriptor,),
        run_directory=run_directory,
        timeout_seconds=_VERSION_TIMEOUT_SECONDS,
        stdout_limit=_MAX_VERSION_BYTES,
        stderr_limit=_MAX_VERSION_BYTES,
    )
    if status != 0:
        raise LlamaCppExecutionError(
            f"llama.cpp version probe exited with status {status}"
        )
    return _normalize_version_output(stdout, stderr)


def _close_backend_resources(
    resources: Sequence[_PinnedFile | _RunDirectory],
    *,
    operation: str,
) -> None:
    cleanup_errors: list[Exception] = []
    for resource in reversed(resources):
        try:
            resource.close()
        except Exception as exc:  # cleanup must continue across resources
            cleanup_errors.append(exc)
    if cleanup_errors:
        raise LlamaCppExecutionError(
            f"llama.cpp {operation} cleanup did not complete"
        ) from cleanup_errors[0]


def authenticate_llama_cpp_backend_files(
    bindings: LlamaCppRuntimeBindings,
    *,
    expected_binary_sha256: str,
    expected_source_sha256: str,
) -> None:
    """Authenticate backend bytes without starting the native executable."""

    if not isinstance(bindings, LlamaCppRuntimeBindings):
        raise ValueError("llama_cpp authentication requires native runtime bindings")
    resources: list[_PinnedFile | _RunDirectory] = []
    try:
        executable = _PinnedFile.open(
            bindings.executable_path,
            expected_sha256=expected_binary_sha256,
            require_executable=True,
        )
        resources.append(executable)
        source = _PinnedFile.open(
            bindings.source_archive_path,
            expected_sha256=expected_source_sha256,
            require_executable=False,
        )
        resources.append(source)
        executable.recheck()
        source.recheck()
    finally:
        _close_backend_resources(resources, operation="backend authentication")


def inspect_llama_cpp_backend(
    bindings: LlamaCppRuntimeBindings,
) -> LlamaCppBackendInspection:
    """Derive immutable backend identities without trusting caller hashes."""

    if not isinstance(bindings, LlamaCppRuntimeBindings):
        raise ValueError("llama_cpp inspection requires native runtime bindings")
    resources: list[_PinnedFile | _RunDirectory] = []
    try:
        executable = _PinnedFile.open(
            bindings.executable_path,
            expected_sha256=None,
            require_executable=True,
        )
        resources.append(executable)
        source = _PinnedFile.open(
            bindings.source_archive_path,
            expected_sha256=None,
            require_executable=False,
        )
        resources.append(source)
        run_directory = _RunDirectory.create()
        resources.append(run_directory)
        version = probe_llama_cpp_version(executable, run_directory)
        executable.recheck()
        source.recheck()
        return LlamaCppBackendInspection(
            binary_sha256=executable.sha256,
            source_sha256=source.sha256,
            version=version,
        )
    finally:
        _close_backend_resources(resources, operation="inspection")


def _extract_generated_output(output: bytes) -> str:
    """Return byte-exact generated text without llama.cpp control framing.

    The first-party runtime patches b10015 so normal EOG termination emits no
    display marker.  An unpatched backend emits `` [end of text]`` on
    EOG; that stream is ambiguous with model-authored text and therefore fails
    closed rather than being stripped heuristically.
    """

    if not output.endswith(_LLAMA_CPP_FINAL_FRAMING):
        raise LlamaCppExecutionError(
            "llama-completion output lacks the pinned final framing"
        )
    generated = output[: -len(_LLAMA_CPP_FINAL_FRAMING)]
    try:
        text = generated.decode("utf-8", errors="strict")
        return exact_match_output_text(
            text,
            forbidden_backend_markers=(_LLAMA_CPP_EOG_MARKER,),
        )
    except UnicodeDecodeError as exc:
        raise LlamaCppExecutionError("llama.cpp output is not UTF-8") from exc
    except ValueError as exc:
        raise LlamaCppExecutionError(
            "llama.cpp output contains an ambiguous backend EOG marker; "
            "use the InvarLock GGUF runtime image"
        ) from exc


@dataclass(frozen=True)
class LlamaCppSessionConfig:
    artifact_identity: GGUFArtifactIdentity
    backend_binary_sha256: str
    backend_source_sha256: str
    backend_version: str
    execution_settings: RuntimeExecutionSettings
    cpu_threads: int
    prompt_batch_size: int
    prompt_microbatch_size: int
    capabilities: RuntimeProviderCapabilities
    plugin: RuntimeProviderPluginIdentity
    device: RuntimeDeviceFacts
    outer_image_digest: str | None
    bindings: LlamaCppRuntimeBindings = field(repr=False, compare=False)


class LlamaCppSession:
    """One authenticated GGUF/llama-completion execution session."""

    def __init__(self, config: LlamaCppSessionConfig) -> None:
        self._config = config
        self._artifact_identity_sha256 = artifact_identity_sha256(
            config.artifact_identity
        )
        self._run_directory = _RunDirectory.create()
        self._executable: _PinnedFile | None = None
        self._model: _PinnedFile | None = None
        self._source_archive: _PinnedFile | None = None
        self._closed = False
        self._latest_observation_sha256: str | None = None
        self._score_lock = threading.Lock()
        try:
            self._executable = _PinnedFile.open(
                config.bindings.executable_path,
                expected_sha256=config.backend_binary_sha256,
                require_executable=True,
            )
            self._model = _PinnedFile.open(
                config.bindings.gguf_path,
                expected_sha256=config.artifact_identity.sha256,
                require_executable=False,
            )
            self._source_archive = _PinnedFile.open(
                config.bindings.source_archive_path,
                expected_sha256=config.backend_source_sha256,
                require_executable=False,
            )
            observed_version = probe_llama_cpp_version(
                self._executable, self._run_directory
            )
            if observed_version != config.backend_version:
                raise LlamaCppExecutionError(
                    "llama.cpp observed version does not match the pinned version"
                )
            self._recheck_runtime()
        except BaseException:
            self.close()
            raise

    def _require_open(self) -> tuple[_PinnedFile, _PinnedFile, _PinnedFile]:
        if (
            self._closed
            or self._executable is None
            or self._model is None
            or self._source_archive is None
        ):
            raise RuntimeError("llama.cpp runtime provider session is closed")
        return self._executable, self._model, self._source_archive

    def _recheck_runtime(self) -> None:
        executable, model, source_archive = self._require_open()
        observed_identity = read_gguf_artifact_identity(self._config.bindings.gguf_path)
        if observed_identity != self._config.artifact_identity:
            raise LlamaCppExecutionError(
                "GGUF artifact identity does not match the authenticated identity"
            )
        model.recheck()
        executable.recheck()
        source_archive.recheck()
        self._run_directory.recheck()

    def _arguments(self, model_fd_path: str) -> tuple[str, ...]:
        settings = self._config.execution_settings
        return (
            "--model",
            model_fd_path,
            "--file",
            "/dev/stdin",
            "--seed",
            str(settings.seed),
            "--ctx-size",
            str(settings.context_length),
            "--batch-size",
            str(self._config.prompt_batch_size),
            "--ubatch-size",
            str(self._config.prompt_microbatch_size),
            "--n-predict",
            str(settings.max_output_tokens),
            "--threads",
            str(self._config.cpu_threads),
            "--threads-batch",
            str(self._config.cpu_threads),
            "--temp",
            "0",
            "--device",
            "none",
            "--fit",
            "off",
            "--no-conversation",
            "--no-display-prompt",
            "--no-warmup",
            "--no-context-shift",
            "--no-perf",
            "--no-escape",
            "--verbosity",
            "0",
            "--offline",
        )

    def _execute_record(self, record: EvaluationRecord) -> str:
        executable, model, _source_archive = self._require_open()
        input_bytes = record.input_text.encode("utf-8")
        if len(input_bytes) > _MAX_INPUT_BYTES:
            raise ValueError("llama.cpp record input exceeds the byte limit")
        status, stdout, stderr = _run_bounded_process(
            executable=executable,
            arguments=self._arguments(model.fd_path),
            input_bytes=input_bytes,
            pass_fds=(executable.descriptor, model.descriptor),
            run_directory=self._run_directory,
            timeout_seconds=self._config.execution_settings.timeout_seconds,
            stdout_limit=_MAX_STDOUT_BYTES,
            stderr_limit=_MAX_STDERR_BYTES,
        )
        if status != 0:
            raise LlamaCppExecutionError(
                f"llama-completion record exited with status {status}"
            )
        if stderr:
            raise LlamaCppExecutionError(
                "llama-completion emitted unexpected stderr output"
            )
        return _extract_generated_output(stdout)

    def score(self, batch: EvaluationBatch) -> ScoringObservation:
        """Score an exact ordered batch using one bounded child per record."""

        if not isinstance(batch, EvaluationBatch):
            raise TypeError("batch must be an EvaluationBatch")
        if batch.task != "text_causal":
            raise ValueError("llama.cpp execution supports only text_causal")
        if len(batch.records) > _MAX_BATCH_RECORDS:
            raise ValueError("llama.cpp batch exceeds the record limit")
        with self._score_lock:
            self._require_open()
            self._latest_observation_sha256 = None
            require_text_prompts(batch, backend="llama.cpp")
            self._recheck_runtime()
            try:
                records = tuple(
                    scored_text(record, self._execute_record(record))
                    for record in batch.records
                )
            finally:
                self._recheck_runtime()

            if not matches_batch(batch, records):
                raise LlamaCppExecutionError(
                    "llama.cpp scoring output pairing does not match the batch"
                )
            observation = ScoringObservation(
                provider_name=self._config.capabilities.provider_name,
                artifact_identity_sha256=self._artifact_identity_sha256,
                schedule_sha256=batch.schedule_sha256,
                records=records,
                aggregate_source_sha256=scoring_records_sha256(records),
            )
            self._latest_observation_sha256 = scoring_observation_sha256(observation)
            return observation

    def runtime_receipt(self) -> RuntimeProviderReceipt:
        """Return provenance bound to the latest complete scoring observation."""

        self._require_open()
        if self._latest_observation_sha256 is None:
            raise RuntimeError("runtime provider receipt is unavailable before scoring")
        return RuntimeProviderReceipt(
            plugin=self._config.plugin,
            backend=RuntimeBackendIdentity(
                name="llama.cpp",
                version=self._config.backend_version,
                source_sha256=self._config.backend_source_sha256,
                binary_sha256=self._config.backend_binary_sha256,
                build_sha256=None,
            ),
            capabilities=self._config.capabilities,
            artifact_identity=self._config.artifact_identity,
            execution_settings=self._config.execution_settings,
            device=self._config.device,
            outer_image_digest=self._config.outer_image_digest,
            scoring_observation_sha256=self._latest_observation_sha256,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with ExitStack() as cleanup:
            cleanup.callback(self._run_directory.close)
            for resource in (self._executable, self._source_archive, self._model):
                if resource is not None:
                    cleanup.callback(resource.close)


__all__ = [
    "authenticate_llama_cpp_backend_files",
    "inspect_llama_cpp_backend",
    "LlamaCppBackendInspection",
    "LlamaCppExecutionError",
    "LlamaCppRuntimeBindings",
    "LlamaCppSession",
    "LlamaCppSessionConfig",
    "validate_llama_cpp_backend_version",
]
