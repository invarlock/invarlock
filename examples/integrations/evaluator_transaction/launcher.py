#!/usr/bin/env python3
"""Build one pinned evaluator image and run its signed transaction."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric import ed25519

from examples.integrations.bounded_command import run_bounded_command
from examples.integrations.evaluator_transaction.bridge_cli import absolute_path
from examples.integrations.evaluator_transaction.image_cleanup import (
    CommandRunner,
    OwnedImageTag,
    normalize_image_id,
    record_owned_image_tag,
    remove_owned_image_tags,
    temporary_image_tag,
)
from examples.integrations.launch import (
    inspect_image_config,
    inspect_image_layers,
    load_builder_public_key,
    load_builder_signing_key,
    require_builder_key_pair,
)

_COMMAND_TIMEOUT_SECONDS = 24 * 60 * 60
_COMMAND_STDOUT_LIMIT = 4 * 1024 * 1024
_COMMAND_STDERR_LIMIT = 256 * 1024

HARNESS = "lm-evaluation-harness"
REPOSITORY = Path(__file__).resolve().parents[3]
DOCKERFILES = {
    HARNESS: "examples/integrations/lm-evaluation-harness/Dockerfile",
    "inspect-ai": "examples/integrations/inspect-ai/Dockerfile",
    "openai-evals": "examples/integrations/openai-evals/Dockerfile",
}
LOCKS = {
    HARNESS: "requirements/workflows/lm-evaluation-harness-py312.txt",
    "inspect-ai": "requirements/workflows/inspect-ai-runtime-py312.txt",
    "openai-evals": "requirements/workflows/openai-evals-runtime-py312.txt",
}
CUDA_LOCKS = {
    HARNESS: "requirements/workflows/lm-evaluation-harness-py312-cu129.txt",
    "inspect-ai": "requirements/workflows/inspect-ai-runtime-py312-cu129.txt",
    "openai-evals": "requirements/workflows/openai-evals-runtime-py312-cu129.txt",
}
EVALUATOR_VERSIONS = {
    HARNESS: "0.4.12+invarlock.exactmatch.1",
    "inspect-ai": "0.3.263",
    "openai-evals": "3.0.1.post1+invarlock.match.3",
}


def run(
    command: list[str],
    *,
    cwd: Path,
    stdin_path: Path | None = None,
    stderr_limit: int = _COMMAND_STDERR_LIMIT,
    label: str = "evaluator launcher command",
) -> str:
    try:
        completed = run_bounded_command(
            command,
            cwd=cwd,
            stdin_path=stdin_path,
            capture_output=True,
            check=True,
            timeout_seconds=_COMMAND_TIMEOUT_SECONDS,
            stdout_limit=_COMMAND_STDOUT_LIMIT,
            stderr_limit=stderr_limit,
            label=label,
        )
    except subprocess.CalledProcessError as exc:
        diagnostic = (exc.stderr or exc.output or "").strip()
        raise RuntimeError(
            diagnostic or f"command exited with status {exc.returncode}"
        ) from exc
    return (completed.stdout or "").strip()


def status(message: str) -> None:
    print(message, flush=True)


def _require_image_identity(
    runner: CommandRunner,
    engine: str,
    repository: Path,
    image_id: str,
    *,
    evaluator: str,
    base_id: str,
    lock_digest: str,
) -> None:
    def inspect(template: str) -> str:
        return runner(
            [engine, "image", "inspect", "--format", template, image_id], cwd=repository
        )

    kind = "Harness" if evaluator == HARNESS else "evaluator"
    if normalize_image_id(inspect("{{.Id}}")) != image_id:
        raise RuntimeError(f"{kind} image identity file disagrees with inspection")
    embedded_base = inspect(
        '{{index .Config.Labels "org.invarlock.example.base-image-id"}}'
    )
    if embedded_base != base_id:
        raise RuntimeError(f"{kind} image does not bind the inspected base image ID")
    if evaluator != HARNESS:
        embedded_evaluator = inspect(
            '{{index .Config.Labels "org.invarlock.example.evaluator"}}'
        )
        embedded_lock = inspect(
            '{{index .Config.Labels "org.invarlock.example.evaluator-lock-sha256"}}'
        )
        if embedded_evaluator != evaluator or embedded_lock != lock_digest:
            raise RuntimeError("evaluator image does not bind its evaluator lock")


def _build_base(
    repository: Path,
    build: Path,
    engine: str,
    *,
    commit: str,
    runtime_profile: str,
    harness: bool,
) -> tuple[str, str]:
    from examples.integrations.launch import _runtime_image

    if runtime_profile not in {"cpu", "cu129"}:
        raise ValueError("evaluator runtime profile is invalid")
    if harness:
        build.mkdir()
        base_tag = temporary_image_tag("invarlock-example-runtime", commit)
        status("Building the source-bound InvarLock runtime image...")
    else:
        base_tag = temporary_image_tag(
            f"invarlock-example-runtime-{runtime_profile}", commit
        )
        build = build / "base"
        build.mkdir(parents=True, exist_ok=True)
    base_id, _ = _runtime_image(
        repository=repository,
        build_root=build,
        container_engine=engine,
        image_tag=base_tag,
        dockerfile=(
            "runtime/Dockerfile.cuda"
            if runtime_profile == "cu129"
            else "runtime/Dockerfile"
        ),
        build_arguments=(("CUDA_PROFILE=cu129",) if runtime_profile == "cu129" else ()),
    )
    return base_tag, base_id


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return "sha256:" + hashlib.file_digest(source, "sha256").hexdigest()


def _build_image(
    evaluator: str,
    repository: Path,
    build: Path,
    engine: str,
    *,
    builder_signing_key: ed25519.Ed25519PrivateKey,
    cleanup_tags: list[OwnedImageTag],
    runtime_profile: str = "cpu",
    runner: CommandRunner,
) -> tuple[str, str, str]:
    from examples.integrations.launch import (
        _load_image_id_file,
        _require_child_image_config,
        _require_child_image_layers,
        _require_committed_checkout,
        write_evaluator_attestation,
    )

    harness = evaluator == HARNESS
    commit = _require_committed_checkout(repository)
    base_tag, base_id = _build_base(
        repository,
        build,
        engine,
        commit=commit,
        runtime_profile=runtime_profile,
        harness=harness,
    )
    cleanup_tags.append(
        record_owned_image_tag(runner, engine, base_tag, base_id, repository)
    )
    base_layers = inspect_image_layers(runner, engine, base_id, repository)
    base_config = inspect_image_config(runner, engine, base_id, repository)
    kind = "Harness" if harness else "evaluator"
    source = build / f"{kind.lower()}-source.tar"
    runner(
        ["git", "archive", "--format=tar", f"--output={source}", commit], cwd=repository
    )
    source_bundle_sha256 = _sha256(source)
    image_tag = temporary_image_tag(
        "invarlock-lm-eval-example" if harness else f"invarlock-{evaluator}-evaluator",
        commit,
    )
    lock_path = (CUDA_LOCKS if runtime_profile == "cu129" else LOCKS)[evaluator]
    lock_digest = _sha256(repository / lock_path)
    image_id_file = build / f"{kind.lower()}-image-id"
    if image_id_file.exists() or image_id_file.is_symlink():
        raise RuntimeError(f"{kind} image identity file already exists")
    pull_policy = "--pull=never" if engine == "podman" else "--pull=false"
    name = "LM Evaluation Harness" if harness else f"{evaluator} evaluator"
    status(f"Building the pinned {name} image...")
    runner(
        [
            engine,
            "build",
            pull_policy,
            "--iidfile",
            str(image_id_file),
            "--file",
            DOCKERFILES[evaluator],
            "--build-arg",
            f"BASE_IMAGE={base_tag}",
            "--build-arg",
            f"BASE_IMAGE_ID={base_id}",
            "--build-arg",
            f"SOURCE_COMMIT={commit}",
            "--build-arg",
            f"SOURCE_BUNDLE_SHA256={source_bundle_sha256}",
            "--build-arg",
            f"EVALUATOR_LOCK_SHA256={lock_digest.removeprefix('sha256:')}",
            "--build-arg",
            f"EVALUATOR_RUNTIME={runtime_profile}",
            "--tag",
            image_tag,
            "-",
        ],
        cwd=repository,
        stdin_path=source,
    )
    image_id = _load_image_id_file(image_id_file)
    cleanup_tags.append(
        record_owned_image_tag(runner, engine, image_tag, image_id, repository)
    )
    evaluator_layers = inspect_image_layers(runner, engine, image_id, repository)
    evaluator_config = inspect_image_config(runner, engine, image_id, repository)
    _require_child_image_layers(base_layers, evaluator_layers)
    entrypoint = (
        ["python", "/opt/invarlock/examples/lm-evaluation-harness-example.py", "worker"]
        if harness
        else ["python", "-m", "evaluator_transaction.cli", "worker"]
    )
    _require_child_image_config(
        base_config,
        evaluator_config,
        allowed_environment=set()
        if harness
        else {
            "INVARLOCK_EVALUATOR": evaluator,
            "INVARLOCK_EVALUATOR_LOCK_SHA256": lock_digest,
        },
        allowed_labels={
            "org.invarlock.example.base-image-id": base_id,
            "org.invarlock.example.evaluator": evaluator,
            "org.invarlock.example.evaluator-version": EVALUATOR_VERSIONS[evaluator],
            "org.invarlock.example.evaluator-lock-sha256": lock_digest,
            "org.invarlock.example.evaluator-runtime": runtime_profile,
            "org.invarlock.example.source-commit": commit,
            "org.invarlock.example.source-bundle-sha256": source_bundle_sha256,
        },
        expected_entrypoint=entrypoint,
        expected_working_directory=None if harness else "/opt/invarlock/examples",
    )
    _require_image_identity(
        runner,
        engine,
        repository,
        image_id,
        evaluator=evaluator,
        base_id=base_id,
        lock_digest=lock_digest,
    )
    write_evaluator_attestation(
        path=build / "evaluator-build-attestation.json",
        evaluator=evaluator,
        evaluator_version=EVALUATOR_VERSIONS[evaluator],
        runtime_image_id=image_id,
        base_image_id=base_id,
        source_commit=commit,
        source_bundle_sha256=source_bundle_sha256,
        lock_sha256=lock_digest,
        entrypoint=entrypoint,
        base_layers=base_layers,
        image_layers=evaluator_layers,
        config=evaluator_config,
        builder_signing_key=builder_signing_key,
    )
    # The child tag is only a local build coordinate.  All later preparation
    # and worker commands must use the inspected immutable child identity.
    return image_id, commit, base_id


def _parse_args(
    evaluator: str, argv: list[str] | None, *, description: str | None
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument(
        "--container-engine", choices=("docker", "podman"), default="docker"
    )
    parser.add_argument("--evidence-signing-key", type=Path, required=True)
    parser.add_argument("--verifier-signing-key", type=Path, required=True)
    parser.add_argument("--trust-root", type=Path, required=True)
    parser.add_argument("--builder-signing-key", type=Path, required=True)
    parser.add_argument("--builder-public-key", type=Path, required=True)
    parser.add_argument(
        "--corpus-profile",
        choices=("quick", "flagship", "portability")
        if evaluator == HARNESS
        else ("quick", "deployment", "flagship", "portability"),
        default="quick",
    )
    parser.add_argument("--device")
    parser.add_argument(
        "--allow-policy-fail",
        action="store_true",
        help="retain a verified policy rejection as a completed evidence transaction",
    )
    return parser.parse_args(argv)


def _builder_key(args: argparse.Namespace) -> ed25519.Ed25519PrivateKey:
    signing_key = load_builder_signing_key(absolute_path(args.builder_signing_key))
    public_key = load_builder_public_key(absolute_path(args.builder_public_key))
    require_builder_key_pair(signing_key, public_key)
    return signing_key


def _runtime_and_device(args: argparse.Namespace) -> tuple[str, str]:
    from examples.integrations.evaluator_transaction.model_profiles import model_profile

    selected = model_profile(args.corpus_profile).device
    device = args.device or selected
    if (selected == "cpu") != (device == "cpu"):
        raise ValueError("the selected corpus and device require different runtimes")
    return ("cu129" if selected == "cuda" else "cpu"), device


def _prepare_and_complete(
    evaluator: str,
    args: argparse.Namespace,
    *,
    workspace: Path,
    repository: Path,
    image: str,
    source_commit: str,
    base_image_id: str,
    device: str,
    runner: CommandRunner,
) -> str:
    """Hand the immutable build to preparation and verification without the builder secret."""
    harness = evaluator == HARNESS
    scripts = repository / "examples/integrations/lm-evaluation-harness"
    prepared = workspace / "prepared"
    checkpoints = "model" if harness else "evaluator"
    status(
        f"Preparing the pinned {checkpoints} checkpoints and "
        f"{args.corpus_profile} corpus..."
    )
    prepare_command = [
        sys.executable,
        str(scripts / "model_inputs.py"),
        "--workspace",
        str(prepared),
        "--runtime-image",
        image,
        "--corpus-profile",
        args.corpus_profile,
    ]
    runner(prepare_command, cwd=repository)
    if harness:
        entrypoint = [str(scripts / "example.py")]
        status(
            "Running the Harness in the inspected image and independently verifying "
            "the evidence transaction..."
        )
    else:
        entrypoint = ["-m", "examples.integrations.evaluator_transaction.cli"]
        status(
            "Running the evaluator in the inspected image and independently verifying "
            "the signed evidence transaction..."
        )
    return runner(
        [
            sys.executable,
            *entrypoint,
            "complete",
            "--workspace",
            str(workspace / "transaction"),
            "--prepared",
            str(prepared),
            "--runtime-image",
            image,
            *([] if harness else ["--evaluator", evaluator]),
            "--container-engine",
            args.container_engine,
            "--device",
            device,
            "--evidence-signing-key",
            str(absolute_path(args.evidence_signing_key)),
            "--verifier-signing-key",
            str(absolute_path(args.verifier_signing_key)),
            "--trust-root",
            str(absolute_path(args.trust_root)),
            "--builder-public-key",
            str(absolute_path(args.builder_public_key)),
            "--source-commit",
            source_commit,
            "--base-image-id",
            base_image_id,
            "--build-attestation",
            str(workspace / "build" / "evaluator-build-attestation.json"),
            *(["--allow-policy-fail"] if args.allow_policy_fail else []),
        ],
        cwd=repository,
    )


def _create_workspace(evaluator: str, path: Path | None) -> Path | None:
    if path is None:
        prefix = (
            "invarlock-lm-eval-"
            if evaluator == HARNESS
            else f"invarlock-{evaluator}-transaction-"
        )
        return Path(tempfile.mkdtemp(prefix=prefix)).resolve(strict=True)
    workspace = absolute_path(path)
    if workspace.exists() or workspace.is_symlink():
        print(f"FAIL workspace already exists: {workspace}", file=sys.stderr)
        return None
    workspace.mkdir(parents=True)
    return workspace


def main(
    evaluator: str,
    argv: list[str] | None = None,
    *,
    description: str | None = __doc__,
    runner: CommandRunner | None = None,
) -> int:
    if runner is None:
        runner = run
    args = _parse_args(evaluator, argv, description=description)
    # Harness validates its key pair before creating any workspace.
    builder_signing_key = _builder_key(args) if evaluator == HARNESS else None
    workspace = _create_workspace(evaluator, args.workspace)
    if workspace is None:
        return 2
    cleanup_tags: list[OwnedImageTag] = []
    output: str | None = None
    try:
        build = workspace / "build"
        if builder_signing_key is None:
            build.mkdir()
            builder_signing_key = _builder_key(args)
        runtime_profile, device = _runtime_and_device(args)
        image, source_commit, base_image_id = _build_image(
            evaluator,
            REPOSITORY,
            build,
            args.container_engine,
            builder_signing_key=builder_signing_key,
            cleanup_tags=cleanup_tags,
            runtime_profile=runtime_profile,
            runner=runner,
        )
        output = _prepare_and_complete(
            evaluator,
            args,
            workspace=workspace,
            repository=REPOSITORY,
            image=image,
            source_commit=source_commit,
            base_image_id=base_image_id,
            device=device,
            runner=runner,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
    finally:
        try:
            remove_owned_image_tags(
                runner, args.container_engine, REPOSITORY, cleanup_tags
            )
        except RuntimeError as exc:
            print(f"FAIL {exc}", file=sys.stderr)
            output = None
        else:
            if cleanup_tags:
                status("Removed temporary evaluator image tags.")
    if output is None:
        return 2
    print(output)
    print(f"Complete integration workspace: {workspace}")
    return 0
