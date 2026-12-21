#!/usr/bin/env python3
"""Build the pinned Harness runtime and run its complete InvarLock journey."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
_COMMAND_TIMEOUT_SECONDS = 24 * 60 * 60
_COMMAND_STDOUT_LIMIT = 4 * 1024 * 1024
_COMMAND_STDERR_LIMIT = 4 * 1024 * 1024
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from examples.integrations.bounded_command import run_bounded_command  # noqa: E402
from examples.integrations.evaluator_transaction import launcher  # noqa: E402
from examples.integrations.evaluator_transaction.image_cleanup import (  # noqa: E402
    OwnedImageTag,
    remove_owned_image_tags,
)


def run(command: list[str], *, cwd: Path, stdin_path: Path | None = None) -> str:
    try:
        completed = run_bounded_command(
            command,
            cwd=cwd,
            stdin_path=stdin_path,
            capture_output=True,
            check=True,
            timeout_seconds=_COMMAND_TIMEOUT_SECONDS,
            stdout_limit=_COMMAND_STDOUT_LIMIT,
            stderr_limit=_COMMAND_STDERR_LIMIT,
            label="LM Evaluation Harness launcher command",
        )
    except subprocess.CalledProcessError as exc:
        diagnostic = (exc.stderr or exc.output or "").strip()
        raise RuntimeError(
            diagnostic or f"command exited with status {exc.returncode}"
        ) from exc
    return (completed.stdout or "").strip()


def status(message: str) -> None:
    """Show progress while long-running subprocess output remains captured."""

    print(message, flush=True)


def main(argv: list[str] | None = None) -> int:
    args = launcher.parse_args(launcher.HARNESS, argv, description=__doc__)
    builder_signing_key = launcher.builder_key(args)
    repository = REPOSITORY
    if args.workspace is None:
        workspace = Path(tempfile.mkdtemp(prefix="invarlock-lm-eval-")).resolve(
            strict=True
        )
    else:
        workspace = launcher.absolute_path(args.workspace)
        if workspace.exists() or workspace.is_symlink():
            print(f"FAIL workspace already exists: {workspace}", file=sys.stderr)
            return 2
        workspace.mkdir(parents=True)
    cleanup_tags: list[OwnedImageTag] = []
    cleanup_error: RuntimeError | None = None
    output: str | None = None
    result = 2
    try:
        runtime_profile, device = launcher.runtime_and_device(args)
        image_id, commit, base_id = launcher._build_image(
            launcher.HARNESS,
            repository,
            workspace / "build",
            args.container_engine,
            builder_signing_key=builder_signing_key,
            cleanup_tags=cleanup_tags,
            runtime_profile=runtime_profile,
            runner=run,
        )
        output = launcher.prepare_and_complete(
            launcher.HARNESS,
            args,
            workspace=workspace,
            repository=repository,
            image=image_id,
            source_commit=commit,
            base_image_id=base_id,
            device=device,
            runner=run,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
    else:
        result = 0
    finally:
        try:
            remove_owned_image_tags(
                run, args.container_engine, repository, cleanup_tags
            )
        except RuntimeError as exc:
            print(f"FAIL {exc}", file=sys.stderr)
            cleanup_error = exc
            result = 2
        if cleanup_tags and cleanup_error is None:
            status("Removed temporary evaluator image tags.")
    if result:
        return result
    assert output is not None
    print(output)
    print(f"Complete integration workspace: {workspace}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
