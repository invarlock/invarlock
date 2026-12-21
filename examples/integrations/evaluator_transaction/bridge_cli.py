"""Command-line options shared by the evaluator and Harness bridges."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TypedDict


def parse_args(
    argv: list[str] | None,
    *,
    description: str | None,
    roles: tuple[str, ...],
    evaluators: tuple[str, ...] = (),
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    subparsers = parser.add_subparsers(dest="command", required=True)
    worker_parser = subparsers.add_parser("worker")
    worker_parser.add_argument("--role", choices=roles, required=True)
    worker_parser.add_argument("--model", type=Path, required=True)
    worker_parser.add_argument("--dataset", type=Path, required=True)
    worker_parser.add_argument("--output", type=Path, required=True)
    bridge_parser = subparsers.add_parser("complete")
    bridge_parser.add_argument("--workspace", type=Path, required=True)
    bridge_parser.add_argument("--prepared", type=Path, required=True)
    bridge_parser.add_argument("--runtime-image", required=True)
    if evaluators:
        bridge_parser.add_argument("--evaluator", choices=evaluators, required=True)
    bridge_parser.add_argument(
        "--container-engine", choices=("docker", "podman"), default="docker"
    )
    bridge_parser.add_argument("--evidence-signing-key", type=Path, required=True)
    bridge_parser.add_argument("--verifier-signing-key", type=Path, required=True)
    bridge_parser.add_argument("--trust-root", type=Path, required=True)
    bridge_parser.add_argument("--builder-public-key", type=Path, required=True)
    bridge_parser.add_argument("--source-commit", required=True)
    bridge_parser.add_argument("--base-image-id", required=True)
    bridge_parser.add_argument("--build-attestation", type=Path, required=True)
    bridge_parser.add_argument("--device")
    bridge_parser.add_argument(
        "--allow-policy-fail",
        action="store_true",
        help="retain a verified policy rejection as a completed evidence transaction",
    )
    return parser.parse_args(argv)


def absolute_path(path: Path) -> Path:
    """Keep symlinks visible for the subsequent file and workspace checks."""
    return Path(os.path.abspath(path.expanduser()))


class _CompletionOptions(TypedDict):
    container_engine: str
    evidence_signing_key: Path
    verifier_signing_key: Path
    trust_root: Path
    source_commit: str
    base_image_id: str
    builder_public_key: Path
    build_attestation: Path
    device: str | None
    allow_policy_fail: bool


def completion_options(args: argparse.Namespace) -> _CompletionOptions:
    return _CompletionOptions(
        container_engine=args.container_engine,
        evidence_signing_key=absolute_path(args.evidence_signing_key),
        verifier_signing_key=absolute_path(args.verifier_signing_key),
        trust_root=absolute_path(args.trust_root),
        source_commit=args.source_commit,
        base_image_id=args.base_image_id,
        builder_public_key=absolute_path(args.builder_public_key),
        build_attestation=absolute_path(args.build_attestation),
        device=args.device,
        allow_policy_fail=args.allow_policy_fail,
    )
