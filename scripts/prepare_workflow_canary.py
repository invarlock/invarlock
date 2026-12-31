#!/usr/bin/env python3
"""Prepare a synthetic workload for a later single-GPU canary. Never launch workers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from invarlock.captured_contracts import atomic_write
from invarlock.filesystem.staged_directory import staged_directory
from invarlock.workflows.contracts import (
    SIDES,
    Doc,
    cases,
    continuous,
    digest,
    encode,
    expectations,
    fields,
    inventory,
    read,
    require,
    validate,
)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.workflow_review.generate import WORKFLOWS, generate
from scripts.qualification_candidate_wheels import (
    CandidateWheelManifestError,
    create_manifest,
)


def _profile(wheel: str, precision: str) -> Doc:
    # Null identities leave the template deliberately invalid as a runnable plan.
    return {
        "provider": "vllm_offline",
        "model": None,
        "revision": None,
        "artifact": None,
        "context": 32768,
        "batch_tokens": 32768,
        "output": 1024,
        "batch_size": 1,
        "seed": 7,
        "settings": {
            "scheduler": "continuous-v1",
            "image": None,
            "wheel": wheel,
            "backend": None,
            "device": None,
            "precision": precision,
            "tokenizer": None,
            "chat_template": None,
            "cache": False,
            "stop_ids": [],
            "strict": True,
            "memory_fraction": 0.8,
            "parser": "json-call-v1",
            "reasoning": "disabled",
        },
    }


def _prepare(args: argparse.Namespace) -> Doc:
    bound = args.profiles is not None
    require(
        bound == (args.collector_fingerprint is not None),
        "provide both profiles and collector fingerprint to bind a canary",
    )
    require(
        len(args.selection) == len(set(args.selection)), "duplicate workflow selection"
    )
    with TemporaryDirectory() as tmp:
        staging = Path(tmp).resolve()
        manifest = create_manifest([args.wheel], output=staging / "wheel.json")
        wheel = manifest["wheels"][0]["sha256"]
        # Leave all disposable keys, fixture trust and scripts in the temporary tree.
        source, _, _ = generate(staging, selection=args.selection, batch_size=1)
        plan = read(source)
    for workflow in plan["workflows"]:
        for scenario in workflow["scenarios"]:
            scenario["id"] = "canary-" + scenario["id"]
    needs_judge = plan["judge"] is not None
    needs_runner = plan["runner"] is not None
    plan.pop("checks_artifact", None)
    if bound:
        profiles = read(args.profiles, 64 * 1024)
        fields(profiles, "baseline subject judge runner")
    else:
        profiles = {
            "baseline": _profile(wheel, "bf16"),
            "subject": _profile(wheel, "fp8"),
            "judge": _profile(wheel, "bf16") if needs_judge else None,
            "runner": "REPLACE_WITH_IMMUTABLE_IMAGE" if needs_runner else None,
        }
    plan.update(profiles)
    if bound:
        # Check shape and consistency only. The recipient approves their own
        # ordered case list and signer through a separate trust file.
        validate(plan, expectations(plan, args.collector_fingerprint))
        require(plan["runner"] != "synthetic", "a real function runner is required")
        for role in (*SIDES, "judge"):
            model = plan[role]
            if model is not None:
                require(
                    continuous(model)
                    and model["settings"]["strict"]
                    and model["settings"]["wheel"] == wheel,
                    f"{role} requires the candidate wheel and strict continuous scheduling",
                )
    slots = [
        {"id": i, "unit": s["unit"], "case": digest(v)} for i, _, s, v in cases(plan)
    ]
    info = {
        "status": "awaiting_independent_approval" if bound else "draft",
        "launch_authorized": False,
        "wheel": wheel,
        "plan": digest(plan) if bound else None,
        "inventory": inventory(plan),
        "collector_fingerprint": args.collector_fingerprint,
        "roles": [*SIDES, *(["judge"] if needs_judge else [])],
        "function_image_required": needs_runner,
        "scenarios": sum(len(w["scenarios"]) for w in plan["workflows"]),
        "pairs": len(slots),
        "sessions": 2 * len(slots),
        "trials": sum(
            2 * w["rating"]["repetitions"] for _, w, _, _ in cases(plan) if w["rating"]
        ),
        "required_before_launch": [
            *([] if bound else ["pinned_profiles_and_collector_fingerprint"]),
            "independent_plan_inventory_and_signer_approval",
            "materialized_artifacts_and_verified_images",
            "offline_preflight",
            "explicit_compute_and_budget_authorization",
        ],
    }
    payloads = {
        "plan.json" if bound else "plan.draft.json": encode(plan),
        "inventory.json": encode({"cases": slots}),
        "requirements.json": encode(info),
    }
    if not bound:
        payloads["profiles.template.json"] = encode(profiles)
    with staged_directory(args.output, prefix=".canary-", create_parents=True) as stage:
        for name, raw in payloads.items():
            atomic_write(stage.path / name, raw)
        stage.require_exact_files(payloads)
        stage.publish()
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh preparation directory")
    parser.add_argument(
        "--wheel", type=Path, required=True, help="Exact local candidate wheel"
    )
    parser.add_argument("--selection", nargs="+", choices=WORKFLOWS, default=WORKFLOWS)
    parser.add_argument(
        "--profiles",
        type=Path,
        help="Completed profiles.template.json for the same selection",
    )
    parser.add_argument(
        "--collector-fingerprint",
        help="Independently pinned collector public key SHA-256",
    )
    args = parser.parse_args(argv)
    try:
        result = _prepare(args)
    except (OSError, ValueError, CandidateWheelManifestError) as exc:
        parser.error(
            str(exc)
            if not isinstance(exc, OSError)
            else "input unavailable or output already exists"
        )
    else:
        print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
