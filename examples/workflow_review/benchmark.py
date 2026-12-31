"""Measure the installed CLI with synthetic or explicitly prepared workers. No machine-speed extrapolation."""

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from base64 import b64decode
from pathlib import Path

from generate import WORKFLOWS, generate, parse_batch_size
from qualify import stages

from invarlock.captured_contracts import atomic_write
from invarlock.workflows.contracts import PAGE_LIMIT, cases, digest, encode, load, read


def needs_external_review(approved):
    """A fresh unattended run cannot request ballots or assessments on frozen answers."""
    return any(
        (workflow["rating"] and workflow["rating"]["reviewers"])
        or variant["grade"]["kind"] == "assessment"
        for _, workflow, _, variant in cases(approved)
    )


def check_full_preflight(before):
    """Only the generated --full capacity exercise fixes this inventory."""
    expected = {
        "scenarios": 1008,
        "pairs": 2016,
        "sessions": 4032,
        "fixed_scenarios": 862,
        "tool_scenarios": 146,
        "tool_variants": 292,
        "trials": 2304,
    }
    for field, count in expected.items():
        if before[field] != count:
            raise ValueError(f"unexpected full workload {field}")


def check_full_results(workflows):
    if [w["id"] for w in workflows] != WORKFLOWS:
        raise ValueError("unexpected workflow inventory for the full run")
    for w in workflows:
        name = w["id"]
        if w["scenarios"] != 144 or w["variant_results"]["matched"] != 288:
            raise ValueError(f"unexpected full workload coverage for {name}")
        slots = 576 if name in {"synthesis", "writing"} else 0
        for role in ("baseline", "subject"):
            counts = w["counts"][role]
            if any(
                counts[k] != 288
                for k in ("planned", "attempted", "completed", "graded")
            ):
                raise ValueError(f"unexpected session counts for {name} {role}")
            if any(
                counts[k] != slots
                for k in ("trials", "trial_attempts", "graded_trials")
            ):
                raise ValueError(f"unexpected trial counts for {name} {role}")


def final_answer_bytes(evidence, profile, role):
    """Count exact UTF-8 finals linked by the verified profile, including padding."""
    pages = {}
    for workflow in profile["workflows"]:
        for variant in workflow["variants"]:
            observation = variant[role]
            page = observation["evidence"][0]
            pages.setdefault(page, {})[variant["id"]] = observation["answer_sha256"]

    absent = digest(None)
    sizes = []
    missing = 0
    for page, expected in pages.items():
        body = read(evidence / page, PAGE_LIMIT)["body"]
        if body["role"] != role:
            raise ValueError("unexpected deployment page")
        for row in body["rows"]:
            fingerprint = expected.pop(row["id"], None)
            if fingerprint is None:
                raise ValueError("unexpected deployment record")
            if "answer" in row:
                answer = row["answer"]
            elif fingerprint == absent:
                # A length stop or tool call may have reply text but no final.
                answer = None
            else:
                # Compact checkpoints keep the final reply inline or as Base64.
                reply = row["replies"][-1]
                answer = (
                    b64decode(reply["text_b64"], validate=True).decode()
                    if "text_b64" in reply
                    else reply["text"]
                )
            if digest(answer) != fingerprint:
                raise ValueError("final answer differs from verified profile")
            if answer is None:
                missing += 1
            else:
                sizes.append(len(answer.encode()))
        if expected:
            raise ValueError("missing deployment records")
    return {
        "count": len(sizes),
        "missing": missing,
        "total": sum(sizes),
        "minimum": min(sizes, default=None),
        "maximum": max(sizes, default=None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument(
        "--prepared",
        type=Path,
        help="Execute a self-contained plan with trust, signing key and resources in this directory",
    )
    parser.add_argument(
        "--answer-bytes", type=int, help="Pad generated synthetic answers only"
    )
    parser.add_argument("--session-bytes", type=int)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument(
        "--batch-size", type=parse_batch_size, help="Synthetic batch size (1 to 64)"
    )
    parser.add_argument(
        "--uninterrupted",
        action="store_true",
        help="Collect a prepared baseline in one load. Use a separate job to test recovery.",
    )
    parser.add_argument(
        "--native-all",
        action="store_true",
        help="Use one evaluate --workflow-stage all command for collection and publication after the optional pause.",
    )
    parser.add_argument(
        "--parallel-preflight",
        action="store_true",
        help="Parallelize the standalone preflight. The all stage repeats preflight serially.",
    )
    parser.add_argument("--check-workers", type=int, choices=range(1, 17))
    parser.add_argument(
        "--single-pass-report",
        action="store_true",
        help="Measure one recipient command for verification, HTML and JSON.",
    )
    parser.add_argument(
        "--recipient", type=Path, help="Independently installed invarlock executable"
    )
    args = parser.parse_args()
    if args.native_all and args.check_workers is not None:
        parser.error(
            "--check-workers requires separate stages. Omit it with --native-all."
        )
    if args.uninterrupted and not args.prepared:
        parser.error("--uninterrupted requires --prepared")
    if args.prepared and (
        args.full
        or args.answer_bytes is not None
        or args.batch_size is not None
        or args.compact
        or args.session_bytes is not None
    ):
        parser.error("use only the preapproved plan settings for prepared runs")
    cli = Path(sys.executable).with_name("invarlock")
    recipient = args.recipient.absolute() if args.recipient else cli
    if args.recipient is not None and not (
        recipient.is_file() and os.access(recipient, os.X_OK)
    ):
        parser.error("--recipient must name an executable file")
    root = args.root.absolute()
    if args.prepared:
        source = args.prepared.absolute()
        plan, trust, key = (
            source / "plan.json",
            source / "trust.json",
            source / "signing.pem",
        )
        approved, pins = load(plan, trust)
        if needs_external_review(approved):
            parser.error(
                "external assessments and reviewer ballots require frozen answers. "
                "Please use staged evaluation with a shared journal"
            )
        del approved
    root.mkdir(parents=True)
    if args.prepared:
        # Keep the original operator expectations across all subprocesses,
        # even if the prepared directory is replaced during the run.
        trust = root / "trust.json"
        atomic_write(trust, encode(pins))
    else:
        plan, trust, key = generate(
            root,
            full=args.full,
            batch_size=args.batch_size if args.batch_size is not None else 16,
            answer_bytes=args.answer_bytes or 0,
            session_bytes=args.session_bytes,
            compact=args.compact,
        )
        pins = read(trust, 64 * 1024)
    timings = {}
    started_ns = {}
    ended_ns = {}
    target = root / "recipient"
    recipient_trust = target / "trust.json"
    recipient_env = os.environ.copy()
    recipient_env.pop("PYTHONPATH", None)
    recipient_env.pop("PYTHONHOME", None)
    recipient_env.update(PYTHONNOUSERSITE="1", PYTHONSAFEPATH="1")

    def call(name, exe, *argv):
        receiving = argv[0] in {"verify", "report"}
        path = recipient_trust if receiving else trust
        if read(path, 64 * 1024) != pins:
            raise ValueError(f"{name} trust differs from original expectations")
        started_ns[name] = time.monotonic_ns()
        with (root / f"{name}.json").open("xb") as stream:
            subprocess.run(
                [exe, *argv, "--json"],
                cwd=target if receiving else root,
                env=recipient_env if receiving else None,
                stdout=stream,
                check=True,
            )
        ended_ns[name] = time.monotonic_ns()
        timings[name] = round((ended_ns[name] - started_ns[name]) / 1_000_000_000, 4)
        result = json.loads((root / f"{name}.json").read_bytes())
        profile = receiving or name in {"run-publish", "run-all"}
        if result.get("plan") != pins["plan"]:
            raise ValueError(f"{name} plan differs from original expectations")
        if profile or name == "preflight":
            if result.get("inventory") != pins["inventory"]:
                raise ValueError(f"{name} inventory differs from original expectations")
        if profile and result.get("signer") != pins["signer"]:
            raise ValueError(f"{name} signer differs from original expectations")
        return result

    common = ["evaluate", plan, "--workflow-trust", trust]
    parallel = ["--parallel-preflight"] if args.parallel_preflight else []
    before = call("preflight", cli, *common, "--preflight", *parallel)
    if args.full:
        check_full_preflight(before)
    common.extend(["--signing-key", key, "--journal", root / "journal"])
    if not args.uninterrupted:
        paused = call(
            "pause", cli, *common, "--workflow-stage", "baseline", "--max-batches", "1"
        )
        if args.full and paused["complete"]:
            raise ValueError("full baseline completed before the restart")
    roles = () if args.native_all else ("baseline", "subject", "checks", "judge")
    for role in roles:
        options = []
        if role == "checks" and args.check_workers is not None:
            options = ["--check-workers", str(args.check_workers)]
        stage = call("run-" + role, cli, *common, "--workflow-stage", role, *options)
        if not stage["complete"]:
            raise ValueError(f"incomplete {role} stage")
    phase = "all" if args.native_all else "publish"
    published = call(
        "run-" + phase,
        cli,
        *common,
        "--workflow-stage",
        phase,
        "--output",
        root / "evidence",
    )
    copied = shutil.copytree(root / "evidence", target / "evidence")
    # Supply recipient expectations separately from the copied evidence.
    atomic_write(recipient_trust, encode(pins))
    args_verify = [copied, "--trust-profile", recipient_trust]
    html = target / "review.html"
    if args.single_pass_report:
        profile = target / "profile.json"
        result = call(
            "verify-and-report",
            recipient,
            "verify",
            *args_verify,
            "--html",
            html,
            "--insights",
            profile,
        )
        report = json.loads(profile.read_bytes())
    else:
        result = call("verify", recipient, "verify", *args_verify)
        report = call("report", recipient, "report", *args_verify, "--html", html)
    if result != published or result != report or not result["verified"]:
        raise ValueError("recipient verification or report mismatch")
    html_bytes = html.stat().st_size if html.is_file() else 0
    if not html_bytes:
        raise ValueError("missing or empty recipient HTML report")
    if not args.prepared and result["policy_result"] != "pass":
        raise ValueError("unexpected synthetic policy outcome")
    if args.full:
        check_full_results(result["workflows"])
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    summary = {
        "execution": {
            "parallel_preflight": args.parallel_preflight,
            "check_workers": args.check_workers or 1,
            "pause_requested": not args.uninterrupted,
            "single_pass_report": args.single_pass_report,
        },
        "synthetic": result["synthetic"],
        "policy_result": result["policy_result"],
        "stages": stages(result),
        "answer_bytes_target": None if args.prepared else args.answer_bytes or 0,
        "storage": {
            k: before[k]
            for k in (
                "checkpoint_encoding",
                "projected_bytes",
                "projected_journal_bytes",
                "storage_warning",
            )
        },
        "deployments": before["deployments"],
        "scenarios": before["scenarios"],
        "sessions": before["sessions"],
        "matched": sum(w["variant_results"]["matched"] for w in result["workflows"]),
        **{
            field: {
                w["id"]: sum(c[field] for c in w["counts"].values())
                for w in result["workflows"]
            }
            for field in (
                "trials",
                "trial_attempts",
                "graded_trials",
                "trial_infrastructure_failures",
            )
        },
        "turns": sum(
            c["turns"] for w in result["workflows"] for c in w["counts"].values()
        ),
        "journal_bytes": sum(p.stat().st_size for p in (root / "journal").iterdir()),
        "transferred_bytes": result["bytes"],
        "html_bytes": html_bytes,
        "peak_child_rss_bytes": usage.ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        "seconds": timings,
        "cli_seconds": sum(timings.values()),
        "cli_invocations": len(timings),
        "review": result["review"],
    }
    if args.native_all:
        summary["execution"]["native_all"] = True
    for role, stats in summary["stages"].items():
        # A combined command has no separate deployment clocks.
        elapsed = None
        if not args.native_all:
            last = "run-" + role
            first = "pause" if role == "baseline" and "pause" in started_ns else last
            elapsed = (ended_ns[last] - started_ns[first]) / 1_000_000_000
        stats["final_answer_bytes"] = final_answer_bytes(copied, result, role)
        stats["wall_seconds"] = elapsed
        stats["tokens_per_second"] = (
            None
            if result["synthetic"] or not elapsed
            else stats["output_tokens"] / elapsed
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
