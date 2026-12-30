"""Collect disjoint coverage shards and validate their combined inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "scripts/ci/coverage.coveragerc"
CORE_PARTITIONS = {
    "core-capacity": (
        "tests/evaluation_comparison/test_default_resource_budget.py",
        "tests/evaluation_comparison/test_capacity.py",
    ),
    "core-reporting": (
        "tests/reporting",
        "tests/cli/test_captured_report_routing.py",
        "tests/cli/test_evaluation_cli_experience.py",
        "tests/cli/test_report_summary.py",
        "tests/cli/test_verification_job_summary.py",
        "tests/docs/test_hosted_guide_commands.py",
        "tests/docs/test_verification_failure_lab.py",
    ),
    "core-evidence": (
        "tests/core/test_captured_security_contracts.py",
        "tests/core/test_captured_receipt_contracts.py",
        "tests/evidence_packs",
        "tests/evidence_sets",
        "tests/evaluation_records/test_evidence_and_adapters.py",
        "tests/cli/test_import_journey.py",
        "tests/cli/test_import_validation.py",
        "tests/cli/test_import_scorer.py",
        "tests/docs/offline/test_capture.py",
        "tests/docs/test_receipt_examples.py",
        "tests/docs/offline/test_replay.py",
        "tests/docs/offline/test_handoff.py",
    ),
}
EXAMPLE_PARTITIONS = {
    "examples-journeys": (
        "tests/examples/test_evaluator_real_judge_journey.py",
        "tests/examples/test_live_evaluator_reference.py",
        "tests/examples/test_harness_model_handoff.py",
        "tests/examples/test_modelkit_real_journey.py",
        "tests/examples/test_modelkit_handoff.py",
        "tests/examples/test_captured_wheel_smoke.py",
        "tests/examples/test_top_level_example_scripts.py",
        "tests/examples/test_harness_model_reference.py",
        "tests/examples/test_modelkit_reference.py",
        "tests/examples/test_container_engine_reference.py",
        "tests/examples/test_acceptance_handoff_example.py",
        "tests/examples/test_quickstart.py",
        "tests/examples/test_answer_capture.py",
        "tests/examples/test_answer_capture_process.py",
        "tests/examples/test_bounded_command.py",
    ),
    "examples-parity": ("tests/integration/test_evaluator_parity.py",),
    # Start the two longest reference replays in separate worker pools.
    "examples-judge": (
        "tests/examples/test_priority_workflow_reference.py",
        "tests/examples/test_judge_measurements_reference.py",
        "tests/examples/test_judge_heldout_reference.py",
    ),
    "examples-judge-review": ("tests/examples/test_judge_measurements_review.py",),
    "examples-judge-priority": (
        "tests/examples/test_judge_pilot_reference.py",
        "tests/examples/test_priority_judge_reference.py",
        "tests/examples/test_live_judge_reference.py",
    ),
    "examples-comparisons": (
        "tests/examples/test_captured_reference.py",
        "tests/examples/test_hosted_service_reference.py",
        "tests/examples/test_evaluator_qualification_matrix.py",
        "tests/examples/test_ci_deployment_approval_example.py",
        "tests/examples/test_harness_model_comparison.py",
        "tests/examples/test_signed_transaction_costs.py",
    ),
}
# Start the larger groups early when staging caps simultaneous jobs.
SHARDS = (
    "core",
    "runtime",
    "support",
    "examples",
    *CORE_PARTITIONS,
    "judge-offline",
    "evidence-replay",
    *EXAMPLE_PARTITIONS,
)
# The minimum-Python marker policy excludes every integration parity case.
# Keep those paths in its comparison group instead of creating an empty job.
# Only the instrumented suite needs separate workers for offline evidence replay.
MINIMUM_PYTHON_SHARDS = tuple(
    shard for shard in SHARDS if shard not in {"examples-parity", "evidence-replay"}
)
FAST_MARKERS = "not integration and not slow and not manual and not gpu"
EXAMPLE_TESTS = (
    "tests/examples",
    "tests/docs/test_documentation.py",
    "tests/integration/test_evaluator_parity.py",
    "tests/evaluation_records/test_sdk_capture.py",
    "tests/evaluation_records/test_live_batch_capture.py",
    "tests/evaluation_records/test_live_capture_cli.py",
    "tests/evaluation_records/test_live_campaign_helpers.py",
    "tests/evaluation_records/test_live_harness_capture.py",
    "tests/evaluation_records/test_live_harness_serialization_recovery.py",
    "tests/evaluation_records/test_live_judge.py",
    "tests/evaluation_records/test_live_closure_judge.py",
    "tests/evaluation_records/test_live_http_service.py",
    "tests/evaluation_records/test_live_lighteval_resources.py",
    "tests/evaluation_records/test_live_model_worker.py",
    "tests/evaluation_records/test_live_network.py",
    "tests/evaluation_records/test_live_recipient.py",
    "tests/evaluation_records/test_live_recovery.py",
    "tests/evaluation_records/test_live_scalar_capture.py",
    "tests/evaluation_records/test_live_supervisor.py",
)
# These CLI and judge replays dominated the support and runtime coverage jobs.
# They use the core recipient. Tests of installed SDKs remain in their own jobs.
REPLAY_TESTS = (
    "tests/scripts/test_release_reference_journey.py",
    "tests/judge_measurements/test_inspect_judge.py",
    "tests/judge_measurements/test_inspect_collection.py",
    "tests/judge_measurements/test_inspect_capacity.py",
    "tests/judge_measurements/test_inspect_checkpoints.py",
    "tests/judge_measurements/test_judge_policy_boundary_matrix.py",
    "tests/judge_measurements/test_langfuse_journeys.py",
    "tests/judge_measurements/test_evaluator_capture_journeys.py",
    "tests/judge_measurements/test_interval_report_semantics.py",
    "tests/judge_measurements/test_evidence_acceptance.py",
)
# Both full coverage jobs have the model libraries. Minimum Python keeps
# these examples under its usual fast markers.
COVERAGE_RUNTIME_EXAMPLES = (
    "tests/examples/test_lm_evaluation_harness_example.py",
    "tests/examples/test_lm_evaluation_harness_completion.py",
    "tests/examples/test_lm_evaluation_harness_launcher.py",
    "tests/examples/test_lm_evaluation_harness_model_inputs.py",
    "tests/examples/test_integration_entrypoints.py",
)
# The runtime job already installs LinkChecker, NumPy, the Markdown renderer
# and tokenizers. Run their support checks there on both Python versions.
RUNTIME_SUPPORT_TESTS = (
    "tests/docs/test_external_links.py",
    "tests/scripts/test_core_wheel_consumers.py",
    "tests/scripts/test_package_rendering.py",
    "tests/scripts/test_qualification_render_preflight.py",
    "tests/scripts/test_qualification_render_gguf.py",
    "tests/scripts/test_qualification_render_multimodal.py",
)
# Coverage shares Inspect setup with the judge review tests. Minimum Python
# keeps these tests in the runtime job, without a marker filter.
JUDGE_ROOT = "tests/judge_measurements"
INSPECT_SDK_TEST = f"{JUDGE_ROOT}/test_live_inspect_sdk.py"
CONFIGURED_JUDGE_TEST = f"{JUDGE_ROOT}/test_configured.py"
JUDGE_TUTORIAL = "tests/docs/offline/test_judge.py"
COVERAGE_JUDGE_REVIEW = (INSPECT_SDK_TEST, CONFIGURED_JUDGE_TEST, JUDGE_TUTORIAL)
JUDGE_RUNTIME_TESTS = (
    INSPECT_SDK_TEST,
    f"{JUDGE_ROOT}/test_openai_compatible_collector.py",
    f"{JUDGE_ROOT}/test_openai_compatible_contract.py",
    f"{JUDGE_ROOT}/test_openai_compatible_replay.py",
    f"{JUDGE_ROOT}/test_openai_compatible_checkpoints.py",
    f"{JUDGE_ROOT}/test_openai_compatible_transport.py",
    f"{JUDGE_ROOT}/test_openai_compatible_workflows.py",
    f"{JUDGE_ROOT}/test_runner_diagnostics.py",
    CONFIGURED_JUDGE_TEST,
)
OFFLINE_JUDGE_TESTS = (
    JUDGE_ROOT,
    *(f"--ignore={path}" for path in JUDGE_RUNTIME_TESTS),
)
RUNTIME_TESTS = (
    "tests/diagnostics",
    "tests/runtime",
    "tests/runtime_providers",
    # The offline tutorials need HTTPX and NumPy on both Python versions.
    JUDGE_TUTORIAL,
    "tests/docs/offline/test_python.py",
    *JUDGE_RUNTIME_TESTS,
    *RUNTIME_SUPPORT_TESTS,
)
SUPPORT_TESTS = (
    "tests/ci/test_ci_dependency_installer.py",
    "tests/ci/test_combined_coverage_reports.py",
    "tests/ci/test_composite_action.py",
    "tests/ci/test_oci_isolation_workflow.py",
    "tests/ci/test_coverage_branch_rate.py",
    "tests/ci/test_coverage_files.py",
    "tests/ci/test_coverage_shards.py",
    "tests/ci/test_installed_parity.py",
    "tests/ci/test_pr_timings.py",
    "tests/ci/test_public_evidence_audit.py",
    "tests/ci/test_public_evidence_receipts.py",
    "tests/ci/test_public_text_check.py",
    "tests/ci/test_qualification_precheck.py",
    "tests/judge_measurements/test_statistics_calibration.py",
    "tests/scripts/test_authenticated_runtime_build.py",
    "tests/scripts/test_accelerate_checkpoint_files.py",
    "tests/scripts/test_benchmarks.py",
    "tests/scripts/test_build_cache_free_lm_eval_wheel.py",
    "tests/scripts/test_build_hardened_accelerate_wheel.py",
    "tests/scripts/test_hardened_accelerate_audit.py",
    "tests/scripts/test_hardened_accelerate_installed.py",
    "tests/scripts/test_build_restricted_openai_evals_wheel.py",
    "tests/scripts/test_restricted_pillow.py",
    "tests/scripts/test_check_repo_cruft.py",
    "tests/scripts/test_cve_audit.py",
    "tests/scripts/test_filter_scorecard_sarif.py",
    "tests/scripts/test_first_party_distribution_validation.py",
    "tests/scripts/test_installed_pip_audit.py",
    "tests/scripts/test_package_readme.py",
    "tests/scripts/test_prepare_qualification_suites.py",
    "tests/scripts/test_prepare_workflow_canary.py",
    "tests/scripts/test_qualification_candidate_wheels.py",
    "tests/scripts/test_qualification_receipt_check.py",
    "tests/scripts/test_qualification_source.py",
    "tests/scripts/test_refresh_pinned_requirements.py",
    "tests/scripts/test_release_distribution_validation_edges.py",
    "tests/scripts/test_release_preflight.py",
    "tests/scripts/test_release_preflight_adversarial.py",
    "tests/scripts/test_release_preflight_edges.py",
    "tests/scripts/test_release_reference_journey.py",
    "tests/scripts/test_run_pip_audit.py",
    "tests/scripts/test_runtime_qualification.py",
    "tests/scripts/test_runtime_qualification_inputs.py",
    "tests/scripts/test_runtime_qualification_edges.py",
    "tests/scripts/test_runtime_qualification_security.py",
    "tests/runtime/test_tensorrt_llm_canary_preflight.py",
    "tests/scripts/test_sync_packaged_contracts.py",
    "tests/scripts/test_sync_packaged_public_evidence.py",
    "tests/scripts/test_tagged_release_candidate.py",
    "tests/scripts/test_verify_hosted_distributions.py",
    "tests/scripts/test_verify_hosted_distributions_edges.py",
)


def _example_selection(*runtime_paths: str) -> list[str]:
    moved = {path for paths in EXAMPLE_PARTITIONS.values() for path in paths}
    moved.update(runtime_paths)
    return [
        *(path for path in EXAMPLE_TESTS if path not in moved),
        *(f"--ignore={path}" for path in sorted(moved)),
    ]


def selection(shard: str) -> list[str]:
    if shard == "core":
        return [
            "tests",
            "-m",
            FAST_MARKERS,
            *(f"--ignore={path}" for path in EXAMPLE_TESTS),
            f"--ignore={JUDGE_ROOT}",
            *(f"--ignore={path}" for path in RUNTIME_TESTS),
            *(f"--ignore={path}" for path in SUPPORT_TESTS),
            *(
                f"--ignore={path}"
                for paths in CORE_PARTITIONS.values()
                for path in paths
            ),
        ]
    if shard in CORE_PARTITIONS:
        return [*CORE_PARTITIONS[shard], "-m", FAST_MARKERS]
    if shard == "examples-judge-review":
        return [*EXAMPLE_PARTITIONS[shard], *COVERAGE_JUDGE_REVIEW]
    if shard in EXAMPLE_PARTITIONS:
        return list(EXAMPLE_PARTITIONS[shard])
    if shard == "examples":
        return _example_selection(*COVERAGE_RUNTIME_EXAMPLES)
    if shard == "evidence-replay":
        return list(REPLAY_TESTS)
    if shard == "support":
        return [path for path in SUPPORT_TESTS if path not in REPLAY_TESTS]
    if shard in {"runtime", "judge-offline"}:
        if shard == "runtime":
            paths = [
                path for path in RUNTIME_TESTS if path not in COVERAGE_JUDGE_REVIEW
            ]
            paths.extend(COVERAGE_RUNTIME_EXAMPLES)
        else:
            paths = list(OFFLINE_JUDGE_TESTS)
        return [
            *paths,
            *(
                f"--ignore={path}"
                for path in (*SUPPORT_TESTS, *REPLAY_TESTS)
                if any(path.startswith(f"{root}/") for root in paths)
            ),
        ]
    raise ValueError(f"unknown coverage shard: {shard}")


def test_selection(shard: str) -> list[str]:
    """Keep runtime and offline judge cases unrestricted in the behavior suite."""
    if shard == "supplement":
        # Supplemental release checks must still include non-fast cases from
        # files whose fast tests moved to independent measured partitions.
        moved = {
            f"--ignore={path}" for paths in CORE_PARTITIONS.values() for path in paths
        }
        arguments = [
            argument for argument in selection("core") if argument not in moved
        ]
        arguments[arguments.index(FAST_MARKERS)] = (
            "integration or slow or manual or gpu"
        )
        return arguments
    if shard == "core" or shard in CORE_PARTITIONS:
        return selection(shard)
    if shard == "runtime":
        return list(RUNTIME_TESTS)
    if shard == "judge-offline":
        return list(OFFLINE_JUDGE_TESTS)
    if shard == "support":
        arguments = [
            path
            for path in SUPPORT_TESTS
            if not any(
                path.startswith(f"{root}/") for root in (*RUNTIME_TESTS, JUDGE_ROOT)
            )
        ]
    elif shard == "examples":
        arguments = _example_selection()
    elif shard == "examples-judge-review":
        arguments = list(EXAMPLE_PARTITIONS[shard])
    else:
        arguments = selection(shard)
    if shard == "examples-comparisons":
        arguments.extend(EXAMPLE_PARTITIONS["examples-parity"])
    return [*arguments, "-m", FAST_MARKERS]


def worker_args(shard: str, workers: int) -> list[str]:
    if not workers:
        return []
    # Each reference file materializes an expensive, module-scoped archive.
    # Dispatch independent capacity and replay cases individually so that
    # one worker doesn't start with a block of expensive cases.
    strategy = {
        "examples-judge-priority": "loadfile",
        "core-capacity": "loadgroup",
        "evidence-replay": "loadgroup",
    }.get(shard, "worksteal")
    return ["-n", str(workers), f"--dist={strategy}"]


def test(shard: str, workers: int) -> int:
    """Run a selected behavior partition without coverage."""
    if workers < 0:
        raise ValueError("workers must be nonnegative")
    arguments = test_selection(shard)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(str(ROOT / path) for path in ("src", "."))
    command = [sys.executable, "-m", "pytest", "-q", "--durations=20", *arguments]
    command.extend(worker_args(shard, workers))
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


def source_identity(snapshot: dict[str, str] | None = None) -> str:
    """Bind local edits as well as the commit, without storing source contents."""
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT)
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
    )
    digest = hashlib.sha256(commit)
    if snapshot is not None:
        snapshot.clear()
        snapshot["HEAD"] = commit.decode().strip()
    for relative in sorted(set(files.split(b"\0")) - {b""}):
        path = ROOT / os.fsdecode(relative)
        digest.update(relative + b"\0")
        if path.is_symlink():
            content = b"link\0" + os.fsencode(os.readlink(path))
        elif path.is_file():
            content = b"file\0" + path.read_bytes()
        else:
            content = b"deleted\0"
        file_digest = hashlib.sha256(content)
        digest.update(file_digest.digest())
        if snapshot is not None:
            snapshot[os.fsdecode(relative)] = file_digest.hexdigest()
    return digest.hexdigest()


def pytest_collection_finish(session) -> None:
    """The collector plugin records pytest's actual selected node IDs."""
    destination = os.environ.get("INVARLOCK_COVERAGE_INVENTORY")
    if destination and session.items:
        path = Path(destination)
        temporary = path.with_suffix(f".{os.getpid()}.json")
        temporary.write_text(
            json.dumps(sorted(item.nodeid for item in session.items)) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _inventory(path: Path) -> list[str]:
    items = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(items, list)
        or not items
        or any(not isinstance(item, str) or "::" not in item for item in items)
        or len(set(items)) != len(items)
    ):
        raise ValueError(f"invalid or empty test inventory: {path}")
    return items


def _data_digest(path: Path) -> str:
    from coverage import CoverageData

    data = CoverageData(basename=str(path))
    data.read()
    if not data.has_arcs() or not data.measured_files():
        raise ValueError(f"missing branch coverage data: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_path(relative: str) -> str:
    path = PurePosixPath(relative)
    if not relative or "\\" in relative or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"invalid relative coverage source: {relative}")
    source = (ROOT / path).resolve()
    if not source.is_relative_to(ROOT.resolve()):
        raise ValueError(f"coverage source escapes the checkout: {relative}")
    return str(source)


def run(shard: str, artifact_dir: Path, workers: int) -> int:
    if workers < 0:
        raise ValueError("workers must be nonnegative")
    arguments = selection(shard)
    destination = artifact_dir.resolve() / shard
    destination.mkdir(parents=True, exist_ok=True)
    # Never let an interrupted retry inherit the previous attempt's success.
    manifest = destination / "manifest.json"
    before: dict[str, str] = {}
    identity = source_identity(before)
    _write_json(manifest, {"version": 1, "shard": shard, "status": "running"})
    inventory = destination / "inventory.json"
    inventory.unlink(missing_ok=True)
    data = destination / ".coverage"
    data.unlink(missing_ok=True)
    env = dict(os.environ)
    env["COVERAGE_FILE"] = str(data)
    env["INVARLOCK_COVERAGE_INVENTORY"] = str(inventory)
    # The coverage plugins are loaded explicitly below so the shard environment
    # is deterministic. Entry-point autoload would register them a second time
    # in a clean environment and can also admit unrelated ambient plugins.
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        str(ROOT / path) for path in ("scripts/ci", "src", ".")
    )
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "coverage_runner",
        "-p",
        "pytest_cov.plugin",
        "-p",
        "xdist.plugin",
    ]
    command.extend(worker_args(shard, workers))
    command.extend(
        [
            "-q",
            *arguments,
            "--cov",
            f"--cov-config={CONFIG}",
            "--cov-branch",
            "--cov-report=",
            "--durations=20",
            f"--junitxml={destination / 'junit.xml'}",
        ]
    )
    started = time.monotonic()
    result = subprocess.run(command, cwd=ROOT, env=env, check=False)
    record = {
        "version": 1,
        "shard": shard,
        "status": "failed",
        "source_identity": identity,
        "exit_code": result.returncode,
        "duration_seconds": time.monotonic() - started,
    }
    _write_json(manifest, record)
    if result.returncode:
        return result.returncode
    after: dict[str, str] = {}
    if source_identity(after) != identity:
        changed = sorted(
            path
            for path in before.keys() | after.keys()
            if before.get(path) != after.get(path)
        )
        record["changed_source_paths"] = changed
        _write_json(manifest, record)
        raise ValueError(
            "source files changed while coverage was running: "
            + json.dumps(changed, ensure_ascii=True)
        )
    record.update(
        status="passed",
        inventory=_inventory(inventory),
        data_sha256=_data_digest(data),
    )
    _write_json(manifest, record)
    return 0


def combine(artifact_dir: Path, output: Path) -> None:
    from coverage import CoverageData

    identity = source_identity()
    manifests = sorted(artifact_dir.glob("*/manifest.json"))
    if {path.parent.name for path in manifests} != set(SHARDS):
        raise ValueError(f"coverage requires exactly these shards: {', '.join(SHARDS)}")
    seen: set[str] = set()
    data_paths = []
    for manifest in manifests:
        record = json.loads(manifest.read_text(encoding="utf-8"))
        shard = manifest.parent.name
        if (
            not isinstance(record, dict)
            or record.get("version") != 1
            or record.get("shard") != shard
            or record.get("status") != "passed"
            or record.get("exit_code") != 0
            or record.get("source_identity") != identity
        ):
            raise ValueError(f"failed or mismatched coverage shard: {shard}")
        inventory = _inventory(manifest.parent / "inventory.json")
        if record.get("inventory") != inventory or seen.intersection(inventory):
            raise ValueError(f"changed or overlapping coverage inventory: {shard}")
        seen.update(inventory)
        data = manifest.parent / ".coverage"
        if record.get("data_sha256") != _data_digest(data):
            raise ValueError(f"changed coverage data: {shard}")
        data_paths.append(str(data))
    output.parent.mkdir(parents=True, exist_ok=True)
    # Keep readers and writers separate, and never reuse a previous combined file.
    with TemporaryDirectory(
        prefix=".coverage-combine-", dir=output.parent
    ) as temporary:
        combined = CoverageData(basename=str(Path(temporary) / ".coverage"))
        for path in data_paths:
            shard_data = CoverageData(basename=path)
            shard_data.read()
            source_paths = {
                name: _source_path(name) for name in shard_data.measured_files()
            }
            combined.update(shard_data, map_path=source_paths.__getitem__)
        combined.write()
        os.replace(combined.data_filename(), output)
    print(f"Combined {len(SHARDS)} coverage shards with {len(seen)} unique tests.")


def main(argv: list[str] | None = None) -> int:
    from coverage.exceptions import CoverageException

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    runner.add_argument("shard", choices=SHARDS)
    runner.add_argument("--artifact-dir", type=Path, default=Path("artifacts/coverage"))
    runner.add_argument("--workers", type=int, default=2)
    behavior = commands.add_parser("test")
    behavior.add_argument("shard", choices=MINIMUM_PYTHON_SHARDS)
    behavior.add_argument("--workers", type=int, default=2)
    supplement = commands.add_parser("supplement")
    supplement.add_argument("--workers", type=int, default=2)
    merger = commands.add_parser("combine")
    merger.add_argument("artifact_dir", type=Path)
    merger.add_argument("--output", type=Path, default=Path(".coverage"))
    args = parser.parse_args(argv)
    try:
        if args.command == "supplement":
            return test("supplement", args.workers)
        if args.command == "test":
            return test(args.shard, args.workers)
        if args.command == "run":
            return run(args.shard, args.artifact_dir, args.workers)
        combine(args.artifact_dir, args.output)
    except (
        OSError,
        ValueError,
        subprocess.CalledProcessError,
        CoverageException,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
