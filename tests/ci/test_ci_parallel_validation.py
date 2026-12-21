"""Parallel CI must retain its required gates and exact replay workload."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts.ci import coverage_runner


@pytest.mark.parametrize(
    ("shard", "paths"),
    [
        (
            "core-capacity",
            {
                "tests/evaluation_comparison/test_capacity.py",
                "tests/evaluation_comparison/test_default_resource_budget.py",
            },
        ),
        (
            "core-reporting",
            {
                "tests/reporting",
                "tests/cli/test_captured_report_routing.py",
                "tests/cli/test_evaluation_cli_experience.py",
                "tests/cli/test_report_summary.py",
                "tests/cli/test_verification_job_summary.py",
                "tests/docs/test_hosted_guide_commands.py",
                "tests/docs/test_verification_failure_lab.py",
            },
        ),
        (
            "core-evidence",
            {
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
            },
        ),
    ],
)
def test_core_partitions_preserve_fast_and_supplemental_cases(shard, paths):
    selected = coverage_runner.selection(shard)
    assert set(selected[:-2]) == paths
    assert selected[-2:] == ["-m", coverage_runner.FAST_MARKERS]
    for path in paths:
        assert f"--ignore={path}" in coverage_runner.selection("core")
        assert f"--ignore={path}" not in coverage_runner.test_selection("supplement")


def test_comparison_and_journey_partitions_preserve_all_moved_files():
    partitions = coverage_runner.EXAMPLE_PARTITIONS
    assert partitions["examples-parity"] == (
        "tests/integration/test_evaluator_parity.py",
    )
    first, *remaining = coverage_runner.selection("examples-comparisons")
    assert first == "tests/examples/test_captured_reference.py"
    assert set(remaining) == {
        "tests/examples/test_evaluator_qualification_matrix.py",
        "tests/examples/test_hosted_service_reference.py",
        "tests/examples/test_ci_deployment_approval_example.py",
        "tests/examples/test_harness_model_comparison.py",
        "tests/examples/test_signed_transaction_costs.py",
    }
    assert set(partitions["examples-journeys"]) == {
        "tests/examples/test_modelkit_real_journey.py",
        "tests/examples/test_modelkit_handoff.py",
        "tests/examples/test_captured_wheel_smoke.py",
        "tests/examples/test_top_level_example_scripts.py",
        "tests/examples/test_evaluator_real_judge_journey.py",
        "tests/examples/test_live_evaluator_reference.py",
        "tests/examples/test_harness_model_reference.py",
        "tests/examples/test_harness_model_handoff.py",
        "tests/examples/test_modelkit_reference.py",
        "tests/examples/test_container_engine_reference.py",
        "tests/examples/test_acceptance_handoff_example.py",
        "tests/examples/test_quickstart.py",
        "tests/examples/test_answer_capture.py",
        "tests/examples/test_answer_capture_process.py",
        "tests/examples/test_bounded_command.py",
    }
    moved = [path for paths in partitions.values() for path in paths]
    assert len(moved) == len(set(moved))
    assert all(
        f"--ignore={path}" in coverage_runner.selection("examples") for path in moved
    )


@pytest.mark.parametrize("result", ["success", "failure", "cancelled", "skipped", ""])
@pytest.mark.parametrize(
    "dependency", ["TEST_RESULT", "PACKAGE_RESULT", "PARITY_RESULT"]
)
def test_minimum_python_gate_requires_every_independent_check(result, dependency):
    jobs = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())["jobs"]
    gate = jobs["minimum-python"]
    assert set(gate["needs"]) == {
        "minimum-python-tests",
        "minimum-python-packages",
        "minimum-python-parity",
    }
    assert "always()" in gate["if"]
    step = next(
        s for s in gate["steps"] if s["name"] == "Require every minimum-Python check"
    )
    assert step["env"] == {
        "TEST_RESULT": "${{ needs.minimum-python-tests.result }}",
        "PACKAGE_RESULT": "${{ needs.minimum-python-packages.result }}",
        "PARITY_RESULT": "${{ needs.minimum-python-parity.result }}",
    }
    env = {**os.environ, **dict.fromkeys(step["env"], "success")}
    env[dependency] = result
    completed = subprocess.run(["bash", "-c", step["run"]], env=env, check=False)
    assert (completed.returncode == 0) == (result == "success")


def test_judge_replays_have_independent_disjoint_partitions():
    expected = {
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
    }
    partitions = {
        name: paths
        for name, paths in coverage_runner.EXAMPLE_PARTITIONS.items()
        if name.startswith("examples-judge")
    }
    assert partitions == expected
    for paths in expected.values():
        for path in paths:
            assert f"--ignore={path}" in coverage_runner.selection("examples")


@pytest.mark.parametrize(
    ("workflow", "job"),
    [
        ("ci.yml", "coverage-tests"),
        ("ci.yml", "minimum-python-tests"),
        ("release.yml", "coverage_shards"),
    ],
)
def test_every_workflow_collects_all_required_shards(workflow, job):
    jobs = yaml.safe_load((Path(".github/workflows") / workflow).read_text())["jobs"]
    expected = (
        coverage_runner.MINIMUM_PYTHON_SHARDS
        if job == "minimum-python-tests"
        else coverage_runner.SHARDS
    )
    assert jobs[job]["strategy"]["matrix"]["shard"] == list(expected)
    makefile = Path("Makefile").read_text()
    shards = re.search(r"(?m)^COVERAGE_SHARDS := (.+)$", makefile)
    assert shards is not None
    assert shards.group(1).split() == list(coverage_runner.SHARDS)


@pytest.mark.parametrize("result", ["success", "failure", "cancelled", "skipped", ""])
@pytest.mark.parametrize(
    "dependency", ["SMOKE_RESULT", "CHECK_RESULT", "PACKAGE_RESULT", "PARITY_RESULT"]
)
def test_required_verification_gate_rejects_every_unsuccessful_dependency(
    result, dependency
):
    jobs = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())["jobs"]
    gate = jobs["verify-fast"]
    assert set(gate["needs"]) == {
        "quick-feedback",
        "verify-checks",
        "verify-packages",
        "evaluator-parity",
    }
    assert "always()" in gate["if"]
    assert "inputs.full" in gate["if"]
    step = next(
        step
        for step in gate["steps"]
        if step["name"] == "Require every verification check"
    )
    assert step["env"] == {
        "SMOKE_RESULT": "${{ needs.quick-feedback.result }}",
        "CHECK_RESULT": "${{ needs.verify-checks.result }}",
        "PACKAGE_RESULT": "${{ needs.verify-packages.result }}",
        "PARITY_RESULT": "${{ needs.evaluator-parity.result }}",
    }
    env = {**os.environ, **dict.fromkeys(step["env"], "success")}
    env[dependency] = result
    completed = subprocess.run(["bash", "-c", step["run"]], env=env, check=False)
    assert (completed.returncode == 0) == (result == "success")
    assert set(jobs["coverage"]["needs"]) == {"coverage-tests", "verify-fast"}


def test_parallel_parity_retains_the_isolated_installed_recipient_command():
    jobs = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())["jobs"]
    parity = jobs["evaluator-parity"]
    commands = [step.get("run", "") for step in parity["steps"]]
    assert commands[-1] == (
        "INVARLOCK_REPLAY_RETAINED_CAMPAIGNS=0 "
        "PYTHON=python bash scripts/evaluator_parity_gate.sh"
    )
    assert any("bash scripts/ci/install_local_wheel.sh" in run for run in commands)
    wheel = Path("scripts/ci/install_local_wheel.sh").read_text()
    assert "--no-deps --force-reinstall dist/*.whl" in wheel


def test_reporting_lock_preserves_versions_without_restoring_the_runtime_cache():
    jobs = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())["jobs"]
    report = jobs["coverage"]
    setup = next(step for step in report["steps"] if step["name"] == "Set up Python")
    assert "cache" not in setup["with"]
    commands = "\n".join(step.get("run", "") for step in report["steps"])
    assert "bash scripts/ci/install_dependencies.sh report py313" in commands
    installer = Path("scripts/ci/install_dependencies.sh").read_text()
    assert "--require-hashes --no-config" in installer
    assert '"$locks/coverage-report-$tag.txt"' in installer
    assert "make coverage-report" in commands
    locks = Path("requirements/workflows")

    def versions(name):
        return dict(
            re.findall(r"(?m)^([\w.-]+)==([^ \\\n]+)", (locks / name).read_text())
        )

    reporting = versions("coverage-report-py313.txt")
    measured = versions("ci-hf-py313.txt")
    assert {
        "coverage",
        "cryptography",
        "build",
        "setuptools",
        "wheel",
    } <= reporting.keys()
    assert not {"torch", "transformers", "accelerate"} & reporting.keys()
    assert all(measured[name] == version for name, version in reporting.items())


def test_main_ci_does_not_transfer_the_shared_model_wheel_cache():
    jobs = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())["jobs"]
    for name, job in jobs.items():
        for step in job.get("steps", []):
            if step.get("uses", "").startswith("actions/setup-python@"):
                # Restoring the multi-GB cache exceeded account egress limits
                # and delayed setup by 12 minutes before any checks could run.
                assert "cache" not in step.get("with", {}), name
                assert "cache-dependency-path" not in step.get("with", {}), name
