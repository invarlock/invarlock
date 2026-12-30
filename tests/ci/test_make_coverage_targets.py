from __future__ import annotations

import configparser
import re
import subprocess
import tomllib
from collections import Counter
from pathlib import Path

from tests._support_repository_contracts import MakefileContract

ROOT = Path(__file__).resolve().parents[2]
MAKE = MakefileContract.read(ROOT / "Makefile")
MAKEFILE = MAKE.text
QUALIFICATION_COVERAGE_CONFIG = (
    ROOT / "scripts" / "qualification.coveragerc"
).read_text(encoding="utf-8")


def test_coverage_uses_pytest_cov_with_an_individual_file_ratchet() -> None:
    block = MAKE.target("coverage").text
    assert "--cov=src/invarlock" in block
    assert "--cov-branch" in block
    assert "--cov-fail-under=95" in block
    assert "$(MAKE) coverage-core-report" in block
    file_gate = MAKE.target("coverage-check-files").text
    assert (
        "scripts/ci/coverage_files.py --rcfile=pyproject.toml --fail-under=95 --group=core"
        in file_gate
    )
    assert "check_coverage_thresholds.py" not in MAKEFILE
    assert "scripts/evidence_packs" not in MAKEFILE
    assert "--fail-under=80" not in MAKEFILE
    assert "COVERAGE_FILE=$(COVERAGE_CORE_FILE)" in block
    assert "COVERAGE_FILE=$(COVERAGE_CORE_FILE)" in file_gate


def test_runtime_coverage_has_a_separate_parallel_ratchet() -> None:
    block = MAKE.target("coverage-runtime").text
    config = (ROOT / "scripts" / "runtime.coveragerc").read_text(encoding="utf-8")
    assert "--cov --cov-config=scripts/runtime.coveragerc" in block
    assert "src/invarlock/diagnostics" in config
    assert "src/invarlock/runtime_providers" in config
    assert "src/invarlock/judge_measurements" in config
    assert "--cov-branch" in block
    assert "--cov-fail-under=95" in block
    assert "--fail-under=95" in MAKE.target("coverage-runtime-report").text
    assert (
        "scripts/ci/coverage_files.py --rcfile=scripts/runtime.coveragerc --fail-under=95 --group=runtime"
        in MAKE.target("coverage-runtime-report").text
    )
    assert "COVERAGE_RUNTIME_MIN" not in MAKEFILE
    assert "coverage-runtime: coverage-linux-check" in MAKEFILE
    assert 'test "$$(uname -s)" = Linux' in MAKEFILE
    assert "COVERAGE_FILE=$(COVERAGE_RUNTIME_FILE)" in block
    assert "PYTHONPATH=src" in block


def test_qualification_scripts_have_an_individual_branch_coverage_ratchet() -> None:
    block = MAKE.target("coverage-qualification").text
    report = MAKE.target("coverage-qualification-report").text
    files = report.split(
        "scripts/ci/coverage_files.py --rcfile=scripts/qualification.coveragerc --fail-under=95",
        1,
    )[1].split()
    for script in (
        "authenticated_runtime_build.py",
        "prepare_workflow_canary.py",
        "qualification_candidate_wheels.py",
        "qualification_precheck.py",
        "qualification_receipt_check.py",
        "qualification_render_preflight.py",
        "qualification_source.py",
        "runtime_qualification.py",
        "tensorrt_llm_canary_preflight.py",
    ):
        assert f"scripts/{script}" in files
        assert f"scripts/{script}" in QUALIFICATION_COVERAGE_CONFIG
    assert "tests/runtime/test_tensorrt_llm_canary_preflight.py" in block
    assert "PYTHONPATH=src" in block
    assert "--cov-config=scripts/qualification.coveragerc" in block
    assert "--cov-branch" in block
    assert "--cov-fail-under=95" in block
    assert "$(PYTEST_WORKER_ARGS)" in block
    assert "COVERAGE_FILE=$(COVERAGE_QUALIFICATION_FILE)" in block


def test_release_helpers_have_an_individual_branch_coverage_ratchet() -> None:
    block = MAKE.target("coverage-release").text
    report = MAKE.target("coverage-release-report").text
    files = report.split(
        "scripts/ci/coverage_files.py --rcfile=scripts/release.coveragerc --fail-under=95",
        1,
    )[1].split()
    for script in (
        "distribution_metadata.py",
        "first_party_distribution_validation.py",
        "release_distribution_validation.py",
        "release_preflight.py",
        "release_reference_journey.py",
        "tagged_release_candidate.py",
        "verify_hosted_distributions.py",
    ):
        assert f"scripts/release/{script}" in files
    assert "--cov-config=scripts/release.coveragerc" in block
    assert "--cov-branch" in block
    assert "--cov-fail-under=95" in block
    assert "$(PYTEST_WORKER_ARGS)" in block
    assert "COVERAGE_FILE=$(COVERAGE_RELEASE_FILE)" in block


def test_example_launchers_have_an_individual_branch_coverage_ratchet() -> None:
    block = MAKE.target("coverage-examples").text
    assert set(MAKE.target("coverage-examples-report").prerequisites) == {
        "coverage-examples-summary",
        "coverage-examples-thresholds",
        "evaluator-qualification",
    }
    qualification = MAKE.target("evaluator-qualification").text
    assert "matrix.py verify\n" in qualification
    assert "$(MAKE) evaluator-replayable-imports" in qualification
    assert (
        "matrix.py verify-replayable"
        in MAKE.target("evaluator-replayable-imports").text
    )
    report = MAKE.target("coverage-examples-thresholds").text
    assert "tests/examples" in block
    # The worked report launchers are exercised outside tests/examples.
    assert "$(WORKED_REVIEW_TESTS)" in block
    assert "$(WORKED_REVIEW_TESTS)" in MAKE.target("docs-examples").text
    assert "--cov=examples" in block
    assert "--cov-config=scripts/examples.coveragerc" in block
    config = (ROOT / "scripts" / "examples.coveragerc").read_text(encoding="utf-8")
    assert "source =\n    examples" in config
    assert "if __name__ == .__main__.:" in config
    assert "fail_under" not in config
    assert "--cov-branch" in block
    assert "--cov-fail-under" not in block
    assert "grep -Ev '^(#|$$)' examples/coverage-exemptions.txt" in report
    assert '--omit="$$exemptions" --fail-under=95' in report
    assert (
        "scripts/ci/coverage_files.py --rcfile=pyproject.toml --fail-under=95 --group=examples $(RELEASE_EXAMPLE_COVERAGE_FILES)"
        in report
    )
    assert "$(PYTEST_WORKER_ARGS)" in block
    assert "COVERAGE_FILE=$(COVERAGE_EXAMPLES_FILE)" in block
    for source in (
        "examples/ci/standalone-consumer/review/verify_deployment_receipt.py",
        "examples/evaluator-qualification/measure_signed_transactions.py",
        "examples/quickstart/run.py",
    ):
        assert source in MAKEFILE


def test_maintenance_scripts_participate_in_repo_branch_coverage() -> None:
    block = MAKE.target("coverage-maintenance").text
    report = MAKE.target("coverage-maintenance-report").text
    config = (ROOT / "scripts" / "maintenance.coveragerc").read_text(encoding="utf-8")
    for test_file in (
        "test_coverage_branch_rate.py",
        "test_public_evidence_audit.py",
        "test_public_evidence_receipts.py",
        "test_public_text_check.py",
        "test_statistics_calibration.py",
        "test_check_repo_cruft.py",
        "test_sync_packaged_contracts.py",
        "test_sync_packaged_public_evidence.py",
        "test_prepare_qualification_suites.py",
        "test_cve_audit.py",
        "test_filter_scorecard_sarif.py",
        "test_run_pip_audit.py",
    ):
        assert test_file in block
    assert "--cov-config=scripts/maintenance.coveragerc" in block
    assert "--cov-fail-under=95" in block
    assert "COVERAGE_FILE=$(COVERAGE_MAINTENANCE_FILE)" in block
    assert (
        "scripts/ci/coverage_files.py --rcfile=scripts/maintenance.coveragerc --fail-under=95 --group=maintenance"
        in report
    )
    assert "scripts/checks/*.py" in config
    assert "scripts/prepare_qualification_suites.py" in config
    assert "scripts/security/*.py" in config


def test_every_maintained_script_is_assigned_to_one_coverage_surface() -> None:
    tracked = {
        line
        for line in subprocess.check_output(
            [
                "git",
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "scripts/*.py",
                "scripts/**/*.py",
            ],
            cwd=ROOT,
            text=True,
        ).splitlines()
        if not line.endswith("/__init__.py") and (ROOT / line).is_file()
    }
    assigned: Counter[str] = Counter()
    for relative in (
        "scripts/qualification.coveragerc",
        "scripts/release.coveragerc",
        "scripts/maintenance.coveragerc",
    ):
        config = configparser.ConfigParser()
        config.read(ROOT / relative)
        for pattern in filter(None, config["run"]["include"].splitlines()):
            assigned.update(
                path.relative_to(ROOT).as_posix()
                for path in ROOT.glob(pattern.strip())
                if path.is_file() and not path.name.startswith("__init__")
            )

    assert assigned == Counter(tracked)


def test_every_ratchet_example_module_is_collected_for_coverage() -> None:
    block = MAKE.target("coverage-examples").text
    selectors = set(re.findall(r"--cov=([^ \\\n]+)", block))
    maintained = sorted((ROOT / "examples").rglob("*.py"))

    missing: list[str] = []
    for source in maintained:
        if source.name == "__init__.py":
            continue
        relative = source.relative_to(ROOT).as_posix()
        module = relative.removesuffix(".py").replace("/", ".")
        covered = any(
            module == selector
            or module.startswith(f"{selector}.")
            or ("/" in selector and relative.startswith(f"{selector.rstrip('/')}/"))
            for selector in selectors
        )
        if not covered:
            missing.append(relative)

    assert missing == [], f"example modules omitted from coverage collection: {missing}"


def test_coverage_configuration_is_the_core_surface() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    run = pyproject["tool"]["coverage"]["run"]
    report = pyproject["tool"]["coverage"]["report"]
    assert run["source"] == ["src/invarlock"]
    assert report["fail_under"] == 95
    assert "include" not in report


def test_fast_and_parallel_lanes_share_the_same_selector() -> None:
    assert "test-parallel: PYTEST_WORKERS = auto" in MAKEFILE
    assert "$(MAKE) test-fast PYTEST_WORKERS=$(PYTEST_WORKERS)" in MAKEFILE
    assert "not integration and not slow and not manual and not gpu" in MAKEFILE
    assert "coverage-enforce-parallel: PYTEST_WORKERS = 2" in MAKEFILE


def test_combined_branch_check_requires_all_six_reports(tmp_path: Path) -> None:
    domains = "core runtime qualification release examples maintenance".split()
    recipe = MAKE.target("coverage-report").text
    # Exercise the actual ordering, with small stand-ins for collection and reporting.
    targets = "".join(
        f"coverage-{domain}-report:\n"
        "\ttest -f combined\n"
        f'\ttest "$(FAIL)" != {domain}\n'
        f'\ttest "$(COVERAGE_{domain.upper()}_FILE)" = combined\n'
        f"\ttouch {domain}\n"
        for domain in domains
    )
    (tmp_path / "Makefile").write_text("coverage-linux-check:\n" + recipe + targets)
    (tmp_path / "probe.sh").write_text(
        'case "$1" in\n'
        "scripts/ci/coverage_runner.py) touch combined ;;\n"
        "scripts/checks/check_coverage_branch_rate.py) "
        f"cat {' '.join(domains)} && touch checked ;;\n"
        "*) exit 1 ;;\nesac\n"
    )
    command = [
        "make",
        "coverage-report",
        "PYTHON=sh probe.sh",
        "COVERAGE_TARGET_JOBS=3",
        "COVERAGE_COMBINED_FILE=combined",
    ]
    failed = subprocess.run([*command, "FAIL=runtime"], cwd=tmp_path, check=False)
    assert failed.returncode != 0
    assert not (tmp_path / "checked").exists()
    for name in ["combined", *domains]:
        (tmp_path / name).unlink(missing_ok=True)
    subprocess.run(command, cwd=tmp_path, check=True)
    assert (tmp_path / "checked").exists()


def test_primary_verification_and_coverage_targets_default_to_parallel() -> None:
    assert "VERIFY_TARGET_JOBS ?= 3" in MAKEFILE
    assert "verify: PYTEST_WORKERS = 2" in MAKEFILE
    assert "verify-fast: PYTEST_WORKERS = 2" in MAKEFILE
    assert "COVERAGE_TARGET_JOBS ?= 3" in MAKEFILE
    assert "coverage-enforce: PYTEST_WORKERS = 2" in MAKEFILE
    assert "coverage-enforce: coverage-linux-check" in MAKEFILE
    assert "$(MAKE) -j $(COVERAGE_TARGET_JOBS)" in MAKEFILE
    assert "coverage coverage-runtime coverage-qualification" in MAKEFILE
    assert "coverage-release coverage-examples coverage-maintenance" in MAKEFILE
    assert "PYTEST_WORKERS=$(PYTEST_WORKERS)" in MAKEFILE
    assert "coverage-enforce-parallel: PYTEST_WORKERS = 2" in MAKEFILE
    assert "$(PYTEST) $(PYTEST_WORKER_ARGS) -q" in MAKEFILE
    assert "scripts/checks/check_coverage_branch_rate.py" in MAKEFILE
    assert "reports/cov.xml reports/runtime-cov.xml" in MAKEFILE
    assert (
        "reports/examples-cov.xml reports/maintenance-cov.xml --minimum 95" in MAKEFILE
    )
    assert "--class-exemptions reports/examples-cov.xml examples" in MAKEFILE
    assert "examples/coverage-exemptions.txt" in MAKEFILE


def test_primary_verification_runs_independent_suites_with_bounded_parallelism() -> (
    None
):
    complete = MAKE.target("verify").text
    fast = MAKE.target("verify-fast").text

    for block, test_target in ((complete, "test"), (fast, "test-fast")):
        assert "$(MAKE) repo-cruft-check" in block
        assert "$(MAKE) -j $(VERIFY_TARGET_JOBS)" in block
        assert "public-evidence-audit contracts-check" in block
        assert f"{test_target} runtime-test" in block
        assert "cli-smoke-core lint" in block
        assert "PYTEST_WORKERS=$(PYTEST_WORKERS)" in block
        assert block.index("$(MAKE) repo-cruft-check") < block.index(
            "$(MAKE) -j $(VERIFY_TARGET_JOBS)"
        )
        assert block.index("$(MAKE) -j $(VERIFY_TARGET_JOBS)") < block.index(
            "$(MAKE) examples-check"
        )

    assert "docs-check" in complete
    assert "docs-check" not in fast


def test_verify_fast_never_requires_a_container() -> None:
    block = MAKE.target("verify-fast").text
    assert "docker" not in block.lower()
    assert "podman" not in block.lower()
    assert "container-front-door-smoke" not in block


def test_makefile_exposes_only_the_supported_cli_smoke() -> None:
    block = MAKE.target("cli-smoke-core").text
    assert "invarlock evaluate --help" in block
    assert "invarlock verify --help" in block
    assert "invarlock report --help" in block
    assert "invarlock advanced" not in MAKEFILE
    assert "cli-smoke-advanced" not in MAKEFILE
