from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from tests._support_repository_contracts import MakefileContract


def _load(path: str) -> dict[str, Any]:
    workflow = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if True in workflow and "on" not in workflow:
        workflow["on"] = workflow.pop(True)
    return workflow


def _step(job: dict[str, Any], name: str) -> dict[str, Any]:
    return next(step for step in job["steps"] if step.get("name") == name)


def _assert_core_wheel_install(job: dict[str, Any]) -> None:
    install = _step(job, "Install dependencies")["run"]
    if install.startswith("bash scripts/ci/install_dependencies.sh "):
        assert (
            "--require-hashes" in Path("scripts/ci/install_dependencies.sh").read_text()
        )
    else:
        assert "--require-hashes" in install
    assert "bash scripts/ci/install_local_wheel.sh" in install.splitlines()
    wheel = Path("scripts/ci/install_local_wheel.sh").read_text()
    assert "python -m build --wheel --no-isolation" in wheel
    assert "--no-deps --force-reinstall dist/*.whl" in wheel


def test_tool_specific_checks_run_with_their_pinned_executables() -> None:
    ci = _load(".github/workflows/ci.yml")
    engines = ci["jobs"]["policy-engine-interop"]
    probes = _step(engines, "Run policy-engine interoperability matrix")["run"]
    assert 'PATH="$gopath/bin:$PATH"' in probes
    assert "test_recipient_cannot_expand_native_contract_support" in probes
    assert "test_pinned_opa_and_cue_conformance_when_available" in probes

    supply_chain = _load(".github/workflows/supply-chain-pr.yml")
    scan = supply_chain["jobs"]["scan"]
    probes = _step(scan, "Exercise Gitleaks exclusions")["run"]
    assert "test_supply_chain_scanner_probe_rejects_broad_path_exclusions" in probes
    assert (
        "test_gitleaks_still_detects_credentials_on_capture_annotation_path" in probes
    )
    assert "GITHUB_PATH" in _step(scan, "Install gitleaks")["run"]


def test_coverage_starts_first_and_smoke_failure_preserves_other_checks() -> None:
    jobs = _load(".github/workflows/ci.yml")["jobs"]
    for name in (
        "quick-feedback",
        "coverage-tests",
        "verify-checks",
        "verify-packages",
    ):
        assert "needs" not in jobs[name]

    # A failed smoke still leaves all Python and installed parity results visible.
    for name in (
        "evaluator-parity",
        "minimum-python-parity",
        "minimum-python-packages",
        "minimum-python-tests",
    ):
        assert jobs[name]["needs"] == "quick-feedback"
        assert jobs[name]["if"] == (
            "${{ !cancelled() && !(github.event_name == 'workflow_dispatch' && inputs.full) }}"
        )


def test_required_checks_can_validate_a_merge_group() -> None:
    for name in ("ci", "repo-hygiene", "docs-ci", "codeql"):
        workflow = _load(f".github/workflows/{name}.yml")
        assert "pull_request" in workflow["on"]
        assert workflow["on"]["merge_group"] == {"types": ["checks_requested"]}
    jobs = _load(".github/workflows/repo-hygiene.yml")["jobs"]
    for name in ("no-generated-artifacts", "large-files"):
        script = jobs[name]["steps"][-1]["run"]
        assert (
            "github.event.merge_group.base_sha || github.event.pull_request.base.sha"
            in script
        )
        assert 'test -n "$base"' in script
        assert 'head="${{ github.sha }}"' in script
        assert '"$base" "$head"' in script


def test_ci_runs_the_repository_gates() -> None:
    workflow = _load(".github/workflows/ci.yml")
    jobs = workflow["jobs"]

    assert set(jobs) == {
        "policy-engine-interop",
        "quick-feedback",
        "verify-fast",
        "verify-checks",
        "verify-packages",
        "evaluator-parity",
        "minimum-python",
        "minimum-python-tests",
        "minimum-python-packages",
        "minimum-python-parity",
        "coverage-tests",
        "coverage",
        "verify-full",
        "supply-chain",
    }
    assert workflow["on"]["push"]["branches"] == ["main", "staging/next"]

    interop = jobs["policy-engine-interop"]
    assert _step(interop, "Set up Python")["with"]["python-version"] == "3.12"
    install = _step(interop, "Install pinned policy engines")["run"]
    assert "github.com/open-policy-agent/opa@v1.17.0" in install
    assert "cuelang.org/go/cmd/cue@v0.16.1" in install
    assert (
        "make acceptance-policy-interop"
        in _step(
            interop,
            "Run policy-engine interoperability matrix",
        )["run"]
    )

    fast = jobs["verify-checks"]
    smoke = jobs["quick-feedback"]
    _assert_core_wheel_install(smoke)
    assert "needs" not in smoke and smoke["if"] == fast["if"]
    assert "PYTHONPATH" not in smoke.get("env", {})
    assert _step(smoke, "Exercise installed captured evaluation workflows")["run"] == (
        "python -I examples/captured-results/wheel_smoke.py"
    )
    assert (
        "bash scripts/ci/install_dependencies.sh report py313"
        in _step(smoke, "Install dependencies")["run"]
    )
    _assert_core_wheel_install(fast)
    assert _step(fast, "Set up uv")["with"]["version"] == "0.13.4"
    assert _step(fast, "Run repository, Accelerate and capacity checks")["run"] == (
        "make verify-ci-checks"
    )
    make = MakefileContract.read(Path("Makefile"))
    checks = make.target("verify-ci-checks")
    assert checks.prerequisites == ("repo-cruft-check",)
    assert (
        "$(MAKE) -j $(VERIFY_TARGET_JOBS) signed-capacity-test "
        "installed-accelerate-test $(REPOSITORY_CHECKS)" in checks.text
    )
    assert (
        "$(VERIFY_TARGET_JOBS) $(REPOSITORY_CHECKS)"
        in make.target("verify-checks").text
    )
    assert (
        "REPOSITORY_CHECKS := public-evidence-audit contracts-check cli-smoke-core lint"
        in make.text
    )
    assert (
        "$(PYTEST) -q 'tests/evaluation_comparison/test_capacity.py::test_full_capacity_signed_independent_recipient[50000]'"
        in make.target("signed-capacity-test").text
    )
    assert (
        "$(PYTHON) -I tests/scripts/hardened_accelerate_checks.py"
        in make.target("installed-accelerate-test").text
    )
    packages = jobs["verify-packages"]
    _assert_core_wheel_install(packages)
    assert _step(packages, "Set up uv")["with"]["version"] == "0.13.4"
    assert _step(packages, "Set up Python")["with"]["python-version"] == "3.13"
    assert packages["if"] == fast["if"]
    assert "needs" not in packages
    assert _step(packages, "Build, install, and validate distributions")["run"] == (
        "make -j 3 install-smoke inspect-judge-sdk-test langfuse-sdk-test"
    )
    assert _step(
        jobs["evaluator-parity"],
        "Check all dedicated evaluator profiles with an installed recipient",
    )["run"] == (
        "INVARLOCK_REPLAY_RETAINED_CAMPAIGNS=0 "
        "PYTHON=python bash scripts/evaluator_parity_gate.sh"
    )
    assert _step(fast, "Lint workflows")["run"].endswith("make workflow-lint\n")

    minimum = jobs["minimum-python-packages"]
    _assert_core_wheel_install(minimum)
    assert _step(minimum, "Set up uv")["with"]["version"] == "0.13.4"
    python = _step(minimum, "Set up Python")
    assert python["with"]["python-version"] == "3.12"
    assert _step(minimum, "Check command surface")["run"] == "make cli-smoke-core"
    assert _step(minimum, "Build, install, and validate distributions")["run"] == (
        "make -j 3 install-smoke inspect-judge-sdk-test langfuse-sdk-test"
    )
    parity = jobs["minimum-python-parity"]
    _assert_core_wheel_install(parity)
    assert _step(parity, "Set up Python")["with"]["python-version"] == "3.12"
    assert parity["if"] == minimum["if"]
    assert _step(
        parity,
        "Check all dedicated evaluator profiles with an installed recipient",
    )["run"] == (
        "INVARLOCK_REPLAY_RETAINED_CAMPAIGNS=0 "
        "PYTHON=python bash scripts/evaluator_parity_gate.sh"
    )
    assert minimum["timeout-minutes"] >= 35

    gate = jobs["minimum-python"]
    assert set(gate["needs"]) == {
        "minimum-python-tests",
        "minimum-python-packages",
        "minimum-python-parity",
    }
    assert "always()" in gate["if"]
    assert _step(gate, "Require every minimum-Python check")["run"] == (
        'test "$TEST_RESULT" = success && test "$PACKAGE_RESULT" = success && test "$PARITY_RESULT" = success'
    )
    tests = jobs["minimum-python-tests"]
    assert tests["strategy"]["matrix"]["shard"] == [
        shard
        for shard in jobs["coverage-tests"]["strategy"]["matrix"]["shard"]
        if shard not in {"examples-parity", "evidence-replay"}
    ]
    workers = "${{ matrix.shard == 'examples-judge-priority' && 2 || 4 }}"
    minimum = _step(tests, "Run disjoint minimum-Python tests")
    assert minimum["env"]["PYTEST_WORKERS"] == workers
    assert minimum["run"] == (
        'python scripts/ci/coverage_runner.py test ${{ matrix.shard }} --workers "$PYTEST_WORKERS"'
    )
    coverage_tests = jobs["coverage-tests"]
    _assert_core_wheel_install(coverage_tests)
    assert coverage_tests["strategy"]["matrix"]["shard"] == [
        "core",
        "runtime",
        "support",
        "examples",
        "core-capacity",
        "core-reporting",
        "core-evidence",
        "judge-offline",
        "evidence-replay",
        "examples-journeys",
        "examples-parity",
        "examples-judge",
        "examples-judge-review",
        "examples-judge-priority",
        "examples-comparisons",
    ]
    measured = _step(coverage_tests, "Collect disjoint test coverage")
    assert measured["env"]["PYTEST_WORKERS"] == workers
    assert measured["run"] == (
        'make coverage-collect-${{ matrix.shard }} PYTEST_WORKERS="$PYTEST_WORKERS"'
    )

    coverage = jobs["coverage"]
    _assert_core_wheel_install(coverage)
    assert _step(coverage, "Enforce coverage")["run"] == "make coverage-report"

    supply_chain = jobs["supply-chain"]
    audit = _step(supply_chain, "Audit maintained dependency locks")
    assert "scripts/security/cve_audit.py" in audit["run"]
    upload = _step(supply_chain, "Upload dependency audit report")
    assert upload["if"] == "${{ always() }}"
    assert "cve-audit.json" in upload["with"]["path"]
    assert supply_chain["steps"].index(upload) == supply_chain["steps"].index(audit) + 1


def test_manual_full_ci_uses_standard_repository_and_distribution_gates() -> None:
    workflow = _load(".github/workflows/ci.yml")
    full = workflow["jobs"]["verify-full"]

    _assert_core_wheel_install(full)
    assert "workflow_dispatch" in full["if"]
    assert _step(full, "Set up uv")["with"]["version"] == "0.13.4"
    assert _step(full, "Install documentation linters")["run"] == "npm ci"
    assert _step(full, "Run complete repository gates")["run"] == "make verify"
    assert _step(full, "Build, install, and validate distributions")["run"] == (
        "make -j 3 install-smoke inspect-judge-sdk-test langfuse-sdk-test"
    )


def test_ci_has_no_retired_product_workflows_or_jobs() -> None:
    workflows = Path(".github/workflows")
    assert not (workflows / "guard-effect-benchmark.yml").exists()
    assert not (workflows / "statistical-calibration.yml").exists()

    text = (workflows / "ci.yml").read_text(encoding="utf-8").lower()
    retired = ("guard", "calibration", "training", "edit", "quantization", "catalog")
    assert [marker for marker in retired if marker in text] == []


def test_evaluator_sdk_gate_tracks_shared_capture_and_scorer_dependencies() -> None:
    workflow = _load(".github/workflows/evaluator-sdk.yml")
    paths = set(workflow["on"]["pull_request"]["paths"])
    required = {
        "src/invarlock/**",
        "contracts/**",
        "requirements/workflows/core-py312.txt",
        "requirements/workflows/release-install-py312.txt",
        "pyproject.toml",
        "uv.lock",
        "Makefile",
    }
    assert required <= paths
    assert not any(
        path.startswith("src/invarlock/") and path != "src/invarlock/**"
        for path in paths
    )


def test_docs_ci_reports_for_every_pull_request_and_scopes_pushes() -> None:
    workflow = _load(".github/workflows/docs-ci.yml")
    docs = workflow["jobs"]["docs"]

    assert _step(docs, "Exercise documented commands")["run"] == "make docs-live-fast"
    assert _step(docs, "Confirm a clean source tree")["run"].endswith(
        "git diff --exit-code\n"
    )
    assert workflow["on"]["pull_request"] == {
        "branches": ["main", "staging/next", "release/v*"]
    }

    paths = workflow["on"]["push"]["paths"]
    expected_paths = {
        "*.md",
        "*.MD",
        "**/*.md",
        "**/*.MD",
        "docs/**",
        "tests/docs/**",
        "mkdocs.yml",
        "Makefile",
        "package.json",
        "package-lock.json",
        "requirements/workflows/docs-ci-py313.txt",
        ".github/workflows/docs-ci.yml",
    }
    assert len(paths) == len(expected_paths)
    assert set(paths) == expected_paths


def test_external_links_run_on_schedule_or_explicit_manual_request() -> None:
    workflow = _load(".github/workflows/docs-ci.yml")
    option = workflow["on"]["workflow_dispatch"]["inputs"]["external_links"]
    assert option["type"] == "boolean"
    assert option["default"] is False
    job = workflow["jobs"]["external-links"]
    assert "github.event_name == 'schedule'" in job["if"]
    assert (
        "github.event_name == 'workflow_dispatch' && inputs.external_links" in job["if"]
    )
    assert _step(job, "Check external links")["run"] == "make docs-external-links"
