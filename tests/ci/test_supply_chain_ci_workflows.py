from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.release import verify_hosted_distributions as hosted_verifier

WORKFLOWS = Path(".github/workflows")
PINNED_ACTION = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
RELEASE_INSTALL_LOCKS = (
    Path("requirements/workflows/release-install-py312.txt"),
    Path("requirements/workflows/release-install-py313.txt"),
)
RELEASE_OPTION_LOCKS = (
    Path("requirements/workflows/release-options-py312.txt"),
    Path("requirements/workflows/release-options-py313.txt"),
)


def _load(path: Path) -> dict[str, Any]:
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    if True in workflow and "on" not in workflow:
        workflow["on"] = workflow.pop(True)
    return workflow


def _steps(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        step
        for job in workflow.get("jobs", {}).values()
        if isinstance(job, dict)
        for step in job.get("steps", [])
        if isinstance(step, dict)
    ]


def _step(steps: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(step for step in steps if step.get("name") == name)


def test_workflows_pin_actions_and_declare_permissions() -> None:
    unpinned: list[str] = []
    missing_permissions: list[str] = []
    malformed_steps: list[str] = []

    for path in sorted(WORKFLOWS.glob("*.yml")):
        workflow = _load(path)
        if "permissions" not in workflow:
            missing_permissions.append(path.name)
        for index, step in enumerate(_steps(workflow)):
            execution_keys = [key for key in ("run", "uses") if key in step]
            if len(execution_keys) != 1:
                malformed_steps.append(
                    f"{path.name}: step {index} {step.get('name', '<unnamed>')}"
                )
            uses = str(step.get("uses", ""))
            if uses and not uses.startswith("./") and not PINNED_ACTION.fullmatch(uses):
                unpinned.append(f"{path.name}: {uses}")

    assert unpinned == []
    assert missing_permissions == []
    assert malformed_steps == []


def test_workflow_pip_installs_use_hashed_lock_files() -> None:
    offenders: list[str] = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for step in _steps(_load(path)):
            command = step.get("run")
            if not isinstance(command, str):
                continue
            for line in command.splitlines():
                line = line.strip()
                if "pip install" not in line:
                    continue
                is_built_artifact = any(
                    pattern in line
                    for pattern in (
                        "dist/*.whl",
                        "wheelhouse/*.whl",
                        "wheelhouse/invarlock-*.whl",
                    )
                )
                if not is_built_artifact and "--require-hashes" not in line:
                    offenders.append(f"{path.name}: {line}")

    assert offenders == []


def test_documentation_dependencies_are_audited() -> None:
    steps = _steps(_load(WORKFLOWS / "docs-ci.yml"))
    install = _step(steps, "Install documentation linters")
    audit = _step(steps, "Audit documentation dependencies")
    assert steps.index(install) < steps.index(audit)
    assert audit["run"] == "npm audit --audit-level=low"
    assert not audit.get("continue-on-error", False)


def test_promptfoo_sdk_gate_uses_a_required_dependency_lock() -> None:
    lock_root = Path("examples/evaluator-qualification/locks/promptfoo")
    manifest = json.loads((lock_root / "package.json").read_text(encoding="utf-8"))
    lock = json.loads((lock_root / "package-lock.json").read_text(encoding="utf-8"))
    pins = dict(
        line.split("=", 1)
        for line in Path("examples/evaluator-qualification/locks/promptfoo.txt")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    version = pins["package"].removeprefix("promptfoo@")
    assert pins["package"] == f"promptfoo@{version}"
    assert manifest["dependencies"] == {"promptfoo": version}
    assert manifest["overrides"] == {
        "promptfoo": {"js-yaml": "5.4.2", "simple-git": "4.0.2"},
        "get-uri": {"basic-ftp": "6.2.1"},
        "body-parser": "2.4.0",
        "fast-uri": "3.1.9",
        "ip-address": "10.7.4",
        "undici@^6.0.0": "6.29.1",
        "undici@^7.0.0": "7.30.1",
        "zod": "4.6.7",
    }
    assert lock["lockfileVersion"] == 3
    assert lock["packages"][""]["dependencies"] == manifest["dependencies"]
    assert lock["packages"]["node_modules/promptfoo"]["version"] == version
    assert lock["packages"]["node_modules/promptfoo"]["integrity"] == pins["integrity"]
    for package, version in {
        "js-yaml": "5.4.2",
        "simple-git": "4.0.2",
        "@simple-git/argv-parser": "2.0.1",
        "cross-spawn": "7.1.2",
        "engine.io": "6.6.13",
        "engine.io-client": "6.6.9",
        "socket.io-adapter": "2.5.9",
        "ws": "8.23.2",
        "basic-ftp": "6.2.1",
        "body-parser": "2.4.0",
        "fast-uri": "3.1.9",
        "ip-address": "10.7.4",
        "zod": "4.6.7",
    }.items():
        assert lock["packages"][f"node_modules/{package}"]["version"] == version
    undici_versions = {
        package["version"]
        for path, package in lock["packages"].items()
        if path.endswith("/undici")
    }
    assert undici_versions == {"6.29.1", "7.30.1"}
    assert all(
        package.get("integrity")
        and package.get("resolved", "").startswith("https://registry.npmjs.org/")
        for path, package in lock["packages"].items()
        if path
    )
    assert all(
        package.get("optional") is not True and "optionalDependencies" not in package
        for package in lock["packages"].values()
    )
    gate = Path("scripts/evaluator_sdk_gate.sh").read_text(encoding="utf-8")
    assert "npm ci --prefix" in gate
    assert (
        "npm audit --package-lock-only --omit=dev --omit=optional --audit-level=high"
        in gate
    )
    assert 'npm ci --prefix "$SDK_TEMP" --omit=optional' in gate
    assert "--ignore-scripts" in gate
    assert "npm install --prefix" not in gate
    assert "npm pack" not in gate


def test_hf_installed_audit_binds_reviewed_locks_and_preserves_report() -> None:
    steps = _steps(_load(WORKFLOWS / "supply-chain-pr.yml"))
    arguments = shlex.split(_step(steps, "Run HF surface pip-audit")["run"])
    for flag in ("installed-lock", "installed-bootstrap-lock"):
        path = Path(arguments[arguments.index(f"--{flag}") + 1])
        expected = arguments[arguments.index(f"--{flag}-sha256") + 1]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    install = _step(steps, "Create HF surface venv")["run"]
    for line in install.splitlines():
        if "pip install" in line and "pip-bootstrap" not in line:
            assert "--no-compile" in line
    assert "--ignore-vuln" not in arguments
    assert "--installed-project-wheel" in arguments
    assert "--installed-wheel" in arguments
    report = arguments[arguments.index("--report") + 1]
    upload = _step(steps, "Upload HF installed audit")
    assert upload["if"] == "${{ always() }}"
    assert upload["with"]["path"] == report


def test_container_front_door_authenticates_its_runtime_source_bundle() -> None:
    workflow = _load(WORKFLOWS / "container-front-door-smoke.yml")
    steps = workflow["jobs"]["engine-smoke"]["steps"]
    authentication = _step(steps, "Authenticate runtime source")["run"]

    assert "scripts/qualification_source.py create" in authentication
    assert "scripts/qualification_source.py verify" in authentication
    assert "RUNTIME_SOURCE_COMMIT=" in authentication
    assert "RUNTIME_SOURCE_BUNDLE=" in authentication
    assert "RUNTIME_SOURCE_BUNDLE_SHA256=" in authentication
    candidate = _step(steps, "Install candidate wheel")["run"]
    assert "python -m build --no-isolation --wheel" in candidate
    assert "pip install --no-deps --force-reinstall" in candidate
    journey = _step(steps, "Exercise installed-wheel OCI and signed canary journey")[
        "run"
    ]
    prepare = _step(steps, "Build runtime image and install test dependencies")
    assert (
        steps.index(_step(steps, "Authenticate runtime source"))
        < steps.index(prepare)
        < steps.index(_step(steps, "Install candidate wheel"))
    )
    assert "make runtime-image" in prepare["run"]
    assert prepare["env"]["RUNTIME_UNCOMPRESSED_DOCKER"] == (
        "${{ matrix.engine == 'docker' && '1' || '0' }}"
    )
    assert "--require-hashes" in prepare["run"]
    assert "--tools requirements/workflows/ci-hf-py312.txt" in prepare["run"]
    assert "--torch-backend cpu" in prepare["run"]
    assert (
        '-r requirements/workflows/runtime-image-py312.txt -r "$RUNNER_TEMP/container-tools.txt"'
        in prepare["run"]
    )
    assert (
        "python scripts/security/build_hardened_accelerate_wheel.py bootstrap"
        in prepare["run"]
    )
    assert "-n 4 --dist=loadgroup" in journey
    assert "INVARLOCK_CONTAINER_SMOKE_INSTALLED_WHEEL=1" in journey
    assert "test_container_front_door_journey.py" in journey


@pytest.mark.parametrize("failure", ["", "make", "python", "tools", "uv"])
def test_container_build_and_install_both_gate_the_journey(tmp_path, failure):
    steps = _load(WORKFLOWS / "container-front-door-smoke.yml")["jobs"]["engine-smoke"][
        "steps"
    ]
    script = _step(steps, "Build runtime image and install test dependencies")["run"]
    # The image and dependency steps must overlap, join and propagate failures.
    for command, other in (("make", "python"), ("python", "make"), ("uv", "make")):
        path = tmp_path / command
        path.write_text(
            "#!/bin/bash\n"
            f"touch {command}.started\n"
            f"for i in {{1..100}}; do [[ -f {other}.started ]] && break; sleep 0.01; done\n"
            f"[[ -f {other}.started ]] || exit 11\n"
            f"touch {command}.done\n"
            f'[[ "$1" != scripts/ci/parity.py ]] || exit {7 if failure == "tools" else 0}\n'
            f"exit {7 if failure == command else 0}\n"
        )
        path.chmod(0o755)
    outcome = subprocess.run(
        ["bash", "-c", script],
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "RUNNER_TEMP": str(tmp_path),
        },
        cwd=tmp_path,
        timeout=10,
        check=False,
    )
    assert outcome.returncode == (7 if failure else 0)
    assert (tmp_path / "make.done").exists()
    assert (tmp_path / "python.done").exists()
    assert (tmp_path / "uv.done").exists() == (failure not in {"python", "tools"})


def test_release_install_dependency_closure_is_hash_pinned_and_refreshable() -> None:
    for path in RELEASE_INSTALL_LOCKS:
        lock = path.read_text(encoding="utf-8")
        assert "--hash=sha256:" in lock
        assert "numpy==" not in lock
        assert "pillow==" not in lock
        assert "typer==" in lock

    for path in RELEASE_OPTION_LOCKS:
        lock = path.read_text(encoding="utf-8")
        assert "--hash=sha256:" in lock
        assert "numpy==" in lock
        assert "pillow==" in lock
        assert "typer==" not in lock

    refresh = Path("scripts/security/refresh_pinned_requirements.sh").read_text(
        encoding="utf-8"
    )
    assert "compile_release_install" in refresh
    assert '"${WORKFLOW_DIR}/release-install-py312.txt"' in refresh
    assert '"${WORKFLOW_DIR}/release-install-py313.txt"' in refresh
    assert '"${WORKFLOW_DIR}/release-options-py312.txt"' in refresh
    assert '"${WORKFLOW_DIR}/release-options-py313.txt"' in refresh


def test_pr_supply_chain_scans_only_shipped_dependency_surfaces() -> None:
    workflow = _load(WORKFLOWS / "supply-chain-pr.yml")
    scan = workflow["jobs"]["scan"]
    steps = scan["steps"]
    names = [step.get("name") for step in steps]

    for required in (
        "Audit maintained dependency locks",
        "Test gitleaks allowlist boundary",
        "Run gitleaks PR git delta scan",
        "Build release wheel",
        "Run pip-audit",
        "Generate install-surface SBOM",
        "Run HF surface pip-audit",
    ):
        assert required in names
    assert not any("advanced" in str(name).lower() for name in names)

    allowlist_probe = _step(steps, "Test gitleaks allowlist boundary")["run"]
    assert '"api_key":"%s"' in allowlist_probe
    assert (
        "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
        in allowlist_probe
    )
    assert "gitleaks git ." in allowlist_probe
    assert "exit_code" in allowlist_probe

    secret_scan = _step(steps, "Run gitleaks PR git delta scan")
    assert "--config .gitleaks.toml" in secret_scan["run"]
    assert "--log-opts" in secret_scan["run"]
    assert "--redact" in secret_scan["run"]
    lock_audit = _step(steps, "Audit maintained dependency locks")["run"]
    assert "scripts/security/cve_audit.py" in lock_audit
    assert "artifacts/supply-chain/cve-audit.json" in lock_audit
    lock_upload = _step(steps, "Upload dependency audit report")
    assert lock_upload["if"] == "${{ always() }}"
    assert "cve-audit.json" in lock_upload["with"]["path"]
    assert (
        steps.index(lock_upload)
        == steps.index(_step(steps, "Audit maintained dependency locks")) + 1
    )


@pytest.mark.parametrize(
    "excluded_path",
    [
        None,
        "src/invarlock/captured_evidence_publication.py",
        "src/invarlock/pipeline/evidence.py",
        "examples/qualification/k2-horizon/model-card-observations.json",
        "examples/qualification/k2_runtime_expat.py",
        "examples/captured-results/harness_model_comparison.py",
        "examples/captured-results/harness_likelihood_rehearsal.py",
        "examples/captured-results/references/mistral-7b-likelihood/capture/baseline/protocol.json",
        "examples/captured-results/references/mistral-7b-likelihood/capture/subject/protocol.json",
        "examples/hosted-service/references/mistral-7b-http/capture/checkpoint-loader-source.txt",
        "examples/hosted-service/references/mistral-7b-http/capture/checkpoint-loading-protocol.json",
        "src/invarlock/judge_measurements/acceptance.py",
        "src/invarlock/judge_measurements/evidence.py",
    ],
)
def test_supply_chain_scanner_probe_rejects_broad_path_exclusions(
    tmp_path: Path, excluded_path: str | None
) -> None:
    if shutil.which("gitleaks") is None:
        pytest.skip("the pinned Gitleaks executable is required for the workflow probe")
    workflow = _load(WORKFLOWS / "supply-chain-pr.yml")
    probe = _step(workflow["jobs"]["scan"]["steps"], "Test gitleaks allowlist boundary")
    config = Path(".gitleaks.toml").read_text(encoding="utf-8")
    if excluded_path:
        config += (
            '\n[[allowlists]]\ndescription = "Deliberately overbroad test allowance"\n'
            f"paths = ['''^{re.escape(excluded_path)}$''']\n"
        )
    (tmp_path / ".gitleaks.toml").write_text(config, encoding="utf-8")
    result = subprocess.run(
        ["bash", "-c", probe["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "GITHUB_WORKSPACE": str(tmp_path),
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    if excluded_path:
        assert result.returncode != 0
    else:
        assert result.returncode == 0, result.stderr


def test_release_builds_from_the_resolved_tag_and_uses_trusted_publishing() -> None:
    workflow = _load(WORKFLOWS / "release.yml")
    jobs = workflow["jobs"]

    resolve = jobs["resolve_release_ref"]
    resolve_step = _step(resolve["steps"], "Resolve release ref")
    assert "git ls-remote --tags" in resolve_step["run"]
    assert "release_tag must be a version tag" in resolve_step["run"]
    assert (
        "release tag no longer identifies the workflow event commit"
        in resolve_step["run"]
    )
    assert '"${sha}" != "${INVARLOCK_EVENT_SHA}"' in resolve_step["run"]
    assert "${{ inputs.release_tag }}" not in resolve_step["run"]
    assert "${{ github.sha }}" not in resolve_step["run"]
    assert resolve_step["env"]["INVARLOCK_EVENT_SHA"] == "${{ github.sha }}"
    assert resolve_step["env"]["INVARLOCK_MANUAL_CANDIDATE_VERSION"] == (
        "${{ inputs.candidate_version }}"
    )
    assert resolve_step["env"]["INVARLOCK_MANUAL_PUBLISH"] == ("${{ inputs.publish }}")
    assert resolve_step["env"]["INVARLOCK_MANUAL_RELEASE_TAG"] == (
        "${{ inputs.release_tag }}"
    )
    inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    assert inputs["candidate_version"]["default"] == ""
    assert inputs["candidate_run_id"]["default"] == ""
    assert "publication_phase" not in inputs

    build = jobs["build_check"]
    assert "github.event_name == 'push'" in build["if"]
    assert "inputs.publish != true" in build["if"]
    assert build["timeout-minutes"] >= 120
    assert build["permissions"] == {"contents": "read"}
    # Temporary-storage setup precedes the first repository action.
    checkout = build["steps"][1]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["ref"] == (
        "${{ needs.resolve_release_ref.outputs.release_sha }}"
    )
    distribution_build = _step(build["steps"], "Build first-party distributions")["run"]
    assert "python -m build --no-isolation" in distribution_build
    assert "package_readme.py --check" in distribution_build

    assert _step(build["steps"], "Run repository and supplemental behavior gates")[
        "run"
    ].splitlines() == [
        "make verify-checks docs-check",
        "python scripts/ci/coverage_runner.py supplement --workers 2",
    ]
    build_tooling = _step(build["steps"], "Install build tooling")["run"]
    assert "requirements/workflows/ci-hf-py313.txt" in build_tooling
    assert "requirements/workflows/docs-ci-py313.txt" in build_tooling
    assert "requirements/workflows/release-security-py313.txt" in build_tooling
    for job, step in (
        ("build_check", "Install build tooling"),
        ("coverage_shards", "Install measured coverage dependencies"),
        ("coverage_check", "Install coverage reporting dependencies"),
    ):
        commands = _step(jobs[job]["steps"], step)["run"].splitlines()
        wheel = commands.index("bash scripts/ci/install_local_wheel.sh")
        assert any("ci-hf-py313.txt" in line for line in commands[:wheel])
    helper = Path("scripts/ci/install_local_wheel.sh").read_text()
    assert "python -m build --wheel --no-isolation" in helper
    assert "--no-deps --force-reinstall dist/*.whl" in helper
    release_lock_audit = _step(build["steps"], "Audit maintained dependency locks")[
        "run"
    ]
    assert "scripts/security/cve_audit.py" in release_lock_audit
    release_lock_upload = _step(build["steps"], "Upload dependency audit report")
    assert release_lock_upload["if"] == (
        "${{ always() && steps.dependency_audit.outcome != 'skipped' }}"
    )
    assert release_lock_upload["with"]["if-no-files-found"] == "warn"
    assert "cve-audit.json" in release_lock_upload["with"]["path"]
    assert (
        build["steps"].index(release_lock_upload)
        == build["steps"].index(
            _step(build["steps"], "Audit maintained dependency locks")
        )
        + 1
    )
    shards = jobs["coverage_shards"]
    assert shards["needs"] == "resolve_release_ref"
    assert shards["if"] == build["if"]
    assert shards["strategy"]["fail-fast"] is False
    assert set(shards["strategy"]["matrix"]["shard"]) == {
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
    }
    assert shards["steps"][1]["with"]["ref"] == (
        "${{ needs.resolve_release_ref.outputs.release_sha }}"
    )
    assert _step(shards["steps"], "Collect release coverage")["run"] == (
        "make coverage-collect-${{ matrix.shard }} PYTEST_WORKERS=2"
    )
    upload = _step(shards["steps"], "Retain release coverage measurements")
    assert upload["with"]["if-no-files-found"] == "error"
    assert upload["with"]["include-hidden-files"] is True

    coverage = jobs["coverage_check"]
    assert set(coverage["needs"]) == {"resolve_release_ref", "coverage_shards"}
    assert coverage["if"] == build["if"]
    assert coverage["permissions"] == {"contents": "read"}
    assert coverage["steps"][1]["with"]["ref"] == (
        "${{ needs.resolve_release_ref.outputs.release_sha }}"
    )
    download = _step(coverage["steps"], "Download release coverage measurements")
    assert download["with"]["pattern"] == "release-coverage-shard-*"
    assert download["with"]["merge-multiple"] is True
    assert _step(coverage["steps"], "Enforce release coverage")["run"] == (
        "make coverage-report"
    )
    assert not any(
        step.get("name") == "Enforce release coverage" for step in build["steps"]
    )
    assert (
        "make workflow-lint" in _step(build["steps"], "Lint release workflows")["run"]
    )

    digest_record = _step(build["steps"], "Record distribution digests")["run"]
    assert 'dist / "SHA256SUMS"' in digest_record
    assert "len(wheels) != 1" in digest_record
    assert "len(source_archives) != 1" in digest_record
    assert "ledger_sha256=" in digest_record
    assert build["outputs"]["dist_ledger_sha256"] == (
        "${{ steps.dist_digests.outputs.ledger_sha256 }}"
    )

    twine = _step(build["steps"], "Twine check")["run"]
    assert "dist/*.whl dist/*.tar.gz" in twine

    parity = _step(build["steps"], "Validate first-party distribution source parity")[
        "run"
    ]
    assert "first_party_distribution_validation.py" in parity
    assert "--core-dist-dir dist" in parity

    preflight = _step(build["steps"], "Run clean-checkout release preflight")["run"]
    assert "git worktree add --detach" in preflight
    assert '"${release_checkout}/scripts/release/release_preflight.py"' in preflight
    assert '--repo-root "${release_checkout}"' in preflight
    assert '--release-sha "${INVARLOCK_RELEASE_SHA}"' in preflight
    assert '--hash-manifest "${hash_manifest}"' in preflight

    install_smoke = _step(build["steps"], "Install smoke from wheel")["run"]
    core_install = "--no-deps --force-reinstall dist/*.whl"
    assert install_smoke.index("release-install-py313.txt") < install_smoke.index(
        core_install
    )
    for isolation_command in (
        "export PYTHONNOUSERSITE=1",
        "export PYTHONSAFEPATH=1",
        "unset PYTHONPATH",
    ):
        assert install_smoke.index(isolation_command) < install_smoke.index(
            core_install
        )
    assert "python -m pip check" in install_smoke
    assert "release tag/version mismatch" in install_smoke
    consumers = "scripts/release/core_wheel_consumers.py"
    assert install_smoke.index(core_install) < install_smoke.index(consumers)
    assert "--mode optional" in install_smoke
    assert "CoreRegistry" not in install_smoke

    assert (
        _step(build["steps"], "Install smoke from wheel")["env"][
            "INVARLOCK_RELEASE_TAG"
        ]
        == "${{ needs.resolve_release_ref.outputs.release_tag }}"
    )
    assert "invarlock" in install_smoke

    install_surface = _step(build["steps"], "Create release install-surface venv")[
        "run"
    ]
    surface_install = "--no-deps --force-reinstall dist/*.whl"
    assert install_surface.index("release-install-py313.txt") < install_surface.index(
        surface_install
    )
    for isolation_command in (
        "export PYTHONNOUSERSITE=1",
        "export PYTHONSAFEPATH=1",
        "unset PYTHONPATH",
    ):
        assert install_surface.index(isolation_command) < install_surface.index(
            surface_install
        )
    assert "python -m pip check" in install_surface

    upload_verify = _step(
        build["steps"], "Verify distribution digests before artifact upload"
    )["run"]
    assert "EXPECTED_DIST_LEDGER_SHA256" in upload_verify
    assert "SHA256SUMS | sha256sum --check -" in upload_verify
    assert "sha256sum --check SHA256SUMS" in upload_verify
    upload_step = _step(build["steps"], "Upload dist artifacts")
    assert upload_step.get("if", "${{ success() }}") == "${{ success() }}"
    assert "dist/SHA256SUMS" in upload_step["with"]["path"]
    upload_verify_index = next(
        index
        for index, step in enumerate(build["steps"])
        if step.get("name") == "Verify distribution digests before artifact upload"
    )
    upload_index = next(
        index
        for index, step in enumerate(build["steps"])
        if step.get("name") == "Upload dist artifacts"
    )
    assert upload_verify_index + 1 == upload_index

    gitleaks_range = _step(build["steps"], "Resolve gitleaks release range")
    assert "previous release tag is not a valid version tag" in gitleaks_range["run"]
    assert "previous_sha" in gitleaks_range["run"]
    gitleaks_scan = _step(build["steps"], "Run gitleaks release delta scan")
    assert "${{ steps.gitleaks_range.outputs.log_opts }}" not in gitleaks_scan["run"]
    assert gitleaks_scan["env"]["INVARLOCK_GITLEAKS_LOG_OPTS"] == (
        "${{ steps.gitleaks_range.outputs.log_opts }}"
    )
    secret_upload_index = next(
        index
        for index, step in enumerate(build["steps"])
        if step.get("name") == "Upload gitleaks artifacts"
    )
    secret_failure_index = next(
        index
        for index, step in enumerate(build["steps"])
        if step.get("name") == "Fail on secret findings"
    )
    distribution_build_index = next(
        index
        for index, step in enumerate(build["steps"])
        if step.get("name") == "Build first-party distributions"
    )
    assert build["steps"].index(gitleaks_scan) < secret_upload_index
    assert build["steps"][secret_upload_index]["if"] == (
        "${{ always() && steps.gitleaks_scan.outcome != 'skipped' }}"
    )
    assert build["steps"][secret_upload_index]["with"]["if-no-files-found"] == ("warn")
    assert build["steps"][secret_failure_index]["if"] == (
        "${{ always() && steps.gitleaks_scan.outcome != 'skipped' }}"
    )
    assert secret_upload_index + 1 == secret_failure_index
    assert secret_failure_index < distribution_build_index

    sbom = _step(build["steps"], "Generate release install-surface SBOM")
    assert sbom["id"] == "generate_sbom"
    sbom_upload = _step(build["steps"], "Upload SBOM artifact")
    assert sbom_upload["if"] == (
        "${{ always() && steps.generate_sbom.outcome != 'skipped' }}"
    )
    assert sbom_upload["with"]["if-no-files-found"] == "warn"

    attestation = jobs["attest_candidate"]
    assert set(attestation["needs"]) == {
        "build_check",
        "coverage_check",
        "resolve_release_ref",
    }
    assert attestation["if"] == "${{ github.event_name == 'push' }}"
    assert attestation["permissions"] == {
        "actions": "read",
        "attestations": "write",
        "contents": "read",
        "id-token": "write",
    }
    attestation_download = _step(
        attestation["steps"], "Download validated distributions"
    )
    assert attestation_download["with"] == {"name": "dist", "path": "dist"}
    attestation_ledger = _step(
        attestation["steps"], "Reconfirm validated distribution ledger"
    )
    assert attestation_ledger["env"]["EXPECTED_DIST_LEDGER_SHA256"] == (
        "${{ needs.build_check.outputs.dist_ledger_sha256 }}"
    )
    assert "sha256sum --check SHA256SUMS" in attestation_ledger["run"]
    candidate_attestation = _step(
        attestation["steps"], "Attest tagged release candidate"
    )
    assert candidate_attestation["with"]["subject-checksums"] == "dist/SHA256SUMS"
    provenance_upload = _step(
        attestation["steps"], "Upload tagged candidate provenance"
    )
    assert provenance_upload["with"]["path"] == (
        "${{ steps.attest_candidate.outputs.bundle-path }}"
    )
    assert (
        attestation["steps"].index(attestation_download)
        < attestation["steps"].index(attestation_ledger)
        < attestation["steps"].index(candidate_attestation)
        < attestation["steps"].index(provenance_upload)
    )

    authorization = jobs["authorize_candidate"]
    assert authorization["needs"] == "resolve_release_ref"
    assert authorization["permissions"] == {"actions": "read", "contents": "read"}
    authorization_checkout = _step(authorization["steps"], "Checkout release source")
    assert authorization_checkout["with"]["ref"] == (
        "${{ needs.resolve_release_ref.outputs.release_sha }}"
    )
    validate_publication = _step(authorization["steps"], "Validate publication inputs")
    assert validate_publication["env"]["INVARLOCK_CANDIDATE_RUN_ID"] == (
        "${{ inputs.candidate_run_id }}"
    )
    assert (
        "candidate_run_id must identify a successful tagged release run"
        in (validate_publication["run"])
    )
    authenticate = _step(authorization["steps"], "Authenticate tagged candidate run")
    authenticate_run = authenticate["run"]
    for required in (
        "scripts/release/tagged_release_candidate.py authenticate",
        '--release-sha "${INVARLOCK_RELEASE_SHA}"',
        '--release-tag "${INVARLOCK_RELEASE_TAG}"',
        '--candidate-run-id "${INVARLOCK_CANDIDATE_RUN_ID}"',
        '--repository "${GITHUB_REPOSITORY}"',
        '--api-url "${GITHUB_API_URL}"',
        '--github-output "${GITHUB_OUTPUT}"',
    ):
        assert required in authenticate_run
    candidate_download = _step(
        authorization["steps"], "Download tagged candidate distributions"
    )
    assert candidate_download["with"]["name"] == "dist"
    assert candidate_download["with"]["run-id"] == (
        "${{ steps.authenticate.outputs.artifact_run_id }}"
    )
    assert candidate_download["with"]["github-token"] == ("${{ secrets.GITHUB_TOKEN }}")
    verify_candidate = _step(authorization["steps"], "Verify tagged candidate ledger")
    assert (
        "scripts/release/tagged_release_candidate.py verify-ledger"
        in (verify_candidate["run"])
    )
    assert "--dist-dir _release_dist" in verify_candidate["run"]
    assert authorization["outputs"] == {
        "artifact_run_id": "${{ steps.authenticate.outputs.artifact_run_id }}",
        "dist_ledger_sha256": (
            "${{ steps.verify_candidate.outputs.dist_ledger_sha256 }}"
        ),
    }
    assert (
        authorization["steps"].index(authenticate)
        < authorization["steps"].index(candidate_download)
        < authorization["steps"].index(verify_candidate)
    )
    assert "publication_plan" not in jobs

    preparation = jobs["prepare_publication"]
    assert set(preparation["needs"]) == {
        "authorize_candidate",
        "resolve_release_ref",
    }
    assert preparation["permissions"] == {
        "actions": "read",
        "contents": "read",
    }
    assert "environment" not in preparation
    assert "github.event_name == 'push'" not in preparation["if"]
    assert "github.event_name == 'workflow_dispatch'" in preparation["if"]
    assert "strategy" not in preparation
    candidate_download = _step(preparation["steps"], "Download dist artifacts")
    assert candidate_download["with"]["run-id"] == (
        "${{ needs.authorize_candidate.outputs.artifact_run_id }}"
    )
    assert candidate_download["with"]["github-token"] == ("${{ secrets.GITHUB_TOKEN }}")
    stage_publish = _step(preparation["steps"], "Stage publish distributions")
    assert "find _release_dist -maxdepth 1 -type f" in stage_publish["run"]
    assert '-name "invarlock-*.whl"' in stage_publish["run"]
    assert '-name "invarlock-*.tar.gz"' in stage_publish["run"]
    assert 'if [ "${#distributions[@]}" -ne 2 ]' in stage_publish["run"]
    preparation_tag_recheck = _step(
        preparation["steps"], "Reconfirm immutable release tag"
    )
    assert preparation_tag_recheck["env"] == {
        "INVARLOCK_RELEASE_SHA": (
            "${{ needs.resolve_release_ref.outputs.release_sha }}"
        ),
        "INVARLOCK_RELEASE_TAG": (
            "${{ needs.resolve_release_ref.outputs.release_tag }}"
        ),
    }
    assert "git ls-remote --tags" in preparation_tag_recheck["run"]
    assert (
        "release tag changed after candidate authorization"
        in preparation_tag_recheck["run"]
    )
    publish_verify = _step(
        preparation["steps"], "Verify distribution digests before publish"
    )
    assert publish_verify["env"]["EXPECTED_DIST_LEDGER_SHA256"] == (
        "${{ needs.authorize_candidate.outputs.dist_ledger_sha256 }}"
    )
    publish_verify = publish_verify["run"]
    assert 'Path("_release_dist/SHA256SUMS")' in publish_verify
    assert "distribution digest ledger changed after build" in publish_verify
    assert 'Path("publish-dist").iterdir()' in publish_verify
    assert "len(staged) != 2" in publish_verify
    assert "unknown = set(staged) - set(expected)" in publish_verify
    assert "distribution digest mismatch" in publish_verify
    conflict_check = _step(
        preparation["steps"], "Reject conflicting hosted distributions"
    )
    assert conflict_check["env"] == {
        "EXPECTED_DIST_LEDGER_SHA256": (
            "${{ needs.authorize_candidate.outputs.dist_ledger_sha256 }}"
        ),
        "INVARLOCK_PUBLISH_TARGET": "${{ inputs.target }}",
        "INVARLOCK_RELEASE_VERSION": (
            "${{ needs.resolve_release_ref.outputs.release_tag }}"
        ),
    }
    for removed_project in (
        "invarlock-diagnostics",
        "invarlock-runtime-gguf",
        "invarlock-runtime-hf-vision-text",
        "invarlock-runtime-tensorrt-llm",
    ):
        assert removed_project not in conflict_check["run"]
    for required in (
        "scripts/release/verify_hosted_distributions.py",
        "--ledger _release_dist/SHA256SUMS",
        '--expected-ledger-sha256 "${EXPECTED_DIST_LEDGER_SHA256}"',
        '--target "${INVARLOCK_PUBLISH_TARGET}"',
        '--version "${INVARLOCK_RELEASE_VERSION}"',
        "--attempts 1",
        "--project invarlock",
        "--allow-missing",
    ):
        assert required in conflict_check["run"]
    verify_index = next(
        index
        for index, step in enumerate(preparation["steps"])
        if step.get("name") == "Verify distribution digests before publish"
    )
    preparation_tag_index = preparation["steps"].index(preparation_tag_recheck)
    conflict_index = preparation["steps"].index(conflict_check)
    prepared_upload = _step(preparation["steps"], "Upload verified publication files")
    assert prepared_upload["with"] == {
        "name": "publish-dist",
        "path": "publish-dist/*",
        "if-no-files-found": "error",
        "retention-days": 1,
    }
    assert (
        verify_index
        < conflict_index
        < preparation_tag_index
        < preparation["steps"].index(prepared_upload)
    )

    publish = jobs["publish"]
    assert set(publish["needs"]) == {
        "prepare_publication",
        "resolve_release_ref",
    }
    assert publish["permissions"] == {"actions": "read", "id-token": "write"}
    assert "strategy" not in publish
    assert publish["environment"] == "${{ inputs.target }}"
    assert not any(
        str(step.get("uses", "")).startswith("actions/checkout@")
        or str(step.get("uses", "")).startswith("actions/setup-python@")
        for step in publish["steps"]
    )
    prepared_download = _step(publish["steps"], "Download verified publication files")
    assert prepared_download["with"] == {
        "name": "publish-dist",
        "path": "publish-dist",
    }
    publish_tag_recheck = _step(publish["steps"], "Reconfirm immutable release tag")
    assert "scripts/" not in publish_tag_recheck["run"]
    assert "git ls-remote --tags" in publish_tag_recheck["run"]
    assert (
        "release tag changed after publication preparation"
        in (publish_tag_recheck["run"])
    )
    publish_step = _step(publish["steps"], "Publish to TestPyPI/PyPI")
    assert "user" not in publish_step.get("with", {})
    assert "password" not in publish_step.get("with", {})
    assert publish_step["with"]["skip-existing"] is True
    assert (
        publish["steps"].index(prepared_download)
        < publish["steps"].index(publish_tag_recheck)
        < publish["steps"].index(publish_step)
    )

    hosted_job = jobs["verify_hosted_release"]
    assert set(hosted_job["needs"]) == {
        "authorize_candidate",
        "publish",
        "resolve_release_ref",
    }
    assert hosted_job["permissions"] == {"actions": "read", "contents": "read"}
    assert "inputs.publish == true" in hosted_job["if"]
    hosted_checkout = hosted_job["steps"][1]
    assert hosted_checkout["with"]["ref"] == (
        "${{ needs.resolve_release_ref.outputs.release_sha }}"
    )
    hosted_ledger = _step(hosted_job["steps"], "Download candidate distribution ledger")
    assert hosted_ledger["with"]["run-id"] == (
        "${{ needs.authorize_candidate.outputs.artifact_run_id }}"
    )
    hosted_verify = _step(
        hosted_job["steps"], "Verify hosted release artifacts match build"
    )
    assert hosted_verify["env"] == {
        "EXPECTED_DIST_LEDGER_SHA256": (
            "${{ needs.authorize_candidate.outputs.dist_ledger_sha256 }}"
        ),
        "INVARLOCK_PUBLISH_TARGET": "${{ inputs.target }}",
        "INVARLOCK_RELEASE_VERSION": (
            "${{ needs.resolve_release_ref.outputs.release_tag }}"
        ),
    }
    assert "scripts/release/verify_hosted_distributions.py" in hosted_verify["run"]
    assert "--ledger _release_dist/SHA256SUMS" in hosted_verify["run"]
    assert "if" not in hosted_verify

    published_smoke = jobs["published_install_smoke"]
    assert set(published_smoke["needs"]) == {
        "authorize_candidate",
        "resolve_release_ref",
        "verify_hosted_release",
    }
    assert published_smoke["permissions"] == {"actions": "read", "contents": "read"}
    assert "inputs.publish == true" in published_smoke["if"]
    published_checkout = published_smoke["steps"][1]
    assert published_checkout["with"]["ref"] == (
        "${{ needs.resolve_release_ref.outputs.release_sha }}"
    )
    hosted_download = _step(
        published_smoke["steps"], "Download ledger-selected hosted wheels"
    )
    assert hosted_download["env"]["EXPECTED_DIST_LEDGER_SHA256"] == (
        "${{ needs.authorize_candidate.outputs.dist_ledger_sha256 }}"
    )
    assert "scripts/release/verify_hosted_distributions.py" in hosted_download["run"]
    assert "--ledger _release_dist/SHA256SUMS" in hosted_download["run"]
    assert '--target "${INVARLOCK_PUBLISH_TARGET}"' in hosted_download["run"]
    assert "--wheelhouse wheelhouse" in hosted_download["run"]
    assert "urllib.request" not in hosted_download["run"]
    smoke = _step(published_smoke["steps"], "Install published wheels and smoke test")
    assert "requirements/workflows/pip-bootstrap.txt" in smoke["run"]
    core_install = "--no-deps --force-reinstall wheelhouse/invarlock-*.whl"
    assert smoke["run"].index("release-install-py313.txt") < smoke["run"].index(
        core_install
    )
    for isolation_command in (
        "export PYTHONNOUSERSITE=1",
        "export PYTHONSAFEPATH=1",
        "unset PYTHONPATH",
    ):
        assert smoke["run"].index(isolation_command) < smoke["run"].index(core_install)
    assert "python -m pip check" in smoke["run"]
    consumers = "scripts/release/core_wheel_consumers.py"
    assert smoke["run"].index(core_install) < smoke["run"].index(consumers)

    assert "release tag/version mismatch" in smoke["run"]
    assert smoke["env"]["INVARLOCK_RELEASE_TAG"] == (
        "${{ needs.resolve_release_ref.outputs.release_tag }}"
    )
    assert "--mode optional" in smoke["run"]
    assert "CoreRegistry" not in smoke["run"]

    assert "record_testpypi_promotion" not in jobs


def test_release_nonpublishing_dispatch_validates_the_event_commit(
    tmp_path: Path,
) -> None:
    workflow = _load(WORKFLOWS / "release.yml")
    resolve = _step(
        workflow["jobs"]["resolve_release_ref"]["steps"],
        "Resolve release ref",
    )
    output = tmp_path / "github-output"
    event_sha = "a" * 40
    subprocess.run(
        ["bash", "-c", resolve["run"]],
        env={
            **os.environ,
            "GITHUB_EVENT_NAME": "workflow_dispatch",
            "GITHUB_OUTPUT": str(output),
            "GITHUB_REPOSITORY": "invarlock/invarlock",
            "INVARLOCK_EVENT_SHA": event_sha,
            "INVARLOCK_MANUAL_CANDIDATE_VERSION": "0.13.0",
            "INVARLOCK_MANUAL_PUBLISH": "false",
            "INVARLOCK_MANUAL_RELEASE_TAG": "",
        },
        check=True,
    )
    assert output.read_text(encoding="utf-8").splitlines() == [
        "release_tag=v0.13.0",
        f"release_sha={event_sha}",
    ]


def test_release_nonpublishing_dispatch_rejects_tag_or_invalid_version(
    tmp_path: Path,
) -> None:
    workflow = _load(WORKFLOWS / "release.yml")
    run = _step(
        workflow["jobs"]["resolve_release_ref"]["steps"],
        "Resolve release ref",
    )["run"]
    common = {
        **os.environ,
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_OUTPUT": str(tmp_path / "github-output"),
        "GITHUB_REPOSITORY": "invarlock/invarlock",
        "INVARLOCK_EVENT_SHA": "a" * 40,
        "INVARLOCK_MANUAL_PUBLISH": "false",
    }
    tagged = subprocess.run(
        ["bash", "-c", run],
        env={
            **common,
            "INVARLOCK_MANUAL_CANDIDATE_VERSION": "0.13.0",
            "INVARLOCK_MANUAL_RELEASE_TAG": "v0.13.0",
        },
        check=False,
        capture_output=True,
        text=True,
    )
    assert tagged.returncode != 0
    assert "release_tag must be empty" in tagged.stderr

    invalid = subprocess.run(
        ["bash", "-c", run],
        env={
            **common,
            "INVARLOCK_MANUAL_CANDIDATE_VERSION": "v0.13.0",
            "INVARLOCK_MANUAL_RELEASE_TAG": "",
        },
        check=False,
        capture_output=True,
        text=True,
    )
    assert invalid.returncode != 0
    assert "candidate_version must be a version" in invalid.stderr


def test_release_jobs_outlive_hosted_verification_worst_case() -> None:
    workflow = _load(WORKFLOWS / "release.yml")
    jobs = workflow["jobs"]
    signature = inspect.signature(hosted_verifier.verify_hosted_distributions)
    attempts = signature.parameters["attempts"].default
    retry_delay = signature.parameters["retry_delay"].default
    request_timeout = signature.parameters["timeout"].default

    assert isinstance(attempts, int)
    assert isinstance(retry_delay, float)
    assert isinstance(request_timeout, float)
    requests_per_attempt = len(hosted_verifier.PROJECTS) * 3
    verifier_worst_case_seconds = (
        attempts * requests_per_attempt * request_timeout + (attempts - 1) * retry_delay
    )
    required_job_minutes = math.ceil(verifier_worst_case_seconds / 60) + 15

    assert jobs["verify_hosted_release"]["timeout-minutes"] >= required_job_minutes
    assert jobs["published_install_smoke"]["timeout-minutes"] >= required_job_minutes


@pytest.mark.parametrize("target", ["testpypi", "pypi"])
def test_release_publication_has_one_complete_path(target: str) -> None:
    workflow = _load(WORKFLOWS / "release.yml")
    inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {
        "publish",
        "target",
        "release_tag",
        "candidate_version",
        "candidate_run_id",
    }
    assert inputs["target"]["options"] == ["testpypi", "pypi"]
    jobs = workflow["jobs"]
    path = (
        "authorize_candidate",
        "prepare_publication",
        "publish",
        "verify_hosted_release",
        "published_install_smoke",
        "publish_documentation",
    )
    previous = "resolve_release_ref"
    for name in path:
        job = jobs[name]
        needs = job["needs"]
        assert previous in ([needs] if isinstance(needs, str) else needs)
        condition = " ".join(job["if"].split())
        expected = (
            "${{ github.event_name == 'workflow_dispatch' && inputs.publish == true"
        )
        if name in {"authorize_candidate", "prepare_publication", "publish"}:
            expected += " && inputs.release_tag != ''"
        elif name == "publish_documentation":
            expected += " && inputs.target == 'pypi'"
        assert condition == expected + " }}"
        assert "continue-on-error" not in job
        for step in job.get("steps", []):
            assert "continue-on-error" not in step
            assert "if" not in step
        previous = name
    validate = _step(
        jobs["authorize_candidate"]["steps"], "Validate publication inputs"
    )
    result = subprocess.run(
        ["bash", "-c", validate["run"]],
        env={
            **os.environ,
            "INVARLOCK_CANDIDATE_RUN_ID": "1234",
            "INVARLOCK_PUBLISH_TARGET": target,
            "GITHUB_RUN_ID": "5678",
        },
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("archive_count", [0, 1, 2, 3])
def test_release_stages_only_the_complete_distribution_pair(
    tmp_path: Path,
    archive_count: int,
) -> None:
    workflow = _load(WORKFLOWS / "release.yml")
    preparation = workflow["jobs"]["prepare_publication"]
    stage = _step(preparation["steps"], "Stage publish distributions")["run"]
    release_dist = tmp_path / "_release_dist"
    release_dist.mkdir()
    filenames = (
        "invarlock-0.13.0-py3-none-any.whl",
        "invarlock-0.13.0.tar.gz",
        "invarlock-0.12.0.tar.gz",
    )
    for filename in filenames[:archive_count]:
        (release_dist / filename).write_bytes(b"distribution")
    (release_dist / "SHA256SUMS").write_text("ledger", encoding="utf-8")
    result = subprocess.run(
        ["bash", "-c", stage],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )
    if archive_count == 2:
        assert result.returncode == 0, result.stderr
        assert sorted(
            path.name for path in (tmp_path / "publish-dist").iterdir()
        ) == list(filenames[:2])
    else:
        assert result.returncode != 0
        assert "expected one wheel and one source archive" in result.stderr
        assert not list((tmp_path / "publish-dist").iterdir())


def test_docs_publish_validates_dispatch_input_before_using_it_as_a_path() -> None:
    workflow = _load(WORKFLOWS / "docs-publish.yml")
    steps = workflow["jobs"]["publish"]["steps"]
    resolve = _step(steps, "Resolve docs version")

    assert "${{ github.event.inputs.docs_version }}" not in resolve["run"]
    assert resolve["env"]["INVARLOCK_DOCS_VERSION_OVERRIDE"] == (
        "${{ inputs.docs_version }}"
    )
    assert "${override#v}" in resolve["run"]
    assert "one safe path component" in resolve["run"]
    assert "[A-Za-z0-9._-]" in resolve["run"]


def test_docs_publish_supports_atomic_tagged_release_publication() -> None:
    workflow = _load(WORKFLOWS / "docs-publish.yml")
    assert workflow["on"]["push"]["branches"] == ["main"]
    call_inputs = workflow["on"]["workflow_call"]["inputs"]
    assert call_inputs["docs_version"] == {
        "description": "Version label to publish (a leading v is removed)",
        "required": True,
        "type": "string",
    }
    assert call_inputs["publish_latest"] == {
        "required": False,
        "type": "boolean",
        "default": False,
        "description": "Also publish this exact source as latest",
    }
    assert workflow["concurrency"] == {
        "group": "docs-publish",
        "cancel-in-progress": False,
    }

    publish = _step(workflow["jobs"]["publish"]["steps"], "Publish versioned site")
    assert publish["env"]["INVARLOCK_PUBLISH_LATEST"] == (
        "${{ inputs.publish_latest }}"
    )
    assert 'rm -rf "${DOCS_VERSION}"' in publish["run"]
    assert "rm -rf latest" in publish["run"]
    assert 'git add "${DOCS_VERSION}" index.html' in publish["run"]
    assert "git add latest stable" in publish["run"]
    assert 'stable_target="../${DOCS_VERSION}/"' in publish["run"]


def test_docs_publish_resolves_tag_labels_and_rejects_traversal(
    tmp_path: Path,
) -> None:
    workflow = _load(WORKFLOWS / "docs-publish.yml")
    resolve = _step(workflow["jobs"]["publish"]["steps"], "Resolve docs version")
    output = tmp_path / "output"
    env = {
        **os.environ,
        "GITHUB_OUTPUT": str(output),
        "INVARLOCK_DOCS_REF_NAME": "v0.15.0",
        "INVARLOCK_DOCS_VERSION_OVERRIDE": "v0.15.0",
    }
    subprocess.run(["bash", "-c", resolve["run"]], env=env, check=True)
    assert output.read_text(encoding="utf-8") == "docs_version=0.15.0\n"

    env["INVARLOCK_DOCS_VERSION_OVERRIDE"] = "../latest"
    rejected = subprocess.run(
        ["bash", "-c", resolve["run"]],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert rejected.returncode != 0
    assert "one safe path component" in rejected.stderr


def test_docs_publish_writes_version_latest_and_stable_atomically(
    tmp_path: Path,
) -> None:
    workflow = _load(WORKFLOWS / "docs-publish.yml")
    publish = _step(workflow["jobs"]["publish"]["steps"], "Publish versioned site")
    remote = tmp_path / "origin.git"
    checkout = tmp_path / "checkout"
    runner_temp = tmp_path / "runner"
    checkout.mkdir()
    runner_temp.mkdir()

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=checkout,
            text=True,
            capture_output=True,
            check=True,
        )

    subprocess.run(
        ["git", "init", "--bare", str(remote)],
        text=True,
        capture_output=True,
        check=True,
    )
    git("init")
    git("config", "user.name", "Test Publisher")
    git("config", "user.email", "publisher@example.invalid")
    (checkout / "README.md").write_text("source\n", encoding="utf-8")
    git("add", "README.md")
    git("commit", "-m", "source")
    git("branch", "-M", "main")
    git("remote", "add", "origin", str(remote))
    git("push", "-u", "origin", "main")
    git("switch", "--orphan", "gh-pages")
    git("rm", "-rf", "--ignore-unmatch", "README.md")
    (checkout / "index.html").write_text("old\n", encoding="utf-8")
    git("add", "index.html")
    git("commit", "-m", "initial pages")
    git("push", "origin", "gh-pages")
    git("switch", "main")

    site = checkout / "site-build"
    site.mkdir()
    (site / "index.html").write_text("release docs\n", encoding="utf-8")
    subprocess.run(
        ["bash", "-c", publish["run"]],
        cwd=checkout,
        env={
            **os.environ,
            "DOCS_VERSION": "0.15.0",
            "GITHUB_WORKSPACE": str(checkout),
            "INVARLOCK_PUBLISH_LATEST": "true",
            "RUNNER_TEMP": str(runner_temp),
        },
        check=True,
    )
    git("fetch", "origin", "gh-pages")

    def published(path: str) -> str:
        return git("show", f"origin/gh-pages:{path}").stdout

    assert published("0.15.0/index.html") == "release docs\n"
    assert published("latest/index.html") == "release docs\n"
    assert "url=latest/" in published("index.html")
    assert "url=../0.15.0/" in published("stable/index.html")

    (site / "index.html").write_text("main docs\n", encoding="utf-8")
    second_runner_temp = tmp_path / "runner-main"
    second_runner_temp.mkdir()
    subprocess.run(
        ["bash", "-c", publish["run"]],
        cwd=checkout,
        env={
            **os.environ,
            "DOCS_VERSION": "latest",
            "GITHUB_WORKSPACE": str(checkout),
            "INVARLOCK_PUBLISH_LATEST": "false",
            "RUNNER_TEMP": str(second_runner_temp),
        },
        check=True,
    )
    git("fetch", "origin", "gh-pages")
    assert published("latest/index.html") == "main docs\n"
    assert "url=../0.15.0/" in published("stable/index.html")


def test_release_publishes_docs_only_after_verified_production() -> None:
    workflow = _load(WORKFLOWS / "release.yml")
    docs = workflow["jobs"]["publish_documentation"]

    assert set(docs["needs"]) == {"published_install_smoke", "resolve_release_ref"}
    assert docs["uses"] == "./.github/workflows/docs-publish.yml"
    assert docs["permissions"] == {"contents": "write"}
    assert "inputs.publish == true" in docs["if"]
    assert "inputs.target == 'pypi'" in docs["if"]
    assert docs["with"] == {
        "docs_version": "${{ needs.resolve_release_ref.outputs.release_tag }}",
        "publish_latest": True,
    }


def test_codeql_and_scorecards_keep_least_privilege() -> None:
    codeql = _load(WORKFLOWS / "codeql.yml")
    analyze = codeql["jobs"]["analyze"]
    assert analyze["permissions"] == {
        "contents": "read",
        "actions": "read",
        "security-events": "write",
    }

    scorecards = _load(WORKFLOWS / "scorecards.yml")
    assert scorecards["permissions"] == {"contents": "read"}
    assert scorecards["jobs"]["analysis"]["permissions"] == {
        "id-token": "write",
        "security-events": "write",
    }


def test_repo_hygiene_covers_integration_branch_and_renames() -> None:
    workflow = _load(WORKFLOWS / "repo-hygiene.yml")
    assert workflow["on"]["pull_request"]["branches"] == ["main", "staging/next"]

    generated = _step(
        workflow["jobs"]["no-generated-artifacts"]["steps"],
        "Detect forbidden files in PR diff",
    )
    large = _step(
        workflow["jobs"]["large-files"]["steps"],
        "Prevent >10MB files in PR diff",
    )
    assert "--diff-filter=ACMR" in generated["run"]
    assert "--diff-filter=ACMR" in large["run"]


def test_runtime_workflow_installs_verify_the_derived_wheel_before_resolution() -> None:
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for step in _steps(_load(path)):
            command = str(step.get("run", ""))
            for line in command.splitlines():
                if "pip install" not in line or not any(
                    lock in line for lock in ("/ci-hf-", "/hf-py")
                ):
                    continue
                assert "--find-links runtime/wheels" in line, (path, step)
                prefix = command.split(line, 1)[0]
                assert (
                    "python scripts/security/build_hardened_accelerate_wheel.py bootstrap"
                    in prefix
                ), (path, step)
