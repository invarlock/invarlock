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

import pytest

from scripts.release import verify_hosted_distributions as hosted_verifier
from tests.ci._support_workflows import _load, _step, _steps

pytest.register_assert_rewrite("tests.ci._support_release_workflow")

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
        "get-uri": {"basic-ftp": "6.2.8"},
        "body-parser": "2.4.0",
        "fast-uri": "3.1.9",
        "glob": "15.0.20",
        "ip-address": "10.7.4",
        "minimatch": "11.0.31",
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
        "parse5": "8.1.1",
        "engine.io": "6.6.13",
        "engine.io-client": "6.6.9",
        "socket.io-adapter": "2.5.9",
        "ws": "8.23.4",
        "fast-xml-parser": "5.12.2",
        "glob": "15.0.20",
        "minimatch": "11.0.31",
        "semver": "7.8.6",
        "basic-ftp": "6.2.8",
        "body-parser": "2.4.0",
        "fast-uri": "3.1.9",
        "ip-address": "10.7.4",
        "zod": "4.6.7",
    }.items():
        assert lock["packages"][f"node_modules/{package}"]["version"] == version
        # Check nested copies as well as the required top-level installation.
        assert all(
            entry["version"] == version
            for path, entry in lock["packages"].items()
            if path.rsplit("node_modules/", 1)[-1] == package
        )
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
    from tests.ci import _support_release_workflow as release

    workflow = _load(WORKFLOWS / "release.yml")
    jobs = workflow["jobs"]

    release.assert_release_ref(workflow)
    release.assert_build_requirements(jobs)
    release.assert_coverage_gates(jobs)
    release.assert_distribution_checks(jobs["build_check"])
    release.assert_build_security_checks(jobs["build_check"])
    release.assert_attestation(jobs)
    release.assert_authorization(jobs)
    release.assert_publication_preparation(jobs)
    release.assert_trusted_publishing(jobs)
    release.assert_hosted_verification(jobs)
    release.assert_published_install(jobs)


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
