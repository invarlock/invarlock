"""Release workflow assertions in the order a candidate reaches publication."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.ci._support_workflows import _step


def _step_index(steps: list[dict[str, Any]], name: str) -> int:
    return next(index for index, step in enumerate(steps) if step.get("name") == name)


def assert_release_ref(workflow: dict[str, Any]) -> None:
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


def assert_build_requirements(jobs: dict[str, Any]) -> None:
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


def assert_coverage_gates(jobs: dict[str, Any]) -> None:
    build = jobs["build_check"]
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


def assert_distribution_checks(build: dict[str, Any]) -> None:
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

    install_smoke = _step(build["steps"], "Install smoke from wheel")
    assert install_smoke["run"] == "bash scripts/ci/smoke_release_wheel.sh dist/*.whl"
    assert install_smoke["env"]["INVARLOCK_RELEASE_TAG"] == (
        "${{ needs.resolve_release_ref.outputs.release_tag }}"
    )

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
    upload_verify_index = _step_index(
        build["steps"], "Verify distribution digests before artifact upload"
    )
    upload_index = _step_index(build["steps"], "Upload dist artifacts")
    assert upload_verify_index + 1 == upload_index


def assert_build_security_checks(build: dict[str, Any]) -> None:
    gitleaks_range = _step(build["steps"], "Resolve gitleaks release range")
    assert "previous release tag is not a valid version tag" in gitleaks_range["run"]
    assert "previous_sha" in gitleaks_range["run"]
    gitleaks_scan = _step(build["steps"], "Run gitleaks release delta scan")
    assert "${{ steps.gitleaks_range.outputs.log_opts }}" not in gitleaks_scan["run"]
    assert gitleaks_scan["env"]["INVARLOCK_GITLEAKS_LOG_OPTS"] == (
        "${{ steps.gitleaks_range.outputs.log_opts }}"
    )
    secret_upload_index = _step_index(build["steps"], "Upload gitleaks artifacts")
    secret_failure_index = _step_index(build["steps"], "Fail on secret findings")
    distribution_build_index = _step_index(
        build["steps"], "Build first-party distributions"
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


def assert_attestation(jobs: dict[str, Any]) -> None:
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


def assert_authorization(jobs: dict[str, Any]) -> None:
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


def assert_publication_preparation(jobs: dict[str, Any]) -> None:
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
    verify_index = _step_index(
        preparation["steps"], "Verify distribution digests before publish"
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


def assert_trusted_publishing(jobs: dict[str, Any]) -> None:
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


def assert_hosted_verification(jobs: dict[str, Any]) -> None:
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


def assert_published_install(jobs: dict[str, Any]) -> None:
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
    assert smoke["run"] == (
        "bash scripts/ci/smoke_release_wheel.sh wheelhouse/invarlock-*.whl"
    )
    assert smoke["env"]["INVARLOCK_RELEASE_TAG"] == (
        "${{ needs.resolve_release_ref.outputs.release_tag }}"
    )

    assert "record_testpypi_promotion" not in jobs
