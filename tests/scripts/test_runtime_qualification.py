"""Readiness, canary and full qualification runs through summary publication."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

from scripts import runtime_qualification
from tests.scripts._support_runtime_qualification import (
    ROOT,
    RUNTIME_DIGEST,
    SOURCE_COMMIT,
    _Candidate,
    _command,
    _execute,
    _fake_python,
    _inputs,
    _write_control,
    build_candidate,
)

PACK_DIGEST = "sha256:" + "a" * 64
CANARY_PACK_DIGEST = "sha256:" + "b" * 64
TRUST_DIGEST = "sha256:" + "c" * 64


@pytest.fixture(scope="module")
def candidate(tmp_path_factory: pytest.TempPathFactory) -> _Candidate:
    """Build one read-only candidate for this module, with separate per-test outputs."""
    return build_candidate(tmp_path_factory)


def _qualified_invocations(log: Path) -> list[dict[str, object]]:
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    probe, *invocations = entries
    assert probe["arguments"][0] == "-c"
    return invocations


def test_readiness_runs_preflight_and_repository_precheck_only(
    tmp_path: Path, candidate: _Candidate
) -> None:
    completed, paths, log = _execute(tmp_path, candidate, mode="readiness")

    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["ok"] is True
    assert result["mode"] == "readiness"
    assert result["stage"] == "ready"
    assert result["verification_inputs"]["trust_profile_digest"] == TRUST_DIGEST
    assert result["request_sha256"] == (
        "sha256:" + hashlib.sha256(paths["request"].read_bytes()).hexdigest()
    )
    invocations = _qualified_invocations(log)
    assert len(invocations) == 3
    assert invocations[0]["arguments"][0].endswith("qualification_receipt_check.py")
    assert invocations[0]["arguments"][
        invocations[0]["arguments"].index(
            "--expected-runtime-image-digest"
        ) : invocations[0]["arguments"].index("--expected-runtime-image-digest") + 2
    ] == ["--expected-runtime-image-digest", RUNTIME_DIGEST]
    captured_request = Path(
        invocations[0]["arguments"][
            invocations[0]["arguments"].index("--expected-request") + 1
        ]
    )
    captured_root = Path(
        invocations[0]["arguments"][
            invocations[0]["arguments"].index("--expected-request-root") + 1
        ]
    )
    assert captured_request.name == paths["request"].name
    assert captured_root.resolve() == paths["request"].parent.resolve()
    assert captured_request.parent != captured_root
    assert invocations[1]["request_mode"] == stat.S_IRUSR
    assert not captured_request.parent.exists()
    assert invocations[1]["arguments"][:3] == ["-m", "invarlock", "evaluate"]
    assert "--preflight" in invocations[1]["arguments"]
    assert invocations[2]["arguments"][0].endswith("qualification_precheck.py")
    child_directories = {entry["cwd"] for entry in invocations}
    assert len(child_directories) == 1
    child_directory = Path(child_directories.pop())
    assert child_directory.name == "work"
    assert child_directory != ROOT
    assert all(entry["source_mode"] == stat.S_IRUSR for entry in invocations)
    assert not child_directory.parent.exists()
    assert all(entry["pythonpath"] is None for entry in invocations)
    authenticated_helpers = child_directory.parent / "source" / "scripts"
    assert (
        Path(invocations[0]["arguments"][0]).parent.resolve()
        == authenticated_helpers.resolve()
    )
    assert (
        Path(invocations[2]["arguments"][0]).parent.resolve()
        == authenticated_helpers.resolve()
    )


def test_canary_bootstrap_runs_without_a_prior_canary(
    tmp_path: Path, candidate: _Candidate
) -> None:
    completed, _paths, log = _execute(tmp_path, candidate, mode="canary")

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["mode"] == "canary"
    invocations = _qualified_invocations(log)
    assert not any(
        "--expected-runtime-image-digest" in entry["arguments"] for entry in invocations
    )
    assert invocations[0]["arguments"][:3] == ["-m", "invarlock", "evaluate"]


def test_canary_failure_stops_before_lane_preflight(
    tmp_path: Path, candidate: _Candidate
) -> None:
    completed, paths, log = _execute(
        tmp_path,
        candidate,
        failure_stage="canary_prerequisite",
    )

    assert completed.returncode == 2
    failure = json.loads(completed.stderr)
    assert failure["stage"] == "canary_prerequisite"
    invocations = _qualified_invocations(log)
    assert len(invocations) == 1
    assert invocations[0]["arguments"][0].endswith("qualification_receipt_check.py")
    assert not paths["evidence"].exists()


def test_canary_image_mismatch_stops_before_lane_preflight(
    tmp_path: Path, candidate: _Candidate
) -> None:
    completed, paths, log = _execute(
        tmp_path,
        candidate,
        canary_runtime_digest="sha256:" + "9" * 64,
    )

    assert completed.returncode == 2
    failure = json.loads(completed.stderr)
    assert failure["stage"] == "canary_prerequisite"
    assert "exact qualification image" in failure["errors"][0]
    invocations = _qualified_invocations(log)
    assert len(invocations) == 1
    assert not paths["evidence"].exists()


def test_readiness_resolves_relative_output_against_original_request_root(
    tmp_path: Path,
    candidate: _Candidate,
) -> None:
    completed, paths, _log = _execute(
        tmp_path,
        candidate,
        mode="readiness",
        preflight_output="relative",
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["evidence"] == str(paths["evidence"])


def test_readiness_rejects_a_preflight_bound_to_another_destination(
    tmp_path: Path,
    candidate: _Candidate,
) -> None:
    completed, paths, log = _execute(
        tmp_path,
        candidate,
        mode="readiness",
        preflight_output="mismatched",
    )

    assert completed.returncode == 2
    failure = json.loads(completed.stderr)
    assert failure["stage"] == "preflight_binding"
    assert "does not match --evidence" in failure["errors"][0]
    invocations = _qualified_invocations(log)
    assert len(invocations) == 2
    assert "--preflight" in invocations[-1]["arguments"]
    assert not paths["evidence"].exists()


def test_missing_precheck_dependency_is_a_structured_stage_failure(
    tmp_path: Path,
    candidate: _Candidate,
) -> None:
    completed, _paths, _log = _execute(
        tmp_path, candidate, mode="readiness", failure_stage="trust_precheck"
    )

    assert completed.returncode == 2
    failure = json.loads(completed.stderr)
    assert failure["ok"] is False
    assert failure["stage"] == "trust_precheck"
    assert "ModuleNotFoundError" in failure["diagnostic"]["output"]


def test_readiness_accepts_a_request_in_a_read_only_directory(
    tmp_path: Path, candidate: _Candidate
) -> None:
    python, log = _fake_python(tmp_path)
    paths = _inputs(tmp_path, candidate)
    request_root = tmp_path / "fixed-inputs"
    request_root.mkdir()
    request = request_root / "request.yaml"
    paths["request"].replace(request)
    paths["request"] = request
    request_root.chmod(0o500)
    try:
        _write_control(tmp_path, paths)
        completed = subprocess.run(
            _command(tmp_path, mode="readiness", python=python, paths=paths),
            cwd=ROOT,
            env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"},
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        request_root.chmod(0o700)

    assert completed.returncode == 0, completed.stderr
    assert log.exists()


def test_run_rejects_trust_substitution_before_summary(
    tmp_path: Path, candidate: _Candidate
) -> None:
    completed, paths, _log = _execute(
        tmp_path,
        candidate,
        verified_trust="sha256:" + "f" * 64,
    )

    assert completed.returncode == 2
    failure = json.loads(completed.stderr)
    assert failure["stage"] == "verification_binding"
    assert "trust-profile" in failure["errors"][0]
    assert not paths["summary"].exists()


@pytest.mark.parametrize(
    "binding_mutation",
    (
        "artifact_digests",
        "policy_digest",
        "runtime_digests",
        "schedule_digest",
        "signer_fingerprint",
        "request_digest",
        "observed_signer_fingerprint",
        "strict_errors",
        "strict_authenticity",
        "verifier_fingerprint",
        "verifier_identity",
        "signed_receipt",
    ),
)
def test_run_rejects_every_expanded_trust_binding_substitution(
    tmp_path: Path, candidate: _Candidate, binding_mutation: str
) -> None:
    completed, paths, _log = _execute(
        tmp_path, candidate, binding_mutation=binding_mutation
    )

    assert completed.returncode == 2
    failure = json.loads(completed.stderr)
    assert failure["stage"] == "verification_binding"
    assert not paths["summary"].exists()


def test_existing_summary_fails_before_any_qualification_command(
    tmp_path: Path,
    candidate: _Candidate,
) -> None:
    python, log = _fake_python(tmp_path)
    paths = _inputs(tmp_path, candidate)
    paths["summary"].write_text("existing\n", encoding="utf-8")
    _write_control(tmp_path, paths)

    completed = subprocess.run(
        _command(tmp_path, mode="run", python=python, paths=paths),
        cwd=ROOT,
        env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 2
    failure = json.loads(completed.stderr)
    assert failure["stage"] == "configuration"
    assert "summary already exists" in failure["errors"][0]
    assert not log.exists()


@pytest.mark.parametrize(
    ("failure_stage", "expected_stage", "with_report"),
    (
        ("preflight", "preflight", False),
        ("runtime_source", "runtime_source", False),
        ("evaluation", "evaluation", False),
        ("verification", "verification", False),
        ("receipt_verification", "receipt_verification", False),
        ("report", "report", True),
    ),
)
def test_child_failures_preserve_structured_stage_diagnostics(
    tmp_path: Path,
    candidate: _Candidate,
    failure_stage: str,
    expected_stage: str,
    with_report: bool,
) -> None:
    completed, paths, _log = _execute(
        tmp_path,
        candidate,
        failure_stage=failure_stage,
        report=with_report,
    )

    assert completed.returncode == 2
    failure = json.loads(completed.stderr)
    assert failure["stage"] == expected_stage
    assert failure_stage + " sentinel" in json.dumps(failure["diagnostic"])
    assert not paths["summary"].exists()


def test_successful_run_writes_a_private_complete_no_clobber_summary(
    tmp_path: Path,
    candidate: _Candidate,
) -> None:
    completed, paths, log = _execute(tmp_path, candidate, report=True)

    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary == result
    assert paths["summary"].read_bytes() == completed.stdout.encode("utf-8")
    assert summary["stage"] == "complete"
    source_bundle_digest = (
        "sha256:" + hashlib.sha256(paths["source_bundle"].read_bytes()).hexdigest()
    )
    assert summary["source"] == {
        "bundle_sha256": source_bundle_digest,
        "commit": SOURCE_COMMIT,
        "execution_tree_sha256": runtime_qualification._authenticate_source_bundle(  # noqa: SLF001
            paths["source_bundle"],
            declared_digest=source_bundle_digest,
            source_commit=SOURCE_COMMIT,
            root=ROOT,
        ),
    }
    assert summary["runtime"] == {
        "image": RUNTIME_DIGEST,
        "image_digest": RUNTIME_DIGEST,
    }
    manifest_bytes = paths["candidate_manifest"].read_bytes()
    manifest = json.loads(manifest_bytes)
    assert summary["host_runtime"] == {
        "candidate_manifest_sha256": "sha256:"
        + hashlib.sha256(manifest_bytes).hexdigest(),
        "candidate_wheels": [
            {
                "distribution": "invarlock",
                "filename": Path(manifest["wheels"][0]["path"]).name,
                "sha256": manifest["wheels"][0]["sha256"],
                "version": "0.12.1",
            }
        ],
        "python": {
            "path": str(tmp_path / "qualification-python"),
            "resolved_path": str(tmp_path / "qualification-python"),
            "sha256": "sha256:"
            + hashlib.sha256(
                (tmp_path / "qualification-python").read_bytes()
            ).hexdigest(),
        },
    }
    assert summary["evidence"]["pack_manifest_digest"] == PACK_DIGEST
    assert summary["canary"] == {
        "compatibility": {
            "acceptance": {"kind": "builtin_metric", "metric": "exact_match"},
            "device_classes": {"baseline": "cuda", "subject": "cuda"},
            "providers": {
                "baseline": "hf_transformers",
                "subject": "hf_transformers",
            },
            "task": "text_causal",
        },
        "pack_manifest_digest": CANARY_PACK_DIGEST,
        "receipt_sha256": "sha256:"
        + hashlib.sha256(paths["canary_receipt"].read_bytes()).hexdigest(),
        "runtime_image_digest": RUNTIME_DIGEST,
    }
    assert summary["verification_inputs"]["trust_profile_digest"] == TRUST_DIGEST
    assert summary["receipt"]["sha256"] == (
        "sha256:" + hashlib.sha256(paths["receipt"].read_bytes()).hexdigest()
    )
    assert summary["report"]["sha256"] == (
        "sha256:" + hashlib.sha256(paths["report"].read_bytes()).hexdigest()
    )
    assert stat.S_IMODE(paths["summary"].stat().st_mode) == 0o600
    invocations = [json.loads(line) for line in log.read_text().splitlines()]
    assert {Path(entry["engine_path"]).parent.name for entry in invocations} == {
        "engine-bin"
    }
    assert {entry["engine_resolved_path"] for entry in invocations} == {
        str(tmp_path / "docker")
    }
    canary_check = next(
        entry
        for entry in invocations
        if entry["arguments"][0].endswith("qualification_receipt_check.py")
        and "--expected-runtime-image-digest" in entry["arguments"]
    )
    assert (
        canary_check["arguments"][
            canary_check["arguments"].index("--expected-runtime-device") + 1
        ]
        == "cuda:0"
    )
    assert [
        entry["arguments"][2]
        for entry in invocations
        if entry["arguments"][:2] == ["-m", "invarlock"]
    ] == [
        "evaluate",
        "evaluate",
        "verify",
        "report",
    ]
    assert (
        sum(
            entry["arguments"][0].endswith("qualification_receipt_check.py")
            for entry in invocations
        )
        == 3
    )
    assert invocations[-2]["arguments"][:3] == ["-m", "invarlock", "report"]
    assert invocations[-1]["arguments"] == invocations[-3]["arguments"]
    assert invocations[-1]["arguments"][0].endswith("qualification_receipt_check.py")


def test_report_cannot_replace_a_summary_created_during_qualification(
    tmp_path: Path, candidate: _Candidate
) -> None:
    completed, paths, _log = _execute(
        tmp_path, candidate, report=True, binding_mutation="summary_occupied"
    )

    assert completed.returncode == 2
    assert completed.stdout == ""
    failure = json.loads(completed.stderr)
    assert failure["stage"] == "configuration"
    assert failure["errors"] == ["qualification summary already exists"]
    assert paths["report"].is_file()
    assert paths["summary"].read_bytes() == b"concurrent writer\n"


def test_preflight_rejects_container_engine_mutation(
    tmp_path: Path, candidate: _Candidate
) -> None:
    completed, paths, _log = _execute(
        tmp_path,
        candidate,
        failure_stage="container_engine_mutation",
    )

    assert completed.returncode == 2
    failure = json.loads(completed.stderr)
    assert failure["stage"] == "preflight"
    assert failure["errors"] == ["container engine changed after configuration"]
    assert not paths["summary"].exists()


def test_qualification_accepts_actual_retained_native_report(tmp_path: Path) -> None:
    from invarlock.evidence_reporting import render_evidence

    evidence = ROOT / "public_evidence/evidence/mistral-7b-weight-scale-hf/evidence"
    before = {
        path.relative_to(evidence): path.read_bytes()
        for path in evidence.rglob("*")
        if path.is_file()
    }
    destination = tmp_path / "report.html"
    result = render_evidence(evidence, html_path=destination)
    rendered = runtime_qualification._successful_json(
        subprocess.CompletedProcess([], 0, stdout=result.as_json(), stderr=""),
        stage="report",
        expected_format="invarlock/evidence-report-v2",
    )
    pack_digest = "sha256:" + hashlib.sha256(before[Path("manifest.json")]).hexdigest()
    runtime_qualification._verify_report_binding(
        rendered, pack_digest=pack_digest, report=destination
    )
    assert destination.is_file()
    assert before == {
        path.relative_to(evidence): path.read_bytes()
        for path in evidence.rglob("*")
        if path.is_file()
    }
    for field, changed in (
        ("kind", "captured"),
        ("pack_manifest_digest", "sha256:" + "0" * 64),
        ("requested_outputs", {}),
        ("written_outputs", {}),
        ("failed_output", "html"),
        ("errors", ["write failed"]),
    ):
        with pytest.raises(runtime_qualification.QualificationError):
            runtime_qualification._verify_report_binding(
                {**rendered, field: changed},
                pack_digest=pack_digest,
                report=destination,
            )


def test_run_rejects_a_renderer_pack_substitution(
    tmp_path: Path, candidate: _Candidate
) -> None:
    completed, paths, _log = _execute(
        tmp_path,
        candidate,
        report=True,
        binding_mutation="report_pack",
    )

    assert completed.returncode == 2
    failure = json.loads(completed.stderr)
    assert failure["stage"] == "report_binding"
    assert not paths["summary"].exists()


@pytest.mark.parametrize(
    ("mutation", "stage", "report"),
    (
        ("evaluation_destination", "evaluation_binding", False),
        ("request_changed", "evaluation_binding", False),
        ("verification_pack", "verification_binding", False),
        ("report_destination", "report_binding", True),
        ("receipt_changed", "report_binding", True),
    ),
)
def test_run_rejects_cross_stage_binding_drift(
    tmp_path: Path,
    candidate: _Candidate,
    mutation: str,
    stage: str,
    report: bool,
) -> None:
    completed, paths, _log = _execute(
        tmp_path,
        candidate,
        binding_mutation=mutation,
        report=report,
    )

    assert completed.returncode == 2
    assert json.loads(completed.stderr)["stage"] == stage
    assert not paths["summary"].exists()


def test_run_accepts_request_relative_evidence_publication(
    tmp_path: Path, candidate: _Candidate
) -> None:
    completed, paths, _log = _execute(
        tmp_path,
        candidate,
        binding_mutation="evaluation_relative",
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["evidence"]["pack_manifest_digest"] == (
        PACK_DIGEST
    )
    assert paths["summary"].is_file()
