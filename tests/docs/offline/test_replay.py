"""Exercise offline qualification and replay commands with retained inputs."""

import hashlib
import json
import shutil

import pytest

from tests.docs.offline.commands import ROOT, block, read, run, stage


def test_harness_likelihood_replay_and_new_signer(tmp_path):
    reference = "examples/captured-results/references/harness-likelihood"
    page = f"{reference}/README.md"
    stage(
        tmp_path, reference, "examples/captured-results/harness_likelihood_handoff.py"
    )
    output = run(
        tmp_path,
        # Keep the recipient and both temporary keys in pytest's workspace.
        block(page, "REPLAY_ROOT=").replace("$(mktemp -d)", "$PWD"),
        block(page, '--keygen "$RECIPIENT/operator-keys"'),
    )
    assert "6 usable pairs" in output
    recipient = tmp_path / "recipient"
    receipt = read(recipient / "verification.receipt.json")["statement"]
    assert receipt["verdict"]["integrity_ok"]
    assert receipt["verdict"]["policy_verdict"] == "pass"
    for name in ("report.html", "report.md"):
        assert (recipient / name).stat().st_size > 0
    for side in ("baseline", "subject"):
        records = f"evidence/records/{side}.json"
        assert read(recipient / records) == read(tmp_path / reference / records)


@pytest.mark.parametrize("profile,status", [("promptfoo", 0), ("mlflow", 3)])
def test_qualification_requires_authority(tmp_path, profile, status):
    bundle = ROOT / "examples/evaluator-qualification"
    retained = bundle / "artifacts" / profile
    shutil.copyfile(bundle / "schedule.json", tmp_path / "schedule.json")
    for name in ("profile.json", "export.json", "upstream-output.json"):
        shutil.copyfile(retained / name, tmp_path / name)
    command = block(
        "docs/reference/evaluator-qualification.md", "--require-verdict-authority"
    )
    result = json.loads(run(tmp_path, command, status=status))
    assert result == read(retained / "qualification-result.json")
    assert result == read(tmp_path / "qualification-result.json")


def test_maintained_capture_matrix(tmp_path):
    source = "examples/evaluator-qualification/maintained"
    stage(tmp_path, source, "examples/evaluator-qualification/matrix.json")
    rows = json.loads(run(tmp_path, block(f"{source}/CAPTURE.md", "capture.py matrix")))
    expected = {
        path.name
        for path in (ROOT / "examples/evaluator-qualification/artifacts").iterdir()
        if path.is_dir()
    }
    assert sorted(row["ecosystem"] for row in rows) == sorted(expected)


def test_provider_contracts_without_backends(tmp_path):
    command = block(
        "docs/user-guide/troubleshooting.md", "runtime_providers.llama_cpp_conformance"
    )
    results = [json.loads(line) for line in run(tmp_path, command).splitlines()]
    assert {row["provider"] for row in results} == {
        "llama_cpp",
        "tensorrt_llm",
        "hf_vision_text",
    }
    assert all(row["ok"] and not row["errors"] for row in results)


def test_container_archive_checksums_and_extraction(tmp_path):
    source = "examples/qualification/container-engines"
    stage(tmp_path, source)
    command = block(f"{source}/README.md", "shasum -a 256")
    run(tmp_path, command)
    archive = tmp_path / source
    manifest = read(archive / "extracted-reference/manifest.json")
    assert len(manifest["rows"]) == 14
    check = block(f"{source}/README.md", "container-engines/replay.py")
    # Use the checkout like the rest of this suite, without requiring an installed wheel.
    result = json.loads(run(tmp_path, check.replace("python -I ", "python ")))
    assert result["ok"] and result["pack_count"] == len(manifest["rows"])
    assert all(
        row["receipt_ok"] and row["evidence_accepted"] for row in result["results"]
    )


def test_judge_archive_validation_matches_the_published_pins(tmp_path):
    reference = "examples/judge-measurements/references/k2-32b"
    pins = read(ROOT / reference / "archive.json")
    bundle = f"{reference}/reference.zip"
    stage(tmp_path, "examples/judge_measurements_reference.py", bundle)
    command = block(
        f"{reference}/README.md", "judge_measurements_reference.py validate"
    )
    output = json.loads(run(tmp_path, command))
    assert output["ok"] and output["independently_pinned"]
    assert output["new_model_calls"] == 0
    assert output["manifest_sha256"] == pins["reference_manifest_sha256"]
    assert (
        hashlib.sha256((tmp_path / bundle).read_bytes()).hexdigest()
        == pins["archive"]["sha256"]
    )


def test_campaign_planning_stops_before_download(tmp_path):
    command = block("examples/qualification/k2-horizon/README.md", "k2_campaign plan")
    # The rest of this block runs pytest itself.
    plan, _, _ = command.partition("\n\n")
    run(tmp_path, plan)
    draft = read(tmp_path / "draft-0.9b.json")
    assert draft["status"] == "candidate_not_qualified"
    assert draft["model"]["id"] == "0.9b"
    assert draft["cases"] and draft["preflight_cases"]


@pytest.mark.parametrize("command", ["qualification", "records"])
def test_capture_existing_cases(tmp_path, command):
    root = "examples/evaluator-qualification"
    source = f"{root}/maintained"
    stage(tmp_path, source, f"{root}/matrix.json", f"{root}/cases.json")
    cases = read(tmp_path / root / "cases.json")["records"]
    records = [
        {
            "id": row["record_id"],
            "input": row["input"],
            "expected": row["reference"],
            "output": row["output"],
        }
        for row in cases
    ]
    if command == "qualification":
        stage(tmp_path, f"{root}/schedule.json", f"{root}/artifacts/inspect-ai")
    else:
        (tmp_path / "original-records.json").write_text(json.dumps(records))
    digest = "sha256:" + "a" * 64
    run(
        tmp_path,
        block(f"{source}/CAPTURE.md", f"capture.py {command} "),
        EVALUATOR_VERSION="1.0",
        MODEL_ARTIFACT_DIGEST=digest,
    )
    captured = read(tmp_path / "captured-baseline.json")
    assert captured["run_id"] == "existing-baseline"
    assert captured["artifact_digest"] == digest
    for actual, expected in zip(captured["records"], records, strict=True):
        assert expected.items() <= actual.items()


def test_signed_transaction_measurements(tmp_path):
    # Read the original packages in place. The script uses TMPDIR for new receipts.
    command = block(
        "examples/evaluator-qualification/signed-transactions/README.md",
        "measure_signed_transactions.py",
    )
    result = json.loads(run(tmp_path, command, cwd=ROOT))
    assert result["runs"] == 7
    assert sorted(row["policy_verdict"] for row in result["transactions"]) == [
        "fail"
    ] * 3 + ["pass"]
