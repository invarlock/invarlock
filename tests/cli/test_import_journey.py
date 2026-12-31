"""Check signed import journeys and equivalent publication from runtime workers."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from invarlock.cli.app import app
from invarlock.core.checkpoint_identity import checkpoint_tree_sha256
from invarlock.core.runtime_provider import (
    RuntimeScoringRecord,
    canonical_runtime_behavioral_schedule_json,
)
from invarlock.core.schedule_preparation import (
    LocalDatasetRequest,
    prepare_local_evaluation_schedule_bytes,
)
from invarlock.evaluation_run import EvaluationRunResult, load_runtime_side_evidence
from invarlock.evaluation_runtime import CallerRuntimeResources
from invarlock.evaluation_transaction import (
    EvaluationTransactionError,
    evaluate_request_file,
)
from invarlock.evidence_pack_contract import (
    canonical_json_bytes,
    sha256_digest,
)
from invarlock.evidence_receipt import verify_signed_verification_receipt
from tests._support_evidence_pack_signing import write_signing_key as _key
from tests._support_native import (
    _input_anchors,
    _materialize_request,
    _settings,
    _side_evidence,
)
from tests.cli._support_transactions import _verify_arguments


@pytest.mark.parametrize("terminal_width", [80, 120])
def test_cli_import_verify_report_is_a_real_signed_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal_width: int
) -> None:
    monkeypatch.setattr(
        importlib.import_module("invarlock.cli.app"),
        "_console",
        lambda: Console(width=terminal_width, markup=False, highlight=False),
    )
    material = _materialize_request(tmp_path)
    evidence_key, evidence_fingerprint = _key(tmp_path / "evidence.pem")
    verifier_key, verifier_fingerprint = _key(tmp_path / "verifier.pem")
    runner = CliRunner()

    evidence = tmp_path / "artifacts/evidence"
    preflight = runner.invoke(
        app,
        [
            "evaluate",
            str(material["request"]),
            "--signing-key",
            str(evidence_key),
            "--preflight",
        ],
    )
    assert preflight.exit_code == 0, preflight.stdout
    assert "Evidence destination: artifacts/evidence" in preflight.stdout.splitlines()
    assert not evidence.exists()

    evaluated = runner.invoke(
        app,
        ["evaluate", str(material["request"]), "--signing-key", str(evidence_key)],
    )
    assert evaluated.exit_code == 0, evaluated.stdout
    assert f"Evidence: {evidence}" in evaluated.stdout.splitlines()
    normalized_request = json.loads(
        (evidence / "request.json").read_text(encoding="utf-8")
    )
    assert normalized_request["comparison"]["baseline"]["artifact"]["locator"] == (
        f"hf://org/baseline@{'b' * 40}"
    )
    assert str(tmp_path) not in json.dumps(normalized_request)
    assert normalized_request["execution"]["baseline"]["runtime_manifest"] == (
        "providers/baseline/runtime.manifest.json"
    )
    assert normalized_request["observations"] == [
        {
            "id": "subject-variance",
            "kind": "variance",
            "scope": "subject",
            "payload_digest": sha256_digest(
                (tmp_path / "inputs/subject-variance.json").read_bytes()
            ),
        }
    ]
    report_payload = json.loads(
        (evidence / "reports/evaluation.report.json").read_bytes()
    )
    assert report_payload["comparison"] == {
        "kind": "exact_match_delta_pp",
        "minimum": -100.0,
        "value": -50.0,
    }
    paired_binary = report_payload["paired_binary"]
    assert paired_binary["baseline_pass_subject_fail"] == 1
    assert paired_binary["baseline_fail_subject_pass"] == 0
    assert paired_binary["both_pass"] == 1
    assert paired_binary["both_fail"] == 0
    assert paired_binary["discordant_pairs"] == 1
    assert paired_binary["mcnemar_exact_two_sided_p_value"] == 1.0
    assert paired_binary["effect_size_pp"] == -50.0
    paired_interval = paired_binary["effect_size_confidence_interval"]
    assert paired_interval["lower_pp"] <= -50.0 <= paired_interval["upper_pp"]
    assert report_payload["uncertainty"]["lower"] == paired_interval["lower_pp"]
    assert report_payload["uncertainty"]["upper"] == paired_interval["upper_pp"]
    assert report_payload["verdict"] == "pass"
    receipt = tmp_path / "verification.receipt.json"
    runtime_digests = material["runtime_digests"]
    assert isinstance(runtime_digests, dict)
    input_anchors = _input_anchors(evidence)

    verified = runner.invoke(
        app,
        _verify_arguments(
            evidence,
            policy=material["policy"],
            anchors=input_anchors,
            runtimes=runtime_digests,
            evidence_fingerprint=evidence_fingerprint,
            receipt=receipt,
            verifier_key=verifier_key,
        ),
    )
    assert verified.exit_code == 0, verified.stdout
    assert f"Receipt: {receipt}" in verified.stdout.splitlines()
    assert f"Evidence: {evidence}" in verified.stdout.splitlines()
    independent = verify_signed_verification_receipt(
        receipt,
        evidence,
        policy_path=material["policy"],
        expected_artifact_digests={
            "baseline": input_anchors["baseline"],
            "subject": input_anchors["subject"],
        },
        expected_schedule_digest=input_anchors["dataset"],
        expected_runtime_digests=runtime_digests,
        expected_pack_signer_fingerprint=evidence_fingerprint,
        expected_verifier_identity="invarlock-verifier/fixture",
        expected_verifier_fingerprint=verifier_fingerprint,
    )
    assert independent.ok is True

    html_path = tmp_path / "comparison.report.html"
    rendered = runner.invoke(
        app, ["report", str(evidence), "--explain", "--html", str(html_path)]
    )
    assert rendered.exit_code == 0, rendered.stdout
    assert html_path.is_file()
    assert f"HTML {html_path}" in rendered.stdout.splitlines()
    assert "Policy satisfied" in rendered.stdout
    assert "subject-variance" in rendered.stdout
    assert "complete acceptance calculation" in " ".join(rendered.stdout.split())


@pytest.mark.parametrize("terminal_width", [40, 80, 120])
def test_failed_verdict_still_discloses_its_signed_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal_width: int
) -> None:
    monkeypatch.setattr(
        importlib.import_module("invarlock.cli.app"),
        "_console",
        lambda: Console(width=terminal_width, markup=False, highlight=False),
    )
    material = _materialize_request(tmp_path)
    evidence_key, evidence_fingerprint = _key(tmp_path / "evidence.pem")
    verifier_key, _verifier_fingerprint = _key(tmp_path / "verifier.pem")
    runner = CliRunner()
    evaluated = runner.invoke(
        app,
        ["evaluate", str(material["request"]), "--signing-key", str(evidence_key)],
    )
    assert evaluated.exit_code == 0, evaluated.stdout
    policy_path = material["policy"]
    assert isinstance(policy_path, Path)
    policy_path.write_bytes(
        canonical_json_bytes(
            {"resolved_policy": {"metrics": {"exact_match": {"delta_min_pp": 0.0}}}}
        )
    )
    runtimes = material["runtime_digests"]
    assert isinstance(runtimes, dict)
    receipt = tmp_path / "failed.verification.receipt.json"
    evidence = tmp_path / "artifacts/evidence"
    input_anchors = _input_anchors(evidence)

    result = runner.invoke(
        app,
        _verify_arguments(
            evidence,
            policy=policy_path,
            anchors=input_anchors,
            runtimes=runtimes,
            evidence_fingerprint=evidence_fingerprint,
            receipt=receipt,
            verifier_key=verifier_key,
        ),
    )

    assert result.exit_code != 0
    assert receipt.is_file()
    assert f"Receipt {receipt}" in result.stdout.splitlines()


@pytest.mark.parametrize("runtime_binding_matches", [True, False])
def test_run_executor_converges_through_the_same_host_verifier_and_publication(
    tmp_path: Path,
    runtime_binding_matches: bool,
) -> None:
    """Live side workers cannot bypass the import-grade host convergence path."""

    dataset_bytes = (
        b'{"id":"one","prompt":"Return A","expected":"A"}\n'
        b'{"id":"two","prompt":"Return B","expected":"B"}\n'
    )
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    dataset_path = inputs / "records.jsonl"
    dataset_path.write_bytes(dataset_bytes)
    dataset_request = LocalDatasetRequest(
        path=dataset_path,
        sha256=hashlib.sha256(dataset_bytes).hexdigest(),
        format="jsonl",
        name="host-convergence",
        split="validation",
        input_field="prompt",
        expected_output_field="expected",
        id_field="id",
    )
    schedule = prepare_local_evaluation_schedule_bytes(dataset_request, dataset_bytes)
    policy_path = inputs / "policy.json"
    policy_path.write_bytes(
        canonical_json_bytes(
            {"resolved_policy": {"metrics": {"exact_match": {"delta_min_pp": -100.0}}}}
        )
    )
    policy_digest = sha256_digest(policy_path.read_bytes())
    runtime_digests = {
        "baseline": "sha256:" + "1" * 64,
        "subject": "sha256:" + "2" * 64,
    }

    def records(outputs: tuple[str, str]) -> tuple[RuntimeScoringRecord, ...]:
        return tuple(
            RuntimeScoringRecord(
                record_id=scheduled.record_id,
                input_sha256=scheduled.input_sha256,
                status="ok",
                output_text=output,
                output_sha256=hashlib.sha256(output.encode()).hexdigest(),
            )
            for scheduled, output in zip(schedule.records, outputs, strict=True)
        )

    worker_root = tmp_path / "worker-output"
    worker_root.mkdir()
    checkpoint_digests: dict[str, str] = {}
    for role in ("baseline", "subject"):
        checkpoint = tmp_path / "models" / role
        checkpoint.mkdir(parents=True)
        checkpoint.joinpath("config.json").write_text(
            json.dumps({"model_type": "gpt2", "role": role}),
            encoding="utf-8",
        )
        checkpoint_digests[role] = checkpoint_tree_sha256(checkpoint).removeprefix(
            "sha256:"
        )
    baseline = _side_evidence(
        worker_root / "baseline",
        role="baseline",
        model_id="org/baseline",
        schedule=schedule,
        records=records(("A", "B")),
        runtime_digest=runtime_digests["baseline"],
        policy_digest=policy_digest,
        checkpoint_digest=checkpoint_digests["baseline"],
    )
    subject = _side_evidence(
        worker_root / "subject",
        role="subject",
        model_id="org/subject",
        schedule=schedule,
        records=records(("A", "wrong")),
        runtime_digest=runtime_digests["subject"],
        policy_digest=policy_digest,
        checkpoint_digest=checkpoint_digests["subject"],
    )

    def side(role: str) -> dict[str, object]:
        settings = _settings()
        settings["checkpoint_tree_sha256"] = checkpoint_digests[role]
        return {
            "artifact": {
                "path": f"models/{role}",
                "model_id": f"org/{role}",
                "locator": f"hf://org/{role}@{'b' * 40}",
            },
            "runtime": {"provider": "hf_transformers", "settings": settings},
        }

    request = {
        "format_version": "invarlock/evaluation-request-v1",
        "comparison": {
            "baseline": side("baseline"),
            "subject": side("subject"),
            "dataset": {
                "path": "inputs/records.jsonl",
                "sha256": dataset_request.sha256,
                "format": "jsonl",
                "name": dataset_request.name,
                "split": dataset_request.split,
                "input_field": dataset_request.input_field,
                "expected_output_field": dataset_request.expected_output_field,
                "id_field": dataset_request.id_field,
            },
            "policy": "inputs/policy.json",
            "task": "text_causal",
            "metric": "exact_match",
        },
        "execution": {"mode": "run"},
        "output": {"evidence": "artifacts/evidence"},
    }
    request_path = tmp_path / "run-request.yaml"
    request_path.write_text(yaml.safe_dump(request, sort_keys=False), encoding="utf-8")

    class Executor:
        def resolve(self, **kwargs):
            role = kwargs["role"]
            return CallerRuntimeResources(
                container_image_digest=expected_runtime_digests[role]
            ).resolve(**kwargs)

        def execute(self, _request, *, registry, schedule_bytes, policy_digest):
            del registry
            assert (tmp_path / "artifacts").is_dir()
            assert not (tmp_path / "artifacts/evidence").exists()
            assert schedule_bytes == canonical_runtime_behavioral_schedule_json(
                schedule
            )
            assert policy_digest == sha256_digest(policy_path.read_bytes())
            return EvaluationRunResult(
                baseline=load_runtime_side_evidence(baseline.directory),
                subject=load_runtime_side_evidence(subject.directory),
                baseline_runtime_digest=runtime_digests["baseline"],
                subject_runtime_digest=runtime_digests["subject"],
            )

    evidence_key, _fingerprint = _key(tmp_path / "evidence.pem")
    expected_runtime_digests = (
        runtime_digests
        if runtime_binding_matches
        else {
            "baseline": "sha256:" + "8" * 64,
            "subject": "sha256:" + "9" * 64,
        }
    )
    if not runtime_binding_matches:
        with pytest.raises(
            EvaluationTransactionError,
            match="validated runtime digest does not match preflight",
        ):
            evaluate_request_file(
                request_path,
                signing_key_path=evidence_key,
                runtime_executor=Executor(),  # type: ignore[arg-type]
                runtime_image_digests=expected_runtime_digests,
            )
        assert not (tmp_path / "artifacts/evidence").exists()
        return

    result = evaluate_request_file(
        request_path,
        signing_key_path=evidence_key,
        runtime_executor=Executor(),  # type: ignore[arg-type]
        runtime_image_digests=expected_runtime_digests,
    )

    assert result.evidence_path == (tmp_path / "artifacts/evidence").resolve()
    assert result.pack_manifest_digest == (
        "sha256:"
        + hashlib.sha256(
            result.evidence_path.joinpath("manifest.json").read_bytes()
        ).hexdigest()
    )
    assert (
        result.evidence_path / "providers/baseline/runtime-provider.receipt.json"
    ).is_file()
    assert (
        result.evidence_path / "providers/subject/runtime-provider.receipt.json"
    ).is_file()
    normalized = json.loads((result.evidence_path / "request.json").read_bytes())
    preparation = normalized["comparison"]["dataset"]
    assert preparation == {
        "format_version": "invarlock/local-jsonl-preparation-v1",
        "source_sha256": dataset_request.sha256,
        "source_format": "jsonl",
        "name": "host-convergence",
        "split": "validation",
        "input_field": "prompt",
        "expected_output_field": "expected",
        "id_field": "id",
        "content_role": None,
        "content_id_field": None,
        "content_sha256_field": None,
        "content_byte_length_field": None,
        "content_media_type_field": None,
        "limit": None,
        "selected_record_count": 2,
    }
    assert "path" not in preparation
    assert str(tmp_path) not in json.dumps(normalized)
