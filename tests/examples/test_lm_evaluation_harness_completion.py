from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from invarlock.core.checkpoint_identity import checkpoint_tree_sha256
from tests.examples._support_lm_evaluation_harness import (
    ROOT,
    harness_module,
    run_manifest,
    sample_digest,
)


def _complete_kwargs(tmp_path: Path) -> dict[str, object]:
    evidence_key = tmp_path / "evidence.pem"
    verifier_key = tmp_path / "verifier.pem"
    builder_key = tmp_path / "builder.pem"
    for path in (evidence_key, verifier_key, builder_key):
        key = ed25519.Ed25519PrivateKey.generate()
        path.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
    builder_public = tmp_path / "builder-public.pem"
    builder = serialization.load_pem_private_key(
        builder_key.read_bytes(), password=None
    )
    assert isinstance(builder, ed25519.Ed25519PrivateKey)
    builder_public.write_bytes(
        builder.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    attestation = tmp_path / "build-attestation.json"
    attestation.write_text("{}\n", encoding="utf-8")
    return {
        "container_engine": "docker",
        "evidence_signing_key": evidence_key,
        "verifier_signing_key": verifier_key,
        "trust_root": tmp_path / "trust-root",
        "source_commit": "c" * 40,
        "base_image_id": "sha256:" + "a" * 64,
        "build_attestation": attestation,
        "builder_public_key": builder_public,
    }


def _stub_completion_workers(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType, prepared: Path
) -> None:
    monkeypatch.setattr(module, "_inspect_runtime_image", lambda *_a, **_k: None)
    quick_models = module.model_profile("quick")
    relaxed_models = replace(
        quick_models,
        snapshots=tuple(
            replace(
                snapshot,
                checkpoint_tree_sha256=None,
                tokenizer_contract_sha256=None,
            )
            for snapshot in quick_models.snapshots
        ),
    )
    monkeypatch.setattr(module, "model_profile", lambda _key: relaxed_models)

    def copy_worker(*, role: str, output: Path, **_kwargs: object) -> None:
        shutil.copytree(prepared / "harness" / role, output)

    monkeypatch.setattr(module, "_run_verified_worker", copy_worker)


def _write_full_run(
    prepared: Path, module: ModuleType, role: str, records: list[dict[str, str]]
) -> None:
    run_dir = prepared / "harness" / role
    run_dir.mkdir(parents=True)
    samples = run_dir / "samples.jsonl"
    with samples.open("w", encoding="utf-8") as handle:
        for record in records:
            prompt = record["prompt"]
            target = record["expected"]
            response = target
            doc = {
                "expected": target,
                "id": record["id"],
                "prompt": prompt,
            }
            sample = {
                "doc_id": 0,
                "doc": doc,
                "target": target,
                "arguments": {
                    "gen_args_0": {
                        "arg_0": prompt,
                        "arg_1": module.task_config("/records.jsonl")[
                            "generation_kwargs"
                        ],
                    }
                },
                "resps": [[response]],
                "filtered_resps": [response],
                "filter": "none",
                "metrics": ["exact_match"],
                "doc_hash": sample_digest(
                    json.dumps(doc, indent=2, default=str, ensure_ascii=False).encode()
                ),
                "prompt_hash": sample_digest(prompt.encode()),
                "target_hash": sample_digest(target.encode()),
                "exact_match": 1.0,
            }
            handle.write(json.dumps(sample) + "\n")
    manifest = {
        **run_manifest(module, role, samples),
        "model_tree_sha256": module.checkpoint_tree_sha256(
            prepared / f"evaluation/models/{role}"
        ),
        "dataset_sha256": sample_digest(
            (prepared / "evaluation/inputs/records.jsonl").read_bytes()
        ),
        "runtime_image_digest": prepared.joinpath("runtime-image-id.txt")
        .read_text(encoding="ascii")
        .strip(),
        "record_count": len(records),
        "stable_id_field": "id",
    }
    (run_dir / "run-manifest.json").write_bytes(module.canonical_json_bytes(manifest))


def _prepare_test_transaction(
    prepared: Path, module: ModuleType, image: str
) -> list[dict[str, str]]:
    inputs = prepared / "evaluation/inputs"
    inputs.mkdir(parents=True)
    settings: dict[str, dict[str, object]] = {}
    for role in ("baseline", "subject"):
        checkpoint = prepared / f"evaluation/models/{role}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "config.json").write_text(
            '{"model_type":"gpt2"}\n', encoding="utf-8"
        )
        (checkpoint / "model.safetensors").write_bytes(role.encode("ascii"))
        (checkpoint / "tokenizer.json").write_text(
            '{"model":{"type":"WordLevel","vocab":{"[UNK]":0}}}\n',
            encoding="utf-8",
        )
        settings[role] = {
            "batch_size": module.HARNESS_BATCH_SIZE,
            "checkpoint_tree_sha256": checkpoint_tree_sha256(checkpoint),
            "context_length": 64,
            "max_output_tokens": module.MAX_GENERATION_TOKENS,
            "offline": True,
            "seed": 20_260_716,
            "timeout_seconds": 300,
            "tokenizer_metadata_sha256": "b" * 64,
        }
    records = json.loads(
        (ROOT / "examples/integrations/lm-evaluation-harness/records.json").read_text(
            encoding="utf-8"
        )
    )
    records_path = inputs / "records.jsonl"
    records_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    policy = {
        "resolved_policy": {
            "metrics": {
                "exact_match": {
                    "delta_min_pp": -20.0,
                    "maximum_interval_width_pp": 20.0,
                    "minimum_record_count": 102,
                    "minimum_side_accuracy": module.MINIMUM_SIDE_ACCURACY,
                }
            }
        }
    }
    (inputs / "acceptance.json").write_text(json.dumps(policy), encoding="utf-8")
    (inputs / "corpus-profile.json").write_text(
        json.dumps(module.corpus_provenance(module.corpus_profile("quick"))),
        encoding="utf-8",
    )

    def side(role: str) -> dict[str, object]:
        return {
            "artifact": module._model_artifacts(module.model_profile("quick"))[role],
            "runtime": {"provider": "hf_transformers", "settings": settings[role]},
        }

    request = {
        "format_version": "invarlock/evaluation-request-v1",
        "comparison": {
            "baseline": side("baseline"),
            "subject": side("subject"),
            "dataset": {
                "path": "inputs/records.jsonl",
                "sha256": hashlib.sha256(records_path.read_bytes()).hexdigest(),
                "format": "jsonl",
                "name": module.DATASET_NAME,
                "split": "validation",
                "input_field": "prompt",
                "expected_output_field": "expected",
                "id_field": "id",
            },
            "policy": "inputs/acceptance.json",
            "task": "text_causal",
            "metric": "exact_match",
        },
        "execution": {"mode": "run"},
        "output": {"evidence": "evidence"},
    }
    (prepared / "evaluation/request.yaml").write_text(
        yaml.safe_dump(request, sort_keys=False), encoding="utf-8"
    )
    (prepared / "runtime-image-id.txt").write_text(image + "\n", encoding="ascii")
    return records


def _prepare_paired_runs(
    prepared: Path, module: ModuleType, image: str
) -> list[dict[str, str]]:
    records = _prepare_test_transaction(prepared, module, image)
    for role in ("baseline", "subject"):
        _write_full_run(prepared, module, role, records)
    return records


def test_complete_requires_immutable_runtime_identity(tmp_path: Path) -> None:
    module = harness_module()

    with pytest.raises(module.BridgeError, match="immutable local sha256"):
        module.complete(tmp_path / "transaction", tmp_path / "prepared", "latest")


def test_complete_rejects_existing_workspace_and_mismatched_harness_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = harness_module()
    image = "sha256:" + ("d" * 64)
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(module.BridgeError, match="workspace must be new"):
        module.complete(existing, tmp_path / "prepared", image)
    real_prepared = tmp_path / "real-prepared"
    real_prepared.mkdir()
    linked_prepared = tmp_path / "linked-prepared"
    linked_prepared.symlink_to(real_prepared, target_is_directory=True)
    with pytest.raises(module.BridgeError, match="prepared workspace must be a real"):
        module.complete(
            tmp_path / "linked-transaction",
            linked_prepared,
            image,
            **_complete_kwargs(tmp_path),
        )
    _prepare_test_transaction(tmp_path / "prepared", module, image)

    monkeypatch.setattr(
        module,
        "load_run",
        lambda _path, role, _image, _profile: (
            {
                "execution_config_sha256": "shared-execution",
                "task_config_sha256": f"different-{role}",
            },
            tmp_path / f"{role}-samples.jsonl",
        ),
    )
    _stub_completion_workers(monkeypatch, module, tmp_path / "prepared")
    monkeypatch.setattr(module, "_run_verified_worker", lambda **_kwargs: None)
    kwargs = _complete_kwargs(tmp_path)
    with pytest.raises(module.BridgeError, match="different Harness configurations"):
        module.complete(
            tmp_path / "new-transaction", tmp_path / "prepared", image, **kwargs
        )


def test_bridge_main_dispatches_worker_complete_and_reports_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = harness_module()
    observed: list[str] = []
    monkeypatch.setattr(
        module,
        "worker",
        lambda *_args: observed.append("worker"),
    )
    assert (
        module.main(
            [
                "worker",
                "--role",
                "baseline",
                "--model",
                str(tmp_path / "model"),
                "--dataset",
                str(tmp_path / "records.jsonl"),
                "--output",
                str(tmp_path / "output"),
            ]
        )
        == 0
    )
    completed_paths: list[tuple[Path, Path, bool]] = []

    def fake_complete(
        root: Path, prepared: Path, *_args: object, **_kwargs: object
    ) -> tuple[Path, Path, Path]:
        completed_paths.append((root, prepared, bool(_kwargs.get("allow_policy_fail"))))
        return (
            tmp_path / "evidence",
            tmp_path / "receipt.json",
            tmp_path / "report.html",
        )

    monkeypatch.setattr(module, "complete", fake_complete)
    completion_keys = _complete_kwargs(tmp_path)
    assert (
        module.main(
            [
                "complete",
                "--workspace",
                str(tmp_path / "transaction"),
                "--prepared",
                str(tmp_path / "prepared"),
                "--runtime-image",
                "sha256:" + "a" * 64,
                "--evidence-signing-key",
                str(completion_keys["evidence_signing_key"]),
                "--verifier-signing-key",
                str(completion_keys["verifier_signing_key"]),
                "--trust-root",
                str(completion_keys["trust_root"]),
                "--builder-public-key",
                str(completion_keys["builder_public_key"]),
                "--source-commit",
                "c" * 40,
                "--base-image-id",
                "sha256:" + "b" * 64,
                "--build-attestation",
                str(completion_keys["build_attestation"]),
                "--allow-policy-fail",
            ]
        )
        == 0
    )
    assert observed == ["worker"]
    assert completed_paths == [
        (
            (tmp_path / "transaction").absolute(),
            (tmp_path / "prepared").absolute(),
            True,
        )
    ]
    assert "Evidence:" in capsys.readouterr().out

    monkeypatch.setattr(
        module,
        "worker",
        lambda *_args: (_ for _ in ()).throw(module.BridgeError("bad run")),
    )
    assert (
        module.main(
            [
                "worker",
                "--role",
                "subject",
                "--model",
                str(tmp_path / "model"),
                "--dataset",
                str(tmp_path / "records.jsonl"),
                "--output",
                str(tmp_path / "output"),
            ]
        )
        == 2
    )
    assert "FAIL bad run" in capsys.readouterr().err


def test_complete_replays_real_import_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = harness_module()

    def missing_distribution_version(package: str) -> str:
        raise module.importlib.metadata.PackageNotFoundError(package)

    monkeypatch.setattr(
        module.importlib.metadata,
        "version",
        missing_distribution_version,
    )
    prepared = tmp_path / "prepared"
    image = "sha256:" + ("d" * 64)
    _prepare_paired_runs(prepared, module, image)

    _stub_completion_workers(monkeypatch, module, prepared)
    monkeypatch.setattr(module, "_tokenizer_metadata_digest", lambda _path: "b" * 64)
    kwargs = _complete_kwargs(tmp_path)
    evidence, receipt, report = module.complete(
        tmp_path / "transaction", prepared, image, **kwargs
    )

    trust = json.loads((tmp_path / "trust-root/trusted-inputs.json").read_bytes())
    assert (
        trust["verifier"]["identity"]
        == "invarlock-example/lm-evaluation-harness-verifier"
    )
    assert (tmp_path / "trust-root/verifier.pem").read_bytes() == (
        tmp_path / "verifier.pem"
    ).read_bytes()
    assert evidence.is_dir()
    statement = json.loads(receipt.read_text(encoding="utf-8"))["statement"]
    assert statement["verdict"]["ok"] is True
    assert statement["verdict"]["policy_verdict"] == "pass"
    assert report.is_file()
    request = yaml.safe_load((evidence.parent / "request.yaml").read_bytes())
    assert request["observations"] == [
        {
            "id": "lm-evaluation-harness-provenance",
            "kind": "harness_provenance",
            "scope": "comparison",
            "path": "inputs/harness-provenance.json",
        }
    ]
    observation = json.loads(
        (evidence / "observations/lm-evaluation-harness-provenance.json").read_text(
            encoding="utf-8"
        )
    )
    provenance = observation["payload"]
    assert provenance["execution_config"] == module.execution_config()
    assert provenance["execution_config_sha256"] == module.digest(
        module.canonical_json_bytes(module.execution_config())
    )
    assert provenance["task_config"]["generation_kwargs"] == {
        "do_sample": False,
        "max_gen_toks": module.MAX_GENERATION_TOKENS,
        "until": ["\n"],
    }
    assert all(
        "samples" not in run and len(run["sample_bindings"]) == 102
        for run in provenance["runs"].values()
    )
    for role in ("baseline", "subject"):
        assert set(request["comparison"][role]["artifact"]) == {"model_id", "locator"}
        provider_receipt = json.loads(
            (evidence / f"providers/{role}/runtime-provider.receipt.json").read_text(
                encoding="utf-8"
            )
        )
        assert provider_receipt["execution_settings"] == {
            "allow_network": False,
            "batch_size": module.HARNESS_BATCH_SIZE,
            "context_length": 64,
            "max_output_tokens": module.MAX_GENERATION_TOKENS,
            "seed": module.HARNESS_SEED,
            "timeout_seconds": 300,
        }
        assert provider_receipt["device"]["device_kind"] == "cpu"
        assert provider_receipt["plugin"] == {
            "distribution": "invarlock",
            "distribution_version": module.INVARLOCK_VERSION,
            "name": "hf_transformers",
            "provider_abi": "1",
        }
        assert provider_receipt["backend"]["source_sha256"] == module.digest(
            module.canonical_json_bytes(provenance)
        )
        assert (
            provider_receipt["backend"]["build_sha256"]
            == provenance["task_config_sha256"]
        )


@pytest.mark.parametrize("tamper", ["dataset", "policy"])
def test_complete_rejects_tampered_prepared_acceptance_inputs(
    tmp_path: Path, tamper: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = harness_module()
    prepared = tmp_path / "prepared"
    image = "sha256:" + ("d" * 64)
    records = _prepare_paired_runs(prepared, module, image)
    records_path = prepared / "evaluation/inputs/records.jsonl"

    if tamper == "dataset":
        with records_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(records[0]) + "\n")
        error = "pinned evaluator corpus"
    else:
        policy_path = prepared / "evaluation/inputs/acceptance.json"
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        policy["resolved_policy"]["metrics"]["exact_match"]["delta_min_pp"] = -1.0
        policy_path.write_text(json.dumps(policy), encoding="utf-8")
        error = "policy is not the fixed"

    _stub_completion_workers(monkeypatch, module, prepared)
    with pytest.raises(module.BridgeError, match=error):
        module.complete(
            tmp_path / f"transaction-{tamper}",
            prepared,
            image,
            **_complete_kwargs(tmp_path),
        )


@pytest.mark.parametrize(
    "tamper",
    ["checkpoint", "policy-pointer", "dataset-name", "artifact-path", "timeout"],
)
def test_complete_rejects_changed_prepared_identity(
    tmp_path: Path, tamper: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = harness_module()
    prepared = tmp_path / "prepared"
    image = "sha256:" + ("d" * 64)
    _prepare_paired_runs(prepared, module, image)

    if tamper == "checkpoint":
        checkpoint = prepared / "evaluation/models/subject/config.json"
        checkpoint.write_text(checkpoint.read_text() + "\n", encoding="utf-8")
        error = "checkpoint.*does not match"
    else:
        request_path = prepared / "evaluation/request.yaml"
        request = yaml.safe_load(request_path.read_text(encoding="utf-8"))
        if tamper == "policy-pointer":
            request["comparison"]["policy"] = "inputs/other.json"
            error = "policy path"
        elif tamper == "dataset-name":
            request["comparison"]["dataset"]["name"] = "other"
            error = "dataset descriptor"
        elif tamper == "artifact-path":
            request["comparison"]["subject"]["artifact"]["path"] = "../other"
            error = "subject is not the canonical pinned"
        else:
            request["comparison"]["baseline"]["runtime"]["settings"][
                "timeout_seconds"
            ] = 1
            error = "runtime settings"
        request_path.write_text(yaml.safe_dump(request), encoding="utf-8")

    _stub_completion_workers(monkeypatch, module, prepared)
    monkeypatch.setattr(module, "_tokenizer_metadata_digest", lambda _path: "b" * 64)
    with pytest.raises((module.BridgeError, ValueError), match=error):
        module.complete(
            tmp_path / f"transaction-{tamper}",
            prepared,
            image,
            **_complete_kwargs(tmp_path),
        )


def test_harness_accepts_only_an_explicit_policy_rejection_status() -> None:
    module = harness_module()

    assert module._transaction_command_succeeded(0, allow_policy_failure=False)
    assert not module._transaction_command_succeeded(7, allow_policy_failure=False)
    assert module._transaction_command_succeeded(7, allow_policy_failure=True)
    assert not module._transaction_command_succeeded(6, allow_policy_failure=True)


def test_completed_outputs_require_passing_report_and_receipt(tmp_path: Path) -> None:
    module = harness_module()
    evidence = tmp_path / "evidence"
    reports = evidence / "reports"
    reports.mkdir(parents=True)
    receipt = tmp_path / "receipt.json"
    rendered = tmp_path / "report.html"
    rendered.write_text("<html></html>", encoding="utf-8")
    (reports / "evaluation.report.json").write_text(
        json.dumps(
            {
                "baseline": {"mean_score": 0.8},
                "comparison": {"value": 10.0},
                "metric": "exact_match",
                "subject": {"mean_score": 0.9},
                "verdict": "pass",
            }
        ),
        encoding="utf-8",
    )
    receipt.write_text(
        json.dumps(
            {
                "signature": {},
                "statement": {
                    "verdict": {
                        "integrity_ok": True,
                        "ok": True,
                        "policy_verdict": "pass",
                        "verification_status": 0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    module.validate_completed_outputs(evidence, receipt, rendered)

    value = json.loads(receipt.read_text(encoding="utf-8"))
    evaluation = json.loads(
        (reports / "evaluation.report.json").read_text(encoding="utf-8")
    )
    evaluation["verdict"] = "fail"
    (reports / "evaluation.report.json").write_text(
        json.dumps(evaluation), encoding="utf-8"
    )
    value["statement"]["verdict"]["ok"] = False
    value["statement"]["verdict"]["policy_verdict"] = "fail"
    value["statement"]["verdict"]["verification_status"] = 7
    receipt.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(module.BridgeError, match="did not verify a passing"):
        module.validate_completed_outputs(evidence, receipt, rendered)
    module.validate_completed_outputs(
        evidence, receipt, rendered, require_policy_pass=False
    )
    value["statement"]["verdict"]["verification_status"] = 0
    receipt.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(module.BridgeError, match="coherent result"):
        module.validate_completed_outputs(
            evidence, receipt, rendered, require_policy_pass=False
        )

    evaluation["verdict"] = "pass"
    (reports / "evaluation.report.json").write_text(
        json.dumps(evaluation), encoding="utf-8"
    )
    value["statement"]["verdict"]["ok"] = True
    value["statement"]["verdict"]["policy_verdict"] = "pass"
    value["statement"]["verdict"]["verification_status"] = 0
    receipt.write_text(json.dumps(value), encoding="utf-8")
    evaluation["baseline"]["mean_score"] = 0.19
    (reports / "evaluation.report.json").write_text(
        json.dumps(evaluation), encoding="utf-8"
    )
    module.validate_completed_outputs(evidence, receipt, rendered)

    evaluation["baseline"]["mean_score"] = 0.8
    evaluation["comparison"]["value"] = True
    (reports / "evaluation.report.json").write_text(
        json.dumps(evaluation), encoding="utf-8"
    )
    with pytest.raises(module.BridgeError, match="coherent result"):
        module.validate_completed_outputs(evidence, receipt, rendered)

    receipt.unlink()
    with pytest.raises(module.BridgeError, match="missing verified outputs"):
        module.validate_completed_outputs(evidence, receipt, rendered)


def test_completed_outputs_reject_non_object_json(tmp_path: Path) -> None:
    module = harness_module()
    evidence = tmp_path / "evidence"
    reports = evidence / "reports"
    reports.mkdir(parents=True)
    (reports / "evaluation.report.json").write_text("[]", encoding="utf-8")
    receipt = tmp_path / "receipt.json"
    receipt.write_text("{}", encoding="utf-8")
    rendered = tmp_path / "report.html"
    rendered.write_text("<html></html>", encoding="utf-8")

    with pytest.raises(module.BridgeError, match="returned invalid outputs"):
        module.validate_completed_outputs(evidence, receipt, rendered)
