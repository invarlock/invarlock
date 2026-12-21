from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from examples.integrations.evaluator_transaction.model_profiles import (
    ModelProfile,
    Snapshot,
)
from tests._support_evidence_pack_signing import (
    generate_signing_keypair,
    write_signing_key,
)
from tests.examples._support_evaluator_transaction import (
    evaluator_sample,
    records_bytes,
    transaction_module,
)


def test_evaluator_transaction_worker_and_cli_command_wrappers_are_bounded(
    tmp_path: Path,
) -> None:
    del tmp_path
    module = transaction_module()
    with pytest.raises(module.BridgeError, match="stdout limit exceeded"):
        module._run_local_cli([sys.executable, "-c", "print('x' * (5 * 1024 * 1024))"])
    module.WORKER_TIMEOUT_SECONDS = 1
    with pytest.raises(module.BridgeError, match="timed out"):
        module._run_local_cli([sys.executable, "-c", "import time; time.sleep(2)"])


def _prepare_quick_request(
    module: ModuleType, prepared: Path, image: str, models: ModelProfile
) -> bytes:
    quick = module.corpus_profile("quick")
    raw_dataset = records_bytes()
    assert module.digest(raw_dataset) == quick.dataset_sha256
    dataset_path = prepared / "evaluation/inputs/records.jsonl"
    dataset_path.parent.mkdir(parents=True)
    dataset_path.write_bytes(raw_dataset)
    policy = {
        "resolved_policy": {
            "metrics": {
                "exact_match": {
                    "delta_min_pp": -20.0,
                    "maximum_interval_width_pp": 20.0,
                    "minimum_record_count": 102,
                    "minimum_side_accuracy": quick.minimum_side_accuracy,
                }
            }
        }
    }
    policy_path = prepared / "evaluation/inputs/acceptance.json"
    policy_path.write_bytes(module.canonical_json_bytes(policy))
    (prepared / "evaluation/inputs/corpus-profile.json").write_bytes(
        module.canonical_json_bytes(module.corpus_provenance(quick))
    )
    artifacts = module.model_artifacts(models)
    comparisons = {}
    for role in ("baseline", "subject"):
        (prepared / f"evaluation/models/{role}").mkdir(parents=True)
        snapshot = models.snapshot(role)
        settings = {
            "batch_size": models.batch_size,
            "checkpoint_tree_sha256": snapshot.checkpoint_tree_sha256,
            "context_length": 64,
            "max_output_tokens": module.MAX_GENERATION_TOKENS,
            "offline": True,
            "seed": module.SEED,
            "timeout_seconds": module.PER_RECORD_TIMEOUT_SECONDS,
            "tokenizer_metadata_sha256": snapshot.tokenizer_contract_sha256,
        }
        comparisons[role] = {
            "artifact": artifacts[role],
            "runtime": {"provider": "hf_transformers", "settings": settings},
        }
    request = {
        "comparison": {
            **comparisons,
            "dataset": {
                "path": "inputs/records.jsonl",
                "sha256": quick.dataset_sha256,
                "format": "jsonl",
                "name": quick.dataset_name,
                "split": "validation",
                "input_field": "prompt",
                "expected_output_field": "expected",
                "id_field": "id",
            },
            "policy": "inputs/acceptance.json",
            "task": "text_causal",
            "metric": "exact_match",
        }
    }
    prepared_request = prepared / "evaluation/request.yaml"
    prepared_request.write_text(yaml.safe_dump(request), encoding="utf-8")
    (prepared / "runtime-image-id.txt").write_text(image + "\n", encoding="ascii")
    return raw_dataset


def _stub_inspect_worker(
    module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    models: ModelProfile,
    image: str,
    dataset: bytes,
) -> None:
    """Write both worker outputs from the same records staged for the request."""
    lock_digest = module.evaluator_lock_digest("inspect-ai")
    records = [json.loads(line) for line in dataset.splitlines()]

    def write_run(*, role: str, output: Path, **_kwargs: object) -> None:
        output.mkdir(parents=True)
        samples = [
            evaluator_sample(
                module,
                record_id=record["id"],
                prompt=record["prompt"],
                target=record["expected"],
            )
            for record in records
        ]
        sample_bytes = b"".join(module.canonical_json_bytes(item) for item in samples)
        (output / "samples.jsonl").write_bytes(sample_bytes)
        task = module.task_config("/records.jsonl", "inspect-ai")
        execution = module.execution_config("inspect-ai")
        manifest = {
            "format": "invarlock/evaluator-run-v1",
            "role": role,
            "evaluator": "inspect-ai",
            "evaluator_version": module.EVALUATORS["inspect-ai"]["version"],
            "task_config": task,
            "task_config_sha256": module.digest(module.canonical_json_bytes(task)),
            "execution_config": execution,
            "execution_config_sha256": module.digest(
                module.canonical_json_bytes(execution)
            ),
            "samples": "samples.jsonl",
            "samples_sha256": module.digest(sample_bytes),
            "model_tree_sha256": models.snapshot(role).checkpoint_tree_sha256,
            "dataset_sha256": module.corpus_profile("quick").dataset_sha256,
            "evaluator_lock_sha256": lock_digest,
            "runtime_image_digest": image,
            "record_count": 102,
            "stable_id_field": "record_id",
        }
        (output / "run-manifest.json").write_bytes(
            module.canonical_json_bytes(manifest)
        )

    monkeypatch.setattr(module, "_run_verified_worker", write_run)


def _stub_runtime_imports(
    module: ModuleType, monkeypatch: pytest.MonkeyPatch, models: ModelProfile
) -> None:
    def snapshot(path: Path) -> Snapshot:
        return models.snapshot("subject" if "subject" in str(path) else "baseline")

    monkeypatch.setattr(module, "_inspect_runtime_image", lambda *_a, **_k: None)
    monkeypatch.setattr(
        module,
        "checkpoint_tree_sha256",
        lambda path: snapshot(path).checkpoint_tree_sha256,
    )
    monkeypatch.setattr(
        module,
        "_run_local_cli",
        lambda _command, **_kwargs: "ok",
    )
    monkeypatch.setattr(
        module, "validate_completed_outputs", lambda *_args, **_kwargs: None
    )

    def write_side(directory, *, role, records, artifact_identity, **kwargs):
        assert directory.name == role
        assert len(records) == 102
        assert artifact_identity.artifact_identity_bytes.endswith(role.encode())
        return SimpleNamespace(provider_evidence=artifact_identity)

    monkeypatch.setattr(module.completion, "write_runtime_import_side", write_side)
    monkeypatch.setattr(
        module.completion, "write_runtime_import_paired_records", lambda *_a, **_k: None
    )

    transformers = types.ModuleType("transformers")
    monkeypatch.setattr(
        transformers,
        "AutoTokenizer",
        SimpleNamespace(
            from_pretrained=lambda path, **_kwargs: SimpleNamespace(
                digest=snapshot(path).tokenizer_contract_sha256
            )
        ),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(
        "invarlock.runtime_providers.hf_transformers.hf_tokenizer_contract_sha256",
        lambda tokenizer: tokenizer.digest,
    )

    class FakeProvider:
        def authenticate_artifact(self, _spec: object, checkpoint: Path) -> object:
            return SimpleNamespace(artifact_identity_bytes=str(checkpoint).encode())

        def capabilities(self) -> dict[str, object]:
            return {}

    monkeypatch.setattr(module, "HFTransformersProvider", FakeProvider)


def test_evaluator_transaction_complete_replays_and_authenticates_a_fully_stubbed_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = transaction_module()
    prepared = tmp_path / "prepared"
    image = "sha256:" + "1" * 64
    models = module.model_profile("quick")
    dataset = _prepare_quick_request(module, prepared, image, models)
    _stub_inspect_worker(module, monkeypatch, models, image, dataset)
    _stub_runtime_imports(module, monkeypatch, models)
    evidence_key = tmp_path / "evidence.pem"
    verifier_key = tmp_path / "verifier.pem"
    builder_key = tmp_path / "builder.pem"
    for path in (evidence_key, verifier_key, builder_key):
        write_signing_key(path)
    builder_private = serialization.load_pem_private_key(
        builder_key.read_bytes(), password=None
    )
    assert isinstance(builder_private, ed25519.Ed25519PrivateKey)
    builder_public = tmp_path / "builder-public.pem"
    builder_public.write_bytes(
        builder_private.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    attestation = tmp_path / "attestation.json"
    attestation.write_text("{}\n", encoding="utf-8")

    evidence, receipt, report = module.complete(
        tmp_path / "transaction",
        prepared,
        image,
        "inspect-ai",
        container_engine="docker",
        evidence_signing_key=evidence_key,
        verifier_signing_key=verifier_key,
        trust_root=tmp_path / "trust-root",
        source_commit="a" * 40,
        base_image_id="sha256:" + "2" * 64,
        build_attestation=attestation,
        builder_public_key=builder_public,
    )
    assert evidence == tmp_path / "transaction/evidence"
    assert receipt == tmp_path / "transaction/verifier/verification.receipt.json"
    assert report == tmp_path / "transaction/comparison-report.html"
    trust = json.loads((tmp_path / "trust-root/trusted-inputs.json").read_bytes())
    assert trust["verifier"]["identity"] == "invarlock-example/inspect-ai-verifier"
    assert (
        tmp_path / "trust-root/verifier.pem"
    ).read_bytes() == verifier_key.read_bytes()
    assert (
        trust["anchors"]["baseline_artifact_digest"]
        != trust["anchors"]["subject_artifact_digest"]
    )
    imported_request = yaml.safe_load((evidence.parent / "request.yaml").read_bytes())
    assert imported_request["observations"] == [
        {
            "id": "inspect-ai-provenance",
            "kind": "evaluator_provenance",
            "scope": "comparison",
            "path": "inputs/evaluator-provenance.json",
        }
    ]
    for role in ("baseline", "subject"):
        side = imported_request["comparison"][role]
        snapshot = models.snapshot(role)
        assert side["artifact"] == {
            "model_id": snapshot.repository,
            "locator": snapshot.locator,
        }
        assert (
            side["runtime"]["settings"]["checkpoint_tree_sha256"]
            == snapshot.checkpoint_tree_sha256
        )
        assert imported_request["execution"][role]["receipt"] == (
            f"imports/{role}/runtime-provider.receipt.json"
        )
    provenance = json.loads(
        (tmp_path / "transaction/inputs/evaluator-provenance.json").read_text(
            encoding="utf-8"
        )
    )
    assert all(
        "samples" not in run and len(run["sample_bindings"]) == 102
        for run in provenance["runs"].values()
    )


def test_completion_requires_distinct_evidence_and_verifier_signers() -> None:
    module = transaction_module()
    key = module.ed25519.Ed25519PrivateKey.generate()

    with pytest.raises(module.BridgeError, match="must be distinct"):
        module._require_distinct_signers(key, key)


def test_evaluator_transaction_boundary_helpers_reject_untrusted_files_and_identity_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = transaction_module()
    original_nofollow = module.os.O_NOFOLLOW
    regular = tmp_path / "regular"
    regular.write_bytes(b"payload")
    assert module._read_regular_file(regular, label="regular") == b"payload"

    with pytest.raises(module.BridgeError, match="regular file"):
        module._read_regular_file(tmp_path, label="directory")
    oversized = tmp_path / "oversized"
    oversized.write_bytes(b"12345")
    with pytest.raises(module.BridgeError, match="size limit"):
        module._read_regular_file(oversized, label="oversized", max_bytes=4)
    link = tmp_path / "link"
    link.symlink_to(regular)
    with pytest.raises(module.BridgeError, match="opened without following"):
        module._read_regular_file(link, label="link")
    monkeypatch.setattr(module.os, "O_NOFOLLOW", None)
    with pytest.raises(module.BridgeError, match="unavailable"):
        module._read_regular_file(regular, label="regular")
    monkeypatch.setattr(module.os, "O_NOFOLLOW", original_nofollow)

    monkeypatch.delenv("INVARLOCK_RUNTIME_IMAGE_ID", raising=False)
    with pytest.raises(module.BridgeError, match="runtime image digest"):
        module._runtime_image_from_environment()
    monkeypatch.setenv("INVARLOCK_EVALUATOR", "not-maintained")
    with pytest.raises(module.BridgeError, match="maintained"):
        module.evaluator_id()
    with pytest.raises(module.BridgeError, match="unsupported evaluator"):
        module.task_config("records.jsonl", "not-maintained")

    invalid_private = tmp_path / "invalid-private.pem"
    invalid_private.write_bytes(b"bad")
    with pytest.raises(module.BridgeError, match="private key"):
        module._external_ed25519_key(invalid_private, label="private")
    invalid_public = tmp_path / "invalid-public.pem"
    invalid_public.write_bytes(b"bad")
    with pytest.raises(module.BridgeError, match="public key"):
        module._external_ed25519_public_key(invalid_public, label="public")
    private_path = tmp_path / "private.pem"
    public_path = tmp_path / "public.pem"
    generate_signing_keypair(private_path, public_key_path=public_path)
    assert isinstance(
        module._external_ed25519_key(private_path, label="private"),
        ed25519.Ed25519PrivateKey,
    )
    assert isinstance(
        module._external_ed25519_public_key(public_path, label="public"),
        ed25519.Ed25519PublicKey,
    )


def test_evaluator_transaction_cli_preserves_symlink_for_nofollow_rejection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = transaction_module()
    real_key = tmp_path / "real-evidence.pem"
    write_signing_key(real_key)
    key_link = tmp_path / "evidence.pem"
    key_link.symlink_to(real_key)
    prepared = tmp_path / "prepared"
    prepared.mkdir()

    result = module.main(
        [
            "complete",
            "--workspace",
            str(tmp_path / "transaction"),
            "--prepared",
            str(prepared),
            "--runtime-image",
            "sha256:" + "a" * 64,
            "--evaluator",
            "inspect-ai",
            "--evidence-signing-key",
            str(key_link),
            "--verifier-signing-key",
            str(tmp_path / "verifier.pem"),
            "--trust-root",
            str(tmp_path / "trust"),
            "--builder-public-key",
            str(tmp_path / "builder.pem"),
            "--source-commit",
            "b" * 40,
            "--base-image-id",
            "sha256:" + "c" * 64,
            "--build-attestation",
            str(tmp_path / "build-attestation.json"),
        ]
    )

    assert result == 2
    assert (
        "evidence signing key is not an Ed25519 private key" in capsys.readouterr().err
    )


def test_evaluator_transaction_local_cli_and_worker_validation_errors_are_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = transaction_module()
    with pytest.raises(module.BridgeError, match="could not start"):
        module._run_local_cli([str(tmp_path / "does-not-exist")])
    with pytest.raises(module.BridgeError, match="failed"):
        module._run_local_cli(
            [sys.executable, "-c", "import sys; print('failed'); sys.exit(3)"]
        )

    monkeypatch.setenv("INVARLOCK_EVALUATOR", "inspect-ai")
    monkeypatch.setattr(module.importlib.metadata, "version", lambda _name: "wrong")
    with pytest.raises(module.BridgeError, match="must contain"):
        module.worker("baseline", tmp_path, tmp_path / "records", tmp_path / "output")
    monkeypatch.setattr(module.importlib.metadata, "version", lambda _name: "0.3.263")
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_ID", "latest")
    with pytest.raises(module.BridgeError, match="runtime image digest"):
        module.worker("baseline", tmp_path, tmp_path / "records", tmp_path / "output")


def test_evaluator_transaction_completion_output_and_path_guards(
    tmp_path: Path,
) -> None:
    module = transaction_module()
    root = tmp_path / "transaction"
    root.mkdir()
    attestation = tmp_path / "attestation.json"
    trust_root = tmp_path / "trust-root"
    key = tmp_path / "key.pem"
    module._validate_completion_paths(
        root,
        build_attestation=attestation,
        trust_root=trust_root,
        key_paths=((key, "signing key"),),
    )
    with pytest.raises(module.BridgeError, match="attestation.*outside"):
        module._validate_completion_paths(
            root,
            build_attestation=root / "attestation.json",
            trust_root=trust_root,
            key_paths=((key, "signing key"),),
        )
    trust_root.mkdir()
    with pytest.raises(module.BridgeError, match="trust root must be new"):
        module._validate_completion_paths(
            root,
            build_attestation=attestation,
            trust_root=trust_root,
            key_paths=((key, "signing key"),),
        )

    evidence = root / "evidence"
    evaluation = evidence / "reports/evaluation.report.json"
    evaluation.parent.mkdir(parents=True)
    receipt = root / "receipt.json"
    report = root / "report.html"

    def write_result(
        policy_verdict: str, *, ok: bool, verification_status: int
    ) -> None:
        evaluation.write_text(
            json.dumps({"verdict": policy_verdict, "metric": "exact_match"}),
            encoding="utf-8",
        )
        verdict = {
            "ok": ok,
            "integrity_ok": True,
            "policy_verdict": policy_verdict,
            "verification_status": verification_status,
        }
        receipt.write_text(
            json.dumps({"statement": {"verdict": verdict}}), encoding="utf-8"
        )

    write_result("pass", ok=True, verification_status=0)
    report.write_text("<html>", encoding="utf-8")
    module.validate_completed_outputs(evidence, receipt, report)

    write_result("fail", ok=False, verification_status=7)
    with pytest.raises(module.BridgeError, match="passing result"):
        module.validate_completed_outputs(evidence, receipt, report)
    module.validate_completed_outputs(
        evidence, receipt, report, require_policy_pass=False
    )
    rejected = json.loads(receipt.read_text(encoding="utf-8"))
    rejected["statement"]["verdict"]["verification_status"] = 0
    receipt.write_text(json.dumps(rejected), encoding="utf-8")
    with pytest.raises(module.BridgeError, match="coherent result"):
        module.validate_completed_outputs(
            evidence, receipt, report, require_policy_pass=False
        )
    rejected["statement"]["verdict"]["verification_status"] = 7
    receipt.write_text(json.dumps(rejected), encoding="utf-8")

    report.unlink()
    with pytest.raises(module.BridgeError, match="coherent result"):
        module.validate_completed_outputs(
            evidence, receipt, report, require_policy_pass=False
        )


def test_evaluator_transaction_main_dispatches_and_reports_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = transaction_module()
    args = [
        "worker",
        "--role",
        "baseline",
        "--model",
        str(tmp_path),
        "--dataset",
        str(tmp_path / "records.jsonl"),
        "--output",
        str(tmp_path / "output"),
    ]
    monkeypatch.setattr(module, "worker", lambda *_args: None)
    assert module.main(args) == 0
    monkeypatch.setattr(
        module, "worker", Mock(side_effect=module.BridgeError("bad worker"))
    )
    assert module.main(args) == 2
    assert "FAIL bad worker" in capsys.readouterr().err


def test_completion_cli_accepts_only_an_explicit_policy_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = transaction_module()

    def result(status: int) -> None:
        monkeypatch.setattr(
            module,
            "run_bounded_command",
            lambda *_args, **_kwargs: subprocess.CompletedProcess(
                ["verify"], status, "decision", "diagnostic"
            ),
        )

    result(7)
    with pytest.raises(module.BridgeError, match="diagnostic"):
        module._run_local_cli(["verify"])
    assert module._run_local_cli(["verify"], allow_policy_failure=True) == "decision"

    result(6)
    with pytest.raises(module.BridgeError, match="diagnostic"):
        module._run_local_cli(["verify"], allow_policy_failure=True)


def test_evaluator_transaction_worker_and_main_complete_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = transaction_module()
    monkeypatch.setenv("INVARLOCK_EVALUATOR", "inspect-ai")
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_ID", "sha256:" + "a" * 64)
    monkeypatch.setattr(
        module, "evaluator_lock_digest", lambda *_args, **_kwargs: "sha256:" + "b" * 64
    )
    monkeypatch.setattr(module.importlib.metadata, "version", lambda _name: "0.3.263")
    monkeypatch.setenv("INVARLOCK_EVALUATOR_LOCK_SHA256", "wrong")
    with pytest.raises(module.BridgeError, match="lock"):
        module.worker("baseline", tmp_path, tmp_path / "records", tmp_path / "output")

    inputs = {
        "image": "sha256:" + "a" * 64,
        "selected": "inspect-ai",
        "prepared": tmp_path,
        "output": tmp_path / "output",
        "lock_digest": "sha256:" + "b" * 64,
    }
    with pytest.raises(module.BridgeError, match="engine"):
        module._run_verified_worker(engine="runc", role="baseline", **inputs)
    with pytest.raises(module.BridgeError, match="role"):
        module._run_verified_worker(engine="docker", role="other", **inputs)
    with pytest.raises(module.BridgeError, match="missing or unsafe"):
        module._run_verified_worker(engine="docker", role="baseline", **inputs)

    completion_options: list[bool] = []

    def fake_complete(*_args: object, **kwargs: object) -> tuple[Path, Path, Path]:
        completion_options.append(bool(kwargs.get("allow_policy_fail")))
        return (
            tmp_path / "evidence",
            tmp_path / "receipt",
            tmp_path / "report",
        )

    monkeypatch.setattr(module, "complete", fake_complete)
    arguments = [
        "complete",
        "--workspace",
        str(tmp_path / "transaction"),
        "--prepared",
        str(tmp_path / "prepared"),
        "--runtime-image",
        "sha256:" + "a" * 64,
        "--evaluator",
        "inspect-ai",
        "--evidence-signing-key",
        str(tmp_path / "evidence.pem"),
        "--verifier-signing-key",
        str(tmp_path / "verifier.pem"),
        "--trust-root",
        str(tmp_path / "trust-root"),
        "--builder-public-key",
        str(tmp_path / "builder-public.pem"),
        "--source-commit",
        "c" * 40,
        "--base-image-id",
        "sha256:" + "b" * 64,
        "--build-attestation",
        str(tmp_path / "attestation.json"),
        "--allow-policy-fail",
    ]
    assert module.main(arguments) == 0
    assert completion_options == [True]
    assert "Evidence:" in capsys.readouterr().out


def test_evaluator_transaction_remaining_artifact_and_worker_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = transaction_module()
    private_path = tmp_path / "private.pem"
    public_path = tmp_path / "public.pem"
    generate_signing_keypair(private_path, public_key_path=public_path)
    with pytest.raises(module.BridgeError, match="private key"):
        module._external_ed25519_key(public_path, label="private")
    with pytest.raises(module.BridgeError, match="public key"):
        module._external_ed25519_public_key(private_path, label="public")

    real_fstat = module.os.fstat
    changed = tmp_path / "changed"
    changed.write_bytes(b"x")
    descriptor = module.os.open(changed, module.os.O_RDONLY)
    facts = module.os.fstat(descriptor)
    module.os.close(descriptor)
    calls = iter(
        [
            facts,
            SimpleNamespace(
                st_mode=facts.st_mode,
                st_ino=facts.st_ino,
                st_dev=facts.st_dev,
                st_size=facts.st_size,
                st_mtime_ns=facts.st_mtime_ns,
                st_ctime_ns=facts.st_ctime_ns + 1,
            ),
        ]
    )
    monkeypatch.setattr(module.os, "fstat", lambda _fd: next(calls))
    with pytest.raises(module.BridgeError, match="changed while"):
        module._read_regular_file(changed, label="changed")
    monkeypatch.setattr(module.os, "fstat", real_fstat)

    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(module.BridgeError, match="lacks the Hugging Face"):
        module.adapters._HfGreedyGenerator(tmp_path / "model")

    class ShortGenerator:
        def __init__(self, _path: Path) -> None:
            pass

        def generate(self, _prompts: list[str]) -> list[str]:
            return []

        def close(self) -> None:
            pass

    monkeypatch.setattr(module.adapters, "_HfGreedyGenerator", ShortGenerator)
    with pytest.raises(module.BridgeError, match="incomplete result"):
        module.adapters._generate(tmp_path / "model", records_bytes())

    with pytest.raises(module.BridgeError, match="inspected image"):
        module.complete(
            tmp_path / "transaction", tmp_path / "prepared", "latest", "inspect-ai"
        )
    with pytest.raises(module.BridgeError, match="caller-owned"):
        module.complete(
            tmp_path / "transaction-2",
            tmp_path / "prepared",
            "sha256:" + "a" * 64,
            "inspect-ai",
        )
    real_prepared = tmp_path / "real-prepared"
    real_prepared.mkdir()
    linked_prepared = tmp_path / "linked-prepared"
    linked_prepared.symlink_to(real_prepared, target_is_directory=True)
    with pytest.raises(module.BridgeError, match="prepared workspace"):
        module.complete(
            tmp_path / "transaction-3",
            linked_prepared,
            "sha256:" + "a" * 64,
            "inspect-ai",
            evidence_signing_key=tmp_path / "evidence.pem",
            verifier_signing_key=tmp_path / "verifier.pem",
            trust_root=tmp_path / "trust-root",
            source_commit="c" * 40,
            base_image_id="sha256:" + "b" * 64,
            build_attestation=tmp_path / "attestation.json",
            builder_public_key=tmp_path / "builder-public.pem",
        )

    prepared = tmp_path / "prepared-workers"
    (prepared / "evaluation/models/baseline").mkdir(parents=True)
    (prepared / "evaluation/inputs").mkdir(parents=True)
    dataset = prepared / "evaluation/inputs/records.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    worker_inputs = {
        "engine": "docker",
        "image": "sha256:" + "a" * 64,
        "selected": "inspect-ai",
        "role": "baseline",
        "prepared": prepared,
        "lock_digest": "sha256:" + "b" * 64,
    }
    with pytest.raises(module.BridgeError, match="must be new"):
        output = tmp_path / "existing-output"
        output.mkdir()
        module._run_verified_worker(output=output, **worker_inputs)

    class InvalidOutput:
        name = ".."
        parent = SimpleNamespace(mkdir=lambda **_kwargs: None)

        def exists(self) -> bool:
            return False

        def is_symlink(self) -> bool:
            return False

    with pytest.raises(module.BridgeError, match="output name"):
        module._run_verified_worker(output=InvalidOutput(), **worker_inputs)
