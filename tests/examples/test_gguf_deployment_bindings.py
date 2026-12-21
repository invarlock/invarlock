from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from examples.integrations import gguf_deployment as example
from examples.integrations import gguf_deployment_profiles as profiles


def _baseline_spec() -> dict[str, object]:
    profile = example.deployment_profile()
    return {
        "model_id": profile.source.repository,
        "settings": {
            "batch_size": 1,
            "checkpoint_tree_sha256": profile.source.checkpoint_tree_sha256,
            "context_length": profile.corpus.context_length,
            "immutable_revision": profile.source.revision,
            "max_output_tokens": 1,
            "offline": True,
            "seed": example._SEED,
            "timeout_seconds": example._BASELINE_TIMEOUT_SECONDS,
            "tokenizer_metadata_sha256": profile.source.tokenizer_contract_sha256,
        },
    }


def _subject_spec(subject: Path) -> dict[str, object]:
    digest = hashlib.sha256(subject.read_bytes()).hexdigest()
    return {
        "model_id": f"gguf-sha256-{digest}.gguf",
        "settings": {
            "artifact_byte_length": subject.stat().st_size,
            "artifact_sha256": digest,
            "backend_binary_sha256": "2" * 64,
            "backend_source_sha256": "3" * 64,
            "backend_version": "b10015 (12127def)",
            "batch_size": 1,
            "context_length": example.deployment_profile().corpus.context_length,
            "cpu_threads": example._SUBJECT_CPU_THREADS,
            "gguf_metadata_sha256": "4" * 64,
            "max_output_tokens": 1,
            "prompt_batch_size": example._SUBJECT_PROMPT_BATCH_SIZE,
            "prompt_microbatch_size": example._SUBJECT_PROMPT_MICROBATCH_SIZE,
            "seed": example._SEED,
            "tensor_inventory_sha256": "5" * 64,
            "timeout_seconds": example._SUBJECT_TIMEOUT_SECONDS,
            "tokenizer_metadata_sha256": "6" * 64,
        },
    }


def _transformation(
    profile: profiles.DeploymentProfile,
    subject: Path,
    baseline_image_id: str,
    subject_image_id: str,
) -> dict[str, object]:
    return example._transformation_document(
        profile=profile,
        conversion=example.ConversionResult(
            subject=subject,
            intermediate_sha256="1" * 64,
            intermediate_byte_length=18_407_320_864,
            subject_sha256=hashlib.sha256(subject.read_bytes()).hexdigest(),
            subject_byte_length=subject.stat().st_size,
        ),
        conversion_image_id=baseline_image_id,
        gguf_image_id=subject_image_id,
    )


@pytest.mark.parametrize(
    ("field", "replacement", "error"),
    (
        ("extra", 1, "document"),
        ("format", "v2", "document"),
        ("source.revision", "other", "source identity"),
        ("conversion", [], "conversion"),
        ("conversion.extra", 1, "conversion"),
        ("conversion.runtime_image_digest", "other", "conversion identity"),
        ("conversion.tool.source_tag", "other", "conversion identity"),
        ("conversion.output", None, "intermediate identity"),
        ("conversion.output.extra", 1, "intermediate identity"),
        ("conversion.output.filename", "other", "intermediate identity"),
        ("conversion.output.type", "FP16", "intermediate identity"),
        ("conversion.output.sha256", None, "intermediate identity"),
        ("conversion.output.sha256", "0" * 63, "intermediate identity"),
        ("conversion.output.sha256", "A" * 64, "intermediate identity"),
        ("conversion.output.byte_length", True, "intermediate identity"),
        ("conversion.output.byte_length", 1.5, "intermediate identity"),
        ("conversion.output.byte_length", 0, "intermediate identity"),
        ("quantization.runtime_image_digest", "other", "quantization identity"),
        ("quantization.type", "Q8_0", "quantization identity"),
        ("subject.byte_length", 1, "subject identity"),
    ),
)
def test_transformation_rejects_unbound_conversion_metadata(
    tmp_path: Path, field: str, replacement: object, error: str
) -> None:
    profile = example.deployment_profile()
    subject = tmp_path / profile.subject_name
    subject.write_bytes(b"GGUF-subject")
    baseline_image_id = "sha256:" + "a" * 64
    subject_image_id = "sha256:" + "b" * 64
    transformation = _transformation(
        profile, subject, baseline_image_id, subject_image_id
    )
    *parents, leaf = field.split(".")
    target = transformation
    for parent in parents:
        nested = target[parent]
        assert isinstance(nested, dict)
        target = nested
    target[leaf] = replacement

    with pytest.raises(RuntimeError, match=f"transformation {error} is invalid"):
        example._validate_transformation_binding(
            transformation,
            profile=profile,
            subject=subject,
            subject_sha256=hashlib.sha256(subject.read_bytes()).hexdigest(),
            baseline_image_id=baseline_image_id,
            subject_image_id=subject_image_id,
        )


def test_transaction_binds_cross_runtime_source_lineage_and_predeclared_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "transaction"
    runtime_root = root / "evaluation" / "runtime"
    source = runtime_root / "models" / "source"
    source.mkdir(parents=True)
    (source / "config.json").write_text("{}", encoding="utf-8")
    profile = example.deployment_profile()
    subject = runtime_root / "models" / profile.subject_name
    subject.write_bytes(b"GGUF-subject")
    baseline_image_id = "sha256:" + "c" * 64
    subject_image_id = "sha256:" + "d" * 64
    transformation = _transformation(
        profile, subject, baseline_image_id, subject_image_id
    )
    baseline_spec = _baseline_spec()
    subject_spec = _subject_spec(subject)
    monkeypatch.setattr(
        example,
        "_artifact_anchor",
        lambda provider, *_args, **_kwargs: (
            "sha256:" + ("a" if provider == "hf_transformers" else "b") * 64
        ),
    )

    paths, _pending = example._prepare_transaction(
        root,
        profile=profile,
        runtime_root=runtime_root,
        source_checkpoint=source,
        subject=subject,
        baseline_spec=baseline_spec,
        subject_spec=subject_spec,
        transformation=transformation,
        baseline_image_id=baseline_image_id,
        subject_image_id=subject_image_id,
    )

    request = yaml.safe_load(paths.request.read_text(encoding="utf-8"))
    comparison = request["comparison"]
    assert comparison["baseline"]["runtime"]["provider"] == "hf_transformers"
    assert comparison["subject"]["runtime"]["provider"] == "llama_cpp"
    assert comparison["baseline"]["artifact"]["locator"] == (
        "hf://Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    )
    assert comparison["subject"]["artifact"]["locator"].startswith(
        "derived://Qwen/Qwen3.5-9B@c2022362"
    )
    assert comparison["dataset"]["name"] == "TIGER-Lab/MMLU-Pro/qwen35-no-think"
    policy = json.loads(paths.independent_policy.read_text(encoding="utf-8"))
    assert policy["resolved_policy"]["metrics"]["exact_match"] == {
        "delta_min_pp": -2.0,
        "maximum_interval_width_pp": 10.0,
        "minimum_record_count": 400,
        "minimum_side_accuracy": 0.2,
    }
    observation = json.loads(
        (paths.evaluation / "inputs/subject-transformation.json").read_text(
            encoding="utf-8"
        )
    )
    assert observation == transformation
    assert request["observations"][0]["scope"] == "subject"


def test_deployment_defers_external_trust_until_the_request_is_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "transaction"
    runtime_root = root / "evaluation/runtime"
    source = runtime_root / "models/source"
    source.mkdir(parents=True)
    profile = example.deployment_profile()
    subject = runtime_root / "models" / profile.subject_name
    subject.write_bytes(b"GGUF-subject")
    baseline_image_id = "sha256:" + "a" * 64
    subject_image_id = "sha256:" + "b" * 64
    evidence_key = tmp_path / "evidence.pem"
    verifier_key = tmp_path / "verifier.pem"
    trust_root = tmp_path / "trust"
    signer = example._write_private_key(evidence_key)
    verifier = example._write_private_key(verifier_key)
    monkeypatch.setattr(
        example, "_artifact_anchor", lambda *_args: "sha256:" + "1" * 64
    )

    paths, pending = example._prepare_transaction(
        root,
        profile=profile,
        runtime_root=runtime_root,
        source_checkpoint=source,
        subject=subject,
        baseline_spec=_baseline_spec(),
        subject_spec=_subject_spec(subject),
        transformation=_transformation(
            profile, subject, baseline_image_id, subject_image_id
        ),
        baseline_image_id=baseline_image_id,
        subject_image_id=subject_image_id,
        evidence_signing_key=evidence_key,
        verifier_signing_key=verifier_key,
        trust_root=trust_root,
        ephemeral_trust_root=False,
    )

    assert not trust_root.exists()
    assert paths.evidence_key == evidence_key
    assert pending.evidence_fingerprint == signer
    assert pending.verifier_fingerprint == verifier
    assert pending.verifier_key_bytes == verifier_key.read_bytes()

    request_digest = "sha256:" + "9" * 64
    example._materialize_trust(
        paths, pending, request_digest, verifier_identity=example._VERIFIER_IDENTITY
    )
    trust = json.loads((trust_root / "trusted-inputs.json").read_bytes())
    assert trust["anchors"]["request_digest"] == request_digest
    assert trust["anchors"]["evidence_signer_fingerprint"] == signer
    assert (trust_root / "verifier.pem").read_bytes() == verifier_key.read_bytes()


def test_transaction_rejects_a_transformation_not_bound_to_the_current_subject(
    tmp_path: Path,
) -> None:
    profile = example.deployment_profile()
    runtime_root = tmp_path / "runtime"
    source = runtime_root / "models/source"
    source.mkdir(parents=True)
    subject = runtime_root / "models" / profile.subject_name
    subject.write_bytes(b"original-subject")
    baseline_image_id = "sha256:" + "a" * 64
    subject_image_id = "sha256:" + "b" * 64
    transformation = _transformation(
        profile, subject, baseline_image_id, subject_image_id
    )
    subject.write_bytes(b"replaced-subject")

    with pytest.raises(RuntimeError, match="transformation subject identity"):
        example._prepare_transaction(
            tmp_path / "transaction",
            profile=profile,
            runtime_root=runtime_root,
            source_checkpoint=source,
            subject=subject,
            baseline_spec=_baseline_spec(),
            subject_spec=_subject_spec(subject),
            transformation=transformation,
            baseline_image_id=baseline_image_id,
            subject_image_id=subject_image_id,
        )


def test_transaction_rejects_a_runtime_spec_not_bound_to_the_subject_bytes(
    tmp_path: Path,
) -> None:
    profile = example.deployment_profile()
    runtime_root = tmp_path / "runtime"
    source = runtime_root / "models/source"
    source.mkdir(parents=True)
    subject = runtime_root / "models" / profile.subject_name
    subject.write_bytes(b"GGUF-subject")
    baseline_image_id = "sha256:" + "a" * 64
    subject_image_id = "sha256:" + "b" * 64
    transformation = _transformation(
        profile, subject, baseline_image_id, subject_image_id
    )

    with pytest.raises(RuntimeError, match="subject runtime specification"):
        example._prepare_transaction(
            tmp_path / "transaction",
            profile=profile,
            runtime_root=runtime_root,
            source_checkpoint=source,
            subject=subject,
            baseline_spec=_baseline_spec(),
            subject_spec={
                **_subject_spec(subject),
                "model_id": "gguf-sha256-" + "0" * 64 + ".gguf",
            },
            transformation=transformation,
            baseline_image_id=baseline_image_id,
            subject_image_id=subject_image_id,
        )


@pytest.mark.parametrize(
    ("side", "setting", "replacement", "message"),
    (
        ("baseline", "seed", 7, "baseline runtime specification"),
        ("baseline", "offline", False, "baseline runtime specification"),
        ("subject", "context_length", 512, "subject runtime specification"),
        ("subject", "extra", 1, "subject runtime specification"),
        ("subject", "artifact_sha256", "0" * 64, "subject runtime specification"),
        ("subject", "artifact_byte_length", 0, "subject runtime specification"),
        ("subject", "batch_size", 2, "subject runtime specification"),
        ("subject", "cpu_threads", 1, "subject runtime specification"),
        ("subject", "max_output_tokens", 2, "subject runtime specification"),
        ("subject", "prompt_batch_size", 1, "subject runtime specification"),
        ("subject", "prompt_microbatch_size", 1, "subject runtime specification"),
        ("subject", "seed", 7, "subject runtime specification"),
        ("subject", "timeout_seconds", 30, "subject runtime specification"),
    ),
)
def test_transaction_rejects_execution_settings_outside_the_closed_profile(
    tmp_path: Path,
    side: str,
    setting: str,
    replacement: object,
    message: str,
) -> None:
    profile = example.deployment_profile()
    runtime_root = tmp_path / "runtime"
    source = runtime_root / "models/source"
    source.mkdir(parents=True)
    subject = runtime_root / "models" / profile.subject_name
    subject.write_bytes(b"GGUF-subject")
    baseline_image_id = "sha256:" + "a" * 64
    subject_image_id = "sha256:" + "b" * 64
    transformation = _transformation(
        profile, subject, baseline_image_id, subject_image_id
    )
    baseline_spec = _baseline_spec()
    subject_spec = _subject_spec(subject)
    selected = baseline_spec if side == "baseline" else subject_spec
    settings = selected["settings"]
    assert isinstance(settings, dict)
    settings[setting] = replacement

    with pytest.raises(RuntimeError, match=message):
        example._prepare_transaction(
            tmp_path / "transaction",
            profile=profile,
            runtime_root=runtime_root,
            source_checkpoint=source,
            subject=subject,
            baseline_spec=baseline_spec,
            subject_spec=subject_spec,
            transformation=transformation,
            baseline_image_id=baseline_image_id,
            subject_image_id=subject_image_id,
        )


def test_transaction_rejects_a_symlinked_subject_before_hashing(
    tmp_path: Path,
) -> None:
    profile = example.deployment_profile()
    runtime_root = tmp_path / "runtime"
    source = runtime_root / "models/source"
    source.mkdir(parents=True)
    target = tmp_path / "outside.gguf"
    target.write_bytes(b"outside-subject")
    subject = runtime_root / "models" / profile.subject_name
    subject.symlink_to(target)

    with pytest.raises(RuntimeError, match="Q5_K_M GGUF"):
        example._prepare_transaction(
            tmp_path / "transaction",
            profile=profile,
            runtime_root=runtime_root,
            source_checkpoint=source,
            subject=subject,
            baseline_spec={},
            subject_spec={},
            transformation={},
            baseline_image_id="sha256:" + "a" * 64,
            subject_image_id="sha256:" + "b" * 64,
        )
