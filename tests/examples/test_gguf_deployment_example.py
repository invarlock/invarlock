from __future__ import annotations

import hashlib
import io
import json
import stat
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from examples.integrations import gguf_deployment as example
from examples.integrations import gguf_deployment_profiles as profiles
from examples.integrations.evaluator_transaction.model_profiles import SnapshotFile
from examples.integrations.gguf_llama_cpp import PendingTrust


def _completed(
    command: list[str], stdout: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")


def _pending_trust() -> PendingTrust:
    return PendingTrust(
        anchors={"schedule_digest": "sha256:" + "2" * 64},
        policy_bytes=b"{}\n",
        external=False,
        trust_root=None,
        verifier_key_bytes=None,
        evidence_fingerprint="sha256:" + "3" * 64,
        verifier_fingerprint="sha256:" + "4" * 64,
    )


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


def test_make_target_installs_the_hf_runtime_from_the_core_project() -> None:
    makefile = (Path(__file__).resolve().parents[2] / "Makefile").read_text(
        encoding="utf-8"
    )
    target = makefile.split("example-gguf-deployment:", 1)[1].split("\n\n", 1)[0]

    assert "--group hf" in target
    assert "--locked" in target
    assert "examples.integrations.gguf_deployment" in target


def test_requested_workspace_is_owner_only_before_any_model_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "retained"
    observed: list[int] = []

    def stop(_key: str) -> example.DeploymentProfile:
        observed.append(stat.S_IMODE(workspace.stat().st_mode))
        raise RuntimeError("stop after workspace check")

    monkeypatch.setattr(example, "deployment_profile", stop)

    assert (
        example.main(
            [
                "--workspace",
                str(workspace),
                "--ephemeral-trust-root",
            ]
        )
        == 2
    )
    assert observed == [0o700]


def test_existing_external_trust_root_fails_before_model_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "retained"
    trust_root = tmp_path / "existing-trust"
    trust_root.mkdir()
    observed: list[str] = []

    def stop(key: str) -> example.DeploymentProfile:
        observed.append(key)
        raise RuntimeError("model work must not start")

    monkeypatch.setattr(example, "deployment_profile", stop)

    assert (
        example.main(
            [
                "--workspace",
                str(workspace),
                "--evidence-signing-key",
                str(tmp_path / "evidence.pem"),
                "--verifier-signing-key",
                str(tmp_path / "verifier.pem"),
                "--trust-root",
                str(trust_root),
            ]
        )
        == 2
    )
    assert observed == []
    assert (workspace / "transaction").is_dir()


def test_invalid_external_key_fails_before_model_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "retained"
    evidence_key = tmp_path / "evidence.pem"
    evidence_key.write_text("not a private key", encoding="utf-8")
    verifier_key = tmp_path / "verifier.pem"
    example._write_private_key(verifier_key)
    observed: list[str] = []

    def stop(key: str) -> example.DeploymentProfile:
        observed.append(key)
        raise RuntimeError("model work must not start")

    monkeypatch.setattr(example, "deployment_profile", stop)

    assert (
        example.main(
            [
                "--workspace",
                str(workspace),
                "--evidence-signing-key",
                str(evidence_key),
                "--verifier-signing-key",
                str(verifier_key),
                "--trust-root",
                str(tmp_path / "new-trust"),
            ]
        )
        == 2
    )
    assert observed == []
    assert (workspace / "transaction").is_dir()


def test_duplicate_external_keys_fail_before_model_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "retained"
    signing_key = tmp_path / "signing.pem"
    example._write_private_key(signing_key)
    observed: list[str] = []

    def stop(key: str) -> example.DeploymentProfile:
        observed.append(key)
        raise RuntimeError("model work must not start")

    monkeypatch.setattr(example, "deployment_profile", stop)

    assert (
        example.main(
            [
                "--workspace",
                str(workspace),
                "--evidence-signing-key",
                str(signing_key),
                "--verifier-signing-key",
                str(signing_key),
                "--trust-root",
                str(tmp_path / "new-trust"),
            ]
        )
        == 2
    )
    assert observed == []
    assert (workspace / "transaction").is_dir()


def test_main_forwards_the_selected_independent_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: list[str] = []

    def stop(key: str) -> example.DeploymentProfile:
        observed.append(key)
        raise RuntimeError("stop after profile selection")

    monkeypatch.setattr(example, "deployment_profile", stop)

    assert (
        example.main(
            [
                "--profile",
                "ministral3-8b",
                "--workspace",
                str(tmp_path / "canary"),
                "--ephemeral-trust-root",
            ]
        )
        == 2
    )
    assert observed == ["ministral3-8b"]


def test_profile_uses_one_pinned_post_trained_9b_source_and_flagship_corpus() -> None:
    profile = example.deployment_profile()

    assert profile.source.repository == "Qwen/Qwen3.5-9B"
    assert profile.source.revision == "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    assert profile.source.checkpoint_tree_sha256 == (
        "sha256:a73abe2d4664cef43cf774e975ad86f614faf57a7e9e63ae660e42e4245bcbf7"
    )
    assert profile.corpus.key == "flagship"
    assert profile.corpus.record_count == 400
    assert profile.quantization == "Q5_K_M"
    assert profile.baseline_device == "cuda"
    assert profile.subject_device == "cpu"


def test_independent_canary_pins_ministral3_without_expanding_the_matrix() -> None:
    profile = example.deployment_profile("ministral3-8b")
    records = example.deployment_records(profile)

    assert profile.source.repository == ("mistralai/Ministral-3-8B-Instruct-2512-BF16")
    assert profile.source.revision == "f6fae9795746f63c9be8344932f01275f3c63734"
    assert profile.source.model_type == "mistral3"
    assert profile.source.checkpoint_tree_sha256 == (
        "sha256:6cbddcebc289550569cc3f6a93676a8f4f605d8574b8aec8448d61594a283996"
    )
    assert profile.source.tokenizer_contract_sha256 == (
        "b9e3906504b6235b5c289fe9d3f7a86512f968dfe300771ec660080924615dbc"
    )
    assert profile.corpus.key == "independent-canary"
    assert profile.corpus.record_count == 400
    assert profile.corpus.dataset_sha256 == (
        "c3d83209d6f36023f0a5aef5ee9be895891cc66ecc1b7196e83227558a38fade"
    )
    assert len(records) == 400
    assert all(
        record["prompt"].startswith("[SYSTEM_PROMPT]")
        and record["prompt"].endswith("[/INST]")
        and not record["prompt"].startswith("<s>")
        for record in records
    )
    assert "ministral3-8b" in example.deployment_profile_keys()


def test_qwen38_profile_pins_official_27b_and_reuses_frozen_rendering() -> None:
    profile = example.deployment_profile("qwen38-27b")
    records = example.deployment_records(profile)

    assert profile.source.repository == "Qwen/Qwen3.8-27B"
    assert profile.source.revision == "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    assert profile.source.model_type == "qwen3_5"
    assert profile.source.checkpoint_tree_sha256 == (
        "sha256:2556be511aff126ec5cb1c0d1be9776cc958bc312e859705cb7e2f6d1eb97e7a"
    )
    assert profile.source.tokenizer_contract_sha256 == (
        "3b6e697fdb642963dd8dd07ffe7e5e60b4e3710b252d0a5511488adb8cc8e0ea"
    )
    assert len(profile.source.files) == 25
    assert sum(item.byte_length for item in profile.source.files) == 55_586_035_522
    assert (
        len(
            [
                item
                for item in profile.source.files
                if item.name.endswith(".safetensors")
            ]
        )
        == 18
    )
    assert {item.name for item in profile.source.files} >= {
        "chat_template.jinja",
        "config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
    }
    assert profile.corpus.key == "qwen38-27b"
    assert profile.corpus.dataset_name == "TIGER-Lab/MMLU-Pro/qwen38-no-think"
    assert profile.corpus.dataset_sha256 == (
        example.deployment_profile().corpus.dataset_sha256
    )
    assert profile.corpus.record_count == 400
    assert records == example.deployment_records(example.deployment_profile())
    assert example.deployment_profile_keys() == (
        "qwen35-9b",
        "qwen38-27b",
        "ministral3-8b",
    )


def test_deployment_profile_rejects_an_unregistered_model_family() -> None:
    with pytest.raises(ValueError, match="unknown GGUF deployment profile"):
        example.deployment_profile("unregistered")


def test_deployment_profile_rejects_drift_in_a_registered_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid = profiles.deployment_profile("ministral3-8b")
    monkeypatch.setattr(
        profiles,
        "_ministral3_profile",
        lambda: replace(valid, quantization="Q4_K_M"),
    )

    with pytest.raises(RuntimeError, match="profile invariants"):
        profiles.deployment_profile("ministral3-8b")


def test_deployment_records_reject_an_unregistered_profile() -> None:
    profile = replace(profiles.deployment_profile(), key="unregistered")

    with pytest.raises(ValueError, match="deployment record profile"):
        profiles.deployment_records(profile)


def test_baseline_spec_uses_the_shared_tokenizer_loader_and_closed_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = example.deployment_profile("ministral3-8b")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    observed: list[Path] = []

    class Tokenizer:
        def __call__(
            self, text: str, *, add_special_tokens: bool
        ) -> dict[str, list[int]]:
            if add_special_tokens:
                assert text == "[INST]question[/INST]"
                return {"input_ids": [1, 2, 3]}
            assert text == "A"
            return {"input_ids": [4]}

    def load_tokenizer(_loader: object, path: Path) -> Tokenizer:
        observed.append(path)
        return Tokenizer()

    monkeypatch.setattr(example, "load_hf_text_tokenizer", load_tokenizer)
    monkeypatch.setattr(
        example,
        "hf_tokenizer_contract_sha256",
        lambda _tokenizer: profile.source.tokenizer_contract_sha256,
    )
    monkeypatch.setattr(
        example,
        "checkpoint_tree_sha256",
        lambda _path: profile.source.checkpoint_tree_sha256,
    )
    monkeypatch.setattr(
        example,
        "deployment_records",
        lambda _profile: [
            {
                "id": "record-1",
                "prompt": "[INST]question[/INST]",
                "expected": "A",
            }
        ],
    )

    spec = example._baseline_spec(checkpoint, profile)

    assert observed == [checkpoint]
    assert spec["model_id"] == profile.source.repository
    assert spec["settings"] == {
        "batch_size": 1,
        "checkpoint_tree_sha256": profile.source.checkpoint_tree_sha256,
        "context_length": profile.corpus.context_length,
        "immutable_revision": profile.source.revision,
        "max_output_tokens": 1,
        "offline": True,
        "seed": example._SEED,
        "timeout_seconds": example._BASELINE_TIMEOUT_SECONDS,
        "tokenizer_metadata_sha256": profile.source.tokenizer_contract_sha256,
    }


def _conversion_commands(
    tmp_path: Path, profile: profiles.DeploymentProfile, image: str
) -> tuple[list[str], list[str]]:
    source = tmp_path / "source-model"
    source.mkdir()
    archive = tmp_path / "llama.cpp.tar.gz"
    archive.write_bytes(b"source")
    output = tmp_path / "output"
    output.mkdir()

    conversion = example._conversion_command(
        profile,
        "docker",
        image,
        source_checkpoint=source,
        source_archive=archive,
        output_root=output,
    )
    intermediate = output / profile.intermediate_name
    quantization = example._quantization_command(
        profile,
        "docker",
        image,
        intermediate=intermediate,
        output_root=output,
    )
    return conversion, quantization


def test_conversion_and_quantization_commands_are_immutable_and_networkless(
    tmp_path: Path,
) -> None:
    profile = example.deployment_profile()
    image = "sha256:" + "a" * 64
    conversion, quantization = _conversion_commands(tmp_path, profile, image)
    assert conversion[:3] == ["docker", "run", "--rm"]
    assert conversion[conversion.index("--network") + 1] == "none"
    assert "--read-only" in conversion
    assert conversion[conversion.index("--entrypoint") + 1] == "python"
    assert image in conversion
    assert "convert_hf_to_gguf.py" in conversion[-1]
    assert "--outtype" in conversion[-1]
    assert "bf16" in conversion[-1]

    assert quantization[quantization.index("--network") + 1] == "none"
    assert quantization[quantization.index("--entrypoint") + 1] == (
        "/opt/llama.cpp/llama-quantize"
    )
    assert quantization[-1] == "Q5_K_M"
    assert "--allow-requantize" not in quantization


def test_independent_profile_controls_both_conversion_output_names(
    tmp_path: Path,
) -> None:
    profile = example.deployment_profile("ministral3-8b")
    conversion, quantization = _conversion_commands(
        tmp_path, profile, "sha256:" + "a" * 64
    )

    assert f"/output/{profile.intermediate_name}" in conversion[-1]
    assert quantization[-2] == f"/output/{profile.subject_name}"
    assert "Qwen" not in conversion[-1]
    assert all("Qwen" not in argument for argument in quantization)


def test_conversion_rejects_missing_or_unchanged_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = example.deployment_profile()
    source = tmp_path / "source"
    source.mkdir()
    archive = tmp_path / "llama.cpp.tar.gz"
    archive.write_bytes(b"archive")
    monkeypatch.setattr(
        example, "_LLAMA_SOURCE_SHA256", example.hashlib.sha256(b"archive").hexdigest()
    )
    output = tmp_path / "output"
    output.mkdir()
    commands: list[list[str]] = []

    def missing(
        command: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return _completed(command)

    monkeypatch.setattr(example.launch, "_run", missing)
    with pytest.raises(RuntimeError, match="BF16 GGUF"):
        example._convert_and_quantize(
            tmp_path,
            profile=profile,
            source_checkpoint=source,
            source_archive=archive,
            output_root=output,
            container_engine="docker",
            conversion_image_id="sha256:" + "a" * 64,
            gguf_image_id="sha256:" + "b" * 64,
        )
    assert len(commands) == 1

    def unchanged(
        command: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if len(commands) == 1:
            (output / profile.intermediate_name).write_bytes(b"same")
        else:
            (output / profile.subject_name).write_bytes(b"same")
        return _completed(command)

    commands.clear()
    monkeypatch.setattr(example.launch, "_run", unchanged)
    with pytest.raises(RuntimeError, match="distinct GGUF"):
        example._convert_and_quantize(
            tmp_path,
            profile=profile,
            source_checkpoint=source,
            source_archive=archive,
            output_root=output,
            container_engine="docker",
            conversion_image_id="sha256:" + "a" * 64,
            gguf_image_id="sha256:" + "b" * 64,
        )
    assert not (output / profile.intermediate_name).exists()


def test_checkpoint_staging_removes_a_tree_that_fails_final_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = b'{"model_type":"qwen3_5"}'
    snapshot = replace(
        example.deployment_profile().source,
        files=(
            SnapshotFile(
                name="config.json",
                byte_length=len(config),
                sha256=hashlib.sha256(config).hexdigest(),
            ),
        ),
        checkpoint_tree_sha256="sha256:" + "0" * 64,
    )
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(
        example.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: io.BytesIO(config),
    )

    with pytest.raises(RuntimeError, match="tree is not pinned"):
        example._stage_source_checkpoint(models, snapshot)

    assert not (models / "source").exists()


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


def test_execute_selects_independent_images_and_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = example._paths(tmp_path / "transaction")
    paths.trusted_inputs.parent.mkdir(parents=True, exist_ok=True)
    paths.trusted_inputs.write_text('{"anchors":{}}\n', encoding="utf-8")
    report = paths.evidence / "reports/evaluation.report.json"
    report.parent.mkdir(parents=True)
    report.write_text(
        json.dumps(
            {
                "baseline": {"mean_score": 0.5},
                "comparison": {"value": -1.0},
                "metric": "exact_match",
                "subject": {"mean_score": 0.49},
                "verdict": "pass",
            }
        ),
        encoding="utf-8",
    )
    commands: list[list[str]] = []

    def run(
        command: list[str],
        *,
        cwd: Path,
        capture_output: bool = False,
        environment: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if "--preflight" in command:
            return _completed(
                command, json.dumps({"request_digest": "sha256:" + "9" * 64})
            )
        if "verify" in command:
            paths.receipt.parent.mkdir(parents=True, exist_ok=True)
            paths.receipt.write_text(
                json.dumps(
                    {
                        "statement": {
                            "verdict": {
                                "integrity_ok": True,
                                "ok": True,
                                "policy_verdict": "pass",
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
        if "report" in command:
            paths.html_report.write_text("<html></html>", encoding="utf-8")
        return _completed(command)

    monkeypatch.setattr(example.launch, "_run", run)
    example._execute(
        tmp_path,
        paths,
        profile=example.deployment_profile(),
        runtime_root=tmp_path / "runtime",
        container_engine="docker",
        baseline_image_id="sha256:" + "a" * 64,
        subject_image_id="sha256:" + "b" * 64,
        pending_trust=_pending_trust(),
    )

    evaluate = commands[0]
    assert evaluate[evaluate.index("--baseline-runtime-image") + 1] == (
        "sha256:" + "a" * 64
    )
    assert evaluate[evaluate.index("--subject-runtime-image") + 1] == (
        "sha256:" + "b" * 64
    )
    assert evaluate[evaluate.index("--baseline-runtime-device") + 1] == "cuda"
    assert evaluate[evaluate.index("--subject-runtime-device") + 1] == "cpu"
    assert evaluate[evaluate.index("--runtime-cpus") + 1] == example._WORKER_CPUS


def test_execute_can_retain_an_independently_verified_policy_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = example._paths(tmp_path / "transaction")
    paths.trusted_inputs.parent.mkdir(parents=True, exist_ok=True)
    paths.trusted_inputs.write_text('{"anchors":{}}\n', encoding="utf-8")
    report = paths.evidence / "reports/evaluation.report.json"
    report.parent.mkdir(parents=True)
    report.write_text(
        json.dumps(
            {
                "baseline": {"mean_score": 0.5},
                "comparison": {"value": -3.0},
                "metric": "exact_match",
                "subject": {"mean_score": 0.47},
                "verdict": "fail",
            }
        ),
        encoding="utf-8",
    )

    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if "--preflight" in command:
            return _completed(
                command, json.dumps({"request_digest": "sha256:" + "9" * 64})
            )
        if "report" in command:
            paths.html_report.write_text("<html></html>", encoding="utf-8")
        return _completed(command)

    def verify(
        command: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        paths.receipt.parent.mkdir(parents=True, exist_ok=True)
        paths.receipt.write_text(
            json.dumps(
                {
                    "statement": {
                        "verdict": {
                            "integrity_ok": True,
                            "ok": False,
                            "policy_verdict": "fail",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(
            command,
            int(example.EvidencePackStatus.REPORTS),
            stdout="",
            stderr="",
        )

    monkeypatch.setattr(example.launch, "_run", run)
    monkeypatch.setattr(example, "run_bounded_command", verify)

    example._execute(
        tmp_path,
        paths,
        profile=example.deployment_profile(),
        runtime_root=tmp_path / "runtime",
        container_engine="docker",
        baseline_image_id="sha256:" + "a" * 64,
        subject_image_id="sha256:" + "b" * 64,
        pending_trust=_pending_trust(),
        allow_policy_fail=True,
    )
