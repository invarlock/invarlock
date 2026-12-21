from __future__ import annotations

import builtins
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from examples.integrations import compact_model_profile, hf_vision_text, trust_material
from examples.integrations import run as integration
from tests._support_compact_model import install_tiny_compact_profile

ZERO_DIGEST = "sha256:" + ("0" * 64)


@pytest.fixture(autouse=True)
def tiny_compact_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep focused tests offline while production uses the pinned checkpoint."""

    install_tiny_compact_profile(integration, monkeypatch)


def test_hf_preparation_creates_closed_distinct_transaction(tmp_path: Path) -> None:
    paths, anchors = integration._prepare_workspace(
        tmp_path / "hf",
        integration="hf-transformers",
        runtime_image_digest=ZERO_DIGEST,
    )

    request = yaml.safe_load(paths.request.read_text(encoding="utf-8"))
    records = (
        (paths.evaluation / "inputs/records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert len(records) == 50
    parsed_records = [json.loads(record) for record in records]
    assert len({record["prompt"] for record in parsed_records}) == 50
    assert {record["expected"] for record in parsed_records} == {" target"}
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        paths.evaluation / "models/baseline", local_files_only=True
    )
    for record in parsed_records:
        prompt_ids = tokenizer(record["prompt"], add_special_tokens=True).input_ids
        target_ids = tokenizer(record["expected"], add_special_tokens=False).input_ids
        decoded_prompt = tokenizer.decode(
            prompt_ids,
            clean_up_tokenization_spaces=False,
            skip_special_tokens=False,
        )
        decoded_continuation = tokenizer.decode(
            prompt_ids + target_ids,
            clean_up_tokenization_spaces=False,
            skip_special_tokens=False,
        )
        assert decoded_continuation == decoded_prompt + record["expected"]
    assert request["comparison"]["dataset"]["name"] == "hf-transformers-smoke"
    assert request["comparison"]["baseline"]["runtime"]["provider"] == "hf_transformers"
    assert request["comparison"]["subject"]["runtime"]["provider"] == "hf_transformers"
    baseline_locator = request["comparison"]["baseline"]["artifact"]["locator"]
    subject_locator = request["comparison"]["subject"]["artifact"]["locator"]
    assert baseline_locator.startswith(
        f"hf://{compact_model_profile.MODEL_ID}@{compact_model_profile.MODEL_REVISION}#"
    )
    assert subject_locator.startswith(
        "generated://invarlock-example/hf-transformers-subject@sha256:"
    )
    summary = json.loads(
        (paths.evaluation / "inputs/subject-transformation.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["source_model_id"] == compact_model_profile.MODEL_ID
    assert summary["source_model_revision"] == compact_model_profile.MODEL_REVISION
    assert summary["method"] == "causal-output-row-fit"
    assert anchors["baseline_artifact_digest"] != anchors["subject_artifact_digest"]
    assert anchors["baseline_runtime_digest"] == ZERO_DIGEST
    assert paths.evidence_key.stat().st_mode & 0o777 == 0o600
    assert paths.verifier_key.stat().st_mode & 0o777 == 0o600
    for checkpoint in ("baseline", "subject"):
        model_root = paths.evaluation / "models" / checkpoint
        assert model_root.stat().st_mode & 0o005 == 0o005
        assert all(
            path.stat().st_mode & (0o005 if path.is_dir() else 0o004)
            for path in model_root.rglob("*")
        )


def test_hf_preparation_uses_caller_owned_external_trust_material(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence_key = tmp_path / "evidence.pem"
    verifier_key = tmp_path / "verifier.pem"
    integration._write_private_key(evidence_key)
    integration._write_private_key(verifier_key)
    trust_root = tmp_path / "trust" / "hf"
    trust_root.parent.mkdir()

    paths, _anchors = integration._prepare_workspace(
        tmp_path / "external",
        integration="hf-transformers",
        runtime_image_digest=ZERO_DIGEST,
        evidence_signing_key=evidence_key,
        verifier_signing_key=verifier_key,
        trust_root=trust_root,
        ephemeral_trust_root=False,
    )

    assert paths.evidence_key == evidence_key.resolve()
    assert paths.verifier_key == trust_root / "verifier.pem"
    assert paths.trusted_inputs == trust_root / "trusted-inputs.json"
    assert paths.independent_policy == trust_root / "policy/acceptance.json"
    assert not (paths.root / "keys").exists()
    assert not (paths.root / "verifier").exists()
    assert json.loads(paths.independent_policy.read_text()) == json.loads(
        (paths.evaluation / "inputs/acceptance.json").read_text()
    )

    with pytest.raises(ValueError, match="trust root must be new"):
        integration._prepare_workspace(
            tmp_path / "existing-trust-rejected",
            integration="hf-transformers",
            runtime_image_digest=ZERO_DIGEST,
            evidence_signing_key=evidence_key,
            verifier_signing_key=verifier_key,
            trust_root=trust_root,
            ephemeral_trust_root=False,
        )

    monkeypatch.setattr(
        integration,
        "create_trust_material",
        lambda **_kwargs: SimpleNamespace(
            trusted_inputs=tmp_path / "unexpected-trusted-inputs.json"
        ),
    )
    mismatched_trust_root = tmp_path / "trust" / "mismatched"
    with pytest.raises(ValueError, match="unexpected root"):
        integration._prepare_workspace(
            tmp_path / "mismatched-trust-material",
            integration="hf-transformers",
            runtime_image_digest=ZERO_DIGEST,
            evidence_signing_key=evidence_key,
            verifier_signing_key=verifier_key,
            trust_root=mismatched_trust_root,
            ephemeral_trust_root=False,
        )
    assert not (tmp_path / "mismatched-trust-material").exists()


@pytest.mark.parametrize("vision", [False, True], ids=["compact", "vision"])
def test_workspace_authenticates_the_supplied_key_path_before_model_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vision: bool
) -> None:
    # A key at the expanded display path cannot authorize a different input path.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    trust_material.write_ephemeral_key(tmp_path / "evidence.pem")
    trust_material.write_ephemeral_key(tmp_path / "verifier.pem")

    def unexpected(*_args, **_kwargs):
        pytest.fail("model work started before key authentication")

    monkeypatch.setattr(integration, "_create_checkpoints", unexpected)
    monkeypatch.setattr(hf_vision_text, "download_models", unexpected)
    options = {
        "runtime_image_digest": ZERO_DIGEST,
        "evidence_signing_key": Path("~/evidence.pem"),
        "verifier_signing_key": Path("verifier.pem"),
        "trust_root": Path("trust"),
        "ephemeral_trust_root": False,
    }
    with pytest.raises(ValueError, match="evidence signing key"):
        if vision:
            hf_vision_text.prepare_workspace(
                Path("work"), materialize_models=True, **options
            )
        else:
            integration._prepare_workspace(
                Path("work"), integration="hf-transformers", **options
            )
    assert not (tmp_path / "work").exists()
    assert not (tmp_path / "trust").exists()


def test_vision_preparation_cleans_up_when_external_trust_resolves_elsewhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "vision"
    evidence = tmp_path / "evidence.pem"
    verifier = tmp_path / "verifier.pem"
    trust_material.write_ephemeral_key(evidence)
    trust_material.write_ephemeral_key(verifier)
    keys = (evidence.read_bytes(), verifier.read_bytes())
    monkeypatch.setattr(
        hf_vision_text,
        "create_trust_material",
        lambda **_kwargs: SimpleNamespace(trusted_inputs=tmp_path / "unexpected.json"),
    )

    with pytest.raises(ValueError, match="unexpected root"):
        hf_vision_text.prepare_workspace(
            root,
            runtime_image_digest=ZERO_DIGEST,
            materialize_models=False,
            evidence_signing_key=evidence,
            verifier_signing_key=verifier,
            trust_root=tmp_path / "trust",
            ephemeral_trust_root=False,
        )

    assert not root.exists()
    assert (evidence.read_bytes(), verifier.read_bytes()) == keys


def test_external_trust_material_rejects_intermediate_symlink_aliases(
    tmp_path: Path,
) -> None:
    transaction = tmp_path / "transaction"
    transaction.mkdir()
    inside = transaction / "inside"
    inside.mkdir()
    key_inside = inside / "key.pem"
    integration._write_private_key(key_inside)
    key_alias = tmp_path / "key-alias"
    key_alias.symlink_to(inside, target_is_directory=True)

    with pytest.raises(ValueError, match="Ed25519 private key"):
        trust_material.load_external_key(
            key_alias / key_inside.name,
            transaction_root=transaction,
            label="evidence signing key",
        )

    trust_alias = tmp_path / "trust-alias"
    trust_alias.symlink_to(inside, target_is_directory=True)
    with pytest.raises(ValueError, match="without symlinks"):
        trust_material.create_trust_material(
            transaction_root=transaction,
            evidence_key=tmp_path / "evidence.pem",
            verifier_key_bytes=b"verifier",
            evidence_fingerprint="evidence",
            verifier_fingerprint="verifier",
            trust_root=trust_alias / "profile",
            policy_bytes=b"{}\n",
            verifier_identity="test/verifier",
            anchors={},
        )
    assert not (inside / "profile").exists()


def test_hf_preparation_can_author_an_exact_match_transaction(tmp_path: Path) -> None:
    paths, _anchors = integration._prepare_workspace(
        tmp_path / "hf-exact-match",
        integration="hf-transformers",
        runtime_image_digest=ZERO_DIGEST,
        metric="exact_match",
    )

    request = yaml.safe_load(paths.request.read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in (paths.evaluation / "inputs/records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    policy = json.loads(
        (paths.evaluation / "inputs/acceptance.json").read_text(encoding="utf-8")
    )
    assert {record["expected"] for record in records} == {"target"}
    from transformers import AutoModelForCausalLM, AutoTokenizer

    generated_outputs: dict[str, set[str]] = {}
    for role in ("baseline", "subject"):
        checkpoint = paths.evaluation / "models" / role
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True)
        encoded = tokenizer(
            [record["prompt"] for record in records],
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        )
        generated = model.generate(
            **encoded,
            do_sample=False,
            max_new_tokens=1,
            pad_token_id=tokenizer.pad_token_id,
        )
        generated_outputs[role] = set(
            tokenizer.batch_decode(
                generated[:, -1:],
                clean_up_tokenization_spaces=False,
                skip_special_tokens=True,
            )
        )
    assert generated_outputs["baseline"] != {"target"}
    assert generated_outputs["subject"] == {"target"}
    assert request["comparison"]["metric"] == "exact_match"
    assert policy == {
        "resolved_policy": {
            "metrics": {
                "exact_match": {
                    "delta_min_pp": 0.0,
                    "maximum_interval_width_pp": 20.0,
                    "minimum_record_count": 50,
                }
            }
        }
    }


def test_peft_preparation_trains_serializes_reloads_and_merges(tmp_path: Path) -> None:
    paths, anchors = integration._prepare_workspace(
        tmp_path / "peft",
        integration="peft-lora",
        runtime_image_digest=ZERO_DIGEST,
    )

    summary = json.loads(
        (paths.evaluation / "inputs/subject-transformation.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["library"] == "peft"
    assert summary["library_version"] == "0.20.0"
    assert summary["source_model_id"] == compact_model_profile.MODEL_ID
    assert summary["source_model_revision"] == compact_model_profile.MODEL_REVISION
    assert summary["target_modules"] == ["q_proj", "v_proj"]
    assert summary["training_record_count"] == 50
    assert summary["training_steps"] == 12
    assert summary["final_loss"] < summary["initial_loss"]
    assert (paths.root / "upstream/peft-adapter/adapter_model.safetensors").is_file()
    request = yaml.safe_load(paths.request.read_text(encoding="utf-8"))
    assert request["observations"] == [
        {
            "id": "peft-lora-subject-transformation",
            "kind": "artifact_transformation",
            "scope": "subject",
            "path": "inputs/subject-transformation.json",
        }
    ]
    assert anchors["baseline_artifact_digest"] != anchors["subject_artifact_digest"]


def test_torchao_preparation_quantizes_and_materializes_subject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny_loader = compact_model_profile.load_model_and_tokenizer

    def load_bfloat16_model(
        *, torch: object, transformers: object
    ) -> tuple[object, object]:
        model, tokenizer = tiny_loader(torch=torch, transformers=transformers)
        return model.to(dtype=torch.bfloat16), tokenizer  # type: ignore[attr-defined]

    monkeypatch.setattr(
        compact_model_profile, "load_model_and_tokenizer", load_bfloat16_model
    )
    paths, anchors = integration._prepare_workspace(
        tmp_path / "torchao",
        integration="torchao-int8",
        runtime_image_digest=ZERO_DIGEST,
    )

    summary = json.loads(
        (paths.evaluation / "inputs/subject-transformation.json").read_text(
            encoding="utf-8"
        )
    )
    policy = json.loads(
        (paths.evaluation / "inputs/acceptance.json").read_text(encoding="utf-8")
    )
    assert summary["library"] == "torchao"
    assert summary["library_version"] == "0.18.0"
    assert summary["source_model_id"] == compact_model_profile.MODEL_ID
    assert summary["source_model_revision"] == compact_model_profile.MODEL_REVISION
    assert summary["quantization"] == {
        "configuration": "Int8WeightOnlyConfig(version=2)",
        "excluded_modules": ["lm_head"],
        "materialization": "dequantize-dense-state-v1",
        "selected_module_type": "torch.nn.Linear",
    }
    assert len(summary["quantized_tensors"]) >= 7
    assert "lm_head.weight" not in summary["quantized_tensors"]
    assert summary["quantized_tensor_count"] == len(summary["quantized_tensors"])
    import torch as pytorch
    from transformers import AutoModelForCausalLM

    persisted = AutoModelForCausalLM.from_pretrained(
        paths.evaluation / "models/subject", local_files_only=True
    ).state_dict()
    commitment = hashlib.sha256()
    for name in summary["quantized_tensors"]:
        tensor = persisted[name].contiguous()
        descriptor = integration.canonical_json_bytes(
            {
                "dtype": str(tensor.dtype),
                "name": name,
                "shape": list(tensor.shape),
            }
        )
        payload = tensor.view(pytorch.uint8).numpy().tobytes(order="C")
        commitment.update(len(descriptor).to_bytes(8, "big"))
        commitment.update(descriptor)
        commitment.update(len(payload).to_bytes(8, "big"))
        commitment.update(payload)
    assert summary["dequantized_tensor_state_sha256"] == (
        "sha256:" + commitment.hexdigest()
    )
    assert summary["dequantized_tensor_state_loaded_exact"] is True
    assert summary["dequantized_tensor_state_save_reload_exact"] is True
    observation = summary["live_kernel_observation"]
    assert observation["authority"] == "observation"
    assert observation["device"] == "cpu"
    assert observation["record_count"] == 50
    assert 0 <= observation["top1_agreement_count"] <= 50
    assert math.isfinite(observation["max_abs_next_token_logit_delta"])
    assert math.isfinite(observation["mean_abs_next_token_logit_delta"])
    assert (
        observation["max_abs_next_token_logit_delta"]
        >= (observation["mean_abs_next_token_logit_delta"])
    )
    assert observation["mean_abs_next_token_logit_delta"] >= 0.0
    request = yaml.safe_load(paths.request.read_text(encoding="utf-8"))
    assert request["observations"][0]["id"] == ("torchao-int8-subject-transformation")
    assert (
        policy["resolved_policy"]["metrics"]["normalized_nll_per_utf8_byte"][
            "ratio_max"
        ]
        == 1.01
    )
    assert anchors["baseline_artifact_digest"] != anchors["subject_artifact_digest"]


def test_torchao_preparation_rejects_nonfinite_materialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny_loader = compact_model_profile.load_model_and_tokenizer

    def load_nonfinite_model(
        *, torch: object, transformers: object
    ) -> tuple[object, object]:
        model, tokenizer = tiny_loader(torch=torch, transformers=transformers)
        with torch.no_grad():  # type: ignore[attr-defined]
            model.model.embed_tokens.weight[0, 0] = float("nan")
        return model, tokenizer

    monkeypatch.setattr(
        compact_model_profile, "load_model_and_tokenizer", load_nonfinite_model
    )
    with pytest.raises(RuntimeError, match="produced a non-finite tensor"):
        integration._prepare_workspace(
            tmp_path / "torchao-nonfinite",
            integration="torchao-int8",
            runtime_image_digest=ZERO_DIGEST,
        )


def _stub_checkpoint_digests(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    tokenizer_digests = iter(
        ("tokenizer-a", "tokenizer-b" if case == "tokenizer" else "tokenizer-a")
    )
    monkeypatch.setattr(
        compact_model_profile,
        "save_checkpoint",
        lambda *_args: next(tokenizer_digests),
    )
    checkpoint_digests = iter(
        ("checkpoint-a", "checkpoint-a" if case == "identical" else "checkpoint-b")
    )
    monkeypatch.setattr(
        integration,
        "checkpoint_tree_sha256",
        lambda *_args: next(checkpoint_digests),
    )


def _peft_training_losses(case: str) -> list[object]:
    """Supply the initial evaluation, twelve optimizer steps and final evaluation."""
    import torch

    if case == "initial":
        return [None]
    initial = torch.tensor(1.0, requires_grad=True)
    if case == "step":
        return [initial, None]
    steps = [torch.tensor(0.5, requires_grad=True) for _ in range(12)]
    final = (
        None
        if case == "final"
        else torch.tensor(1.0 if case == "no-improvement" else 0.25, requires_grad=True)
    )
    return [initial, *steps, final]


@pytest.mark.parametrize(
    ("case", "message"),
    (
        ("tokenizer", "baseline and subject tokenizers do not match"),
        ("identical", "subject is identical to its baseline"),
    ),
)
def test_hf_checkpoint_authoring_rejects_identity_inconsistencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    message: str,
) -> None:
    paths = integration._paths(tmp_path / case)
    monkeypatch.setattr(
        compact_model_profile,
        "load_model_and_tokenizer",
        lambda **_kwargs: (object(), object()),
    )
    _stub_checkpoint_digests(monkeypatch, case)
    monkeypatch.setattr(
        integration,
        "_target_row_derivative",
        lambda *_args, **_kwargs: (7, 1.0),
    )

    with pytest.raises(RuntimeError, match=message):
        integration._create_hf_checkpoints(paths, expected_output=" target")


@pytest.mark.parametrize(
    ("case", "message"),
    (
        ("no-trainable", "did not expose trainable"),
        ("initial", "non-finite initial loss"),
        ("step", "non-finite loss"),
        ("final", "non-finite final loss"),
        ("no-improvement", "did not improve"),
        ("tokenizer", "baseline and subject tokenizers do not match"),
        ("identical", "subject is identical to its baseline"),
    ),
)
def test_peft_checkpoint_authoring_rejects_training_and_identity_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    message: str,
) -> None:
    import peft
    import torch
    import transformers

    parameter = torch.nn.Parameter(torch.ones(1))

    class BaselineModel:
        def parameters(self):
            return iter((parameter,))

        def to(self, _device: object) -> BaselineModel:
            return self

    class TrainingModel(BaselineModel):
        def __init__(self) -> None:
            self._losses = iter(_peft_training_losses(case))
            self.peft_config = {"default": SimpleNamespace(base_model_name_or_path="")}

        def parameters(self):
            if case == "no-trainable":
                return iter(())
            return super().parameters()

        def train(self) -> TrainingModel:
            return self

        def eval(self) -> TrainingModel:
            return self

        def __call__(self, **_kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(loss=next(self._losses))

        def save_pretrained(self, path: Path, **_kwargs: object) -> None:
            path.mkdir(parents=True)

    class ReloadedModel:
        def merge_and_unload(self) -> BaselineModel:
            return BaselineModel()

    class TransferValue:
        def to(self, _device: object) -> TransferValue:
            return self

    class Optimizer:
        def zero_grad(self, **_kwargs: object) -> None:
            return None

        def step(self) -> None:
            return None

    training_model = TrainingModel()
    monkeypatch.setattr(
        compact_model_profile,
        "load_model_and_tokenizer",
        lambda **_kwargs: (BaselineModel(), object()),
    )
    _stub_checkpoint_digests(monkeypatch, case)
    monkeypatch.setattr(
        integration,
        "_continuation_training_batch",
        lambda *_args, **_kwargs: {"input_ids": TransferValue()},
    )
    monkeypatch.setattr(
        peft, "get_peft_model", lambda *_args, **_kwargs: training_model
    )
    monkeypatch.setattr(
        peft.PeftModel,
        "from_pretrained",
        lambda *_args, **_kwargs: ReloadedModel(),
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        lambda *_args, **_kwargs: BaselineModel(),
    )
    monkeypatch.setattr(torch.optim, "AdamW", lambda *_args, **_kwargs: Optimizer())
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *_args: None)
    cleared: list[bool] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: case == "tokenizer")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.append(True))

    with pytest.raises(RuntimeError, match=message):
        integration._create_peft_checkpoints(integration._paths(tmp_path / case))
    if case == "tokenizer":
        assert cleared == [True]


@pytest.mark.parametrize(
    ("case", "message"),
    (
        ("tied-projection", "quantized the tied output projection"),
        ("no-quantized", "did not create any quantized tensors"),
        ("incomplete", "state is incomplete"),
        ("mismatch", "does not preserve TorchAO materialization"),
    ),
)
def test_torchao_checkpoint_authoring_rejects_invalid_materialization_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    message: str,
) -> None:
    import torchao.quantization
    import transformers

    if case == "no-quantized":
        monkeypatch.setattr(
            torchao.quantization,
            "quantize_",
            lambda *_args, **_kwargs: None,
        )
    elif case == "tied-projection":
        quantize = torchao.quantization.quantize_

        def quantize_projection(model, config, *, filter_fn):
            assert not filter_fn(model.lm_head, "lm_head")
            quantize(model, config, filter_fn=lambda _module, name: name == "lm_head")

        monkeypatch.setattr(torchao.quantization, "quantize_", quantize_projection)
    else:

        class SubjectModel:
            def eval(self) -> SubjectModel:
                return self

            def load_state_dict(
                self, _state: object, *, strict: bool
            ) -> SimpleNamespace:
                assert strict is True
                missing = ["model.layers.0.mlp.down_proj.weight"]
                return SimpleNamespace(
                    missing_keys=missing if case == "incomplete" else [],
                    unexpected_keys=[],
                )

            def state_dict(self) -> dict[str, object]:
                return {}

        monkeypatch.setattr(
            transformers.AutoModelForCausalLM,
            "from_pretrained",
            lambda *_args, **_kwargs: SubjectModel(),
        )

    with pytest.raises(RuntimeError, match=message):
        integration._create_torchao_checkpoints(integration._paths(tmp_path / case))


@pytest.mark.parametrize(
    ("case", "message"),
    (
        ("tokenizer", "baseline and subject tokenizers do not match"),
        ("identical", "subject is identical to baseline"),
        ("nonfinite-logits", "probe produced non-finite logits"),
        ("nonfinite-delta", "probe produced a non-finite difference"),
        ("persisted", "saved checkpoint does not preserve TorchAO materialization"),
    ),
)
def test_torchao_checkpoint_authoring_rejects_post_materialization_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    message: str,
) -> None:
    import torch
    import transformers

    if case == "tokenizer":
        save_checkpoint = compact_model_profile.save_checkpoint
        save_count = 0

        def save_with_tokenizer_drift(*args: object, **kwargs: object) -> str:
            nonlocal save_count
            digest = save_checkpoint(*args, **kwargs)  # type: ignore[arg-type]
            save_count += 1
            return digest if save_count == 1 else "changed-tokenizer"

        monkeypatch.setattr(
            compact_model_profile,
            "save_checkpoint",
            save_with_tokenizer_drift,
        )
    elif case == "identical":
        monkeypatch.setattr(
            integration,
            "checkpoint_tree_sha256",
            lambda _path: "identical-checkpoint",
        )
    elif case in {"nonfinite-logits", "nonfinite-delta"}:
        isfinite = torch.isfinite

        def reject_probe_tensor(value: object) -> object:
            tensor = value  # preserve the real tensor protocol for this boundary test
            if case == "nonfinite-logits" and tensor.ndim == 3:  # type: ignore[attr-defined]
                return torch.zeros_like(tensor, dtype=torch.bool)  # type: ignore[arg-type]
            if (
                case == "nonfinite-delta"
                and tensor.ndim == 2  # type: ignore[attr-defined]
                and tensor.shape[0] == 50  # type: ignore[attr-defined]
            ):
                return torch.zeros_like(tensor, dtype=torch.bool)  # type: ignore[arg-type]
            return isfinite(tensor)  # type: ignore[arg-type]

        monkeypatch.setattr(torch, "isfinite", reject_probe_tensor)
    else:
        load_model = transformers.AutoModelForCausalLM.from_pretrained
        load_count = 0

        def load_with_persisted_drift(*args: object, **kwargs: object) -> object:
            nonlocal load_count
            load_count += 1
            if load_count == 2:

                class PersistedModel:
                    def eval(self) -> PersistedModel:
                        return self

                    def state_dict(self) -> dict[str, object]:
                        return {}

                return PersistedModel()
            return load_model(*args, **kwargs)

        monkeypatch.setattr(
            transformers.AutoModelForCausalLM,
            "from_pretrained",
            load_with_persisted_drift,
        )

    with pytest.raises(RuntimeError, match=message):
        integration._create_torchao_checkpoints(integration._paths(tmp_path / case))


def test_preparation_records_absence_of_transformation_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def checkpoints(
        paths: integration.ExamplePaths, _integration: str, **_kwargs: object
    ):
        created: dict[str, Path] = {}
        for role in ("baseline", "subject"):
            checkpoint = paths.evaluation / "models" / role
            checkpoint.mkdir(parents=True)
            (checkpoint / "config.json").write_text("{}\n", encoding="utf-8")
            created[role] = checkpoint
        return created, "a" * 64

    monkeypatch.setattr(integration, "_create_checkpoints", checkpoints)
    paths, _anchors = integration._prepare_workspace(
        tmp_path / "no-transformation",
        integration="hf-transformers",
        runtime_image_digest=ZERO_DIGEST,
    )

    request = yaml.safe_load(paths.request.read_text(encoding="utf-8"))
    assert "observations" not in request


def test_preparation_rejects_existing_and_unknown_workspace(tmp_path: Path) -> None:
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="workspace already exists"):
        integration._prepare_workspace(
            existing,
            integration="hf-transformers",
            runtime_image_digest=ZERO_DIGEST,
        )
    paths = integration._paths(tmp_path / "unused")
    with pytest.raises(RuntimeError, match="unsupported integration"):
        integration._create_checkpoints(paths, "unknown")
    with pytest.raises(ValueError, match="unsupported comparison metric"):
        integration._prepare_workspace(
            tmp_path / "invalid-metric",
            integration="hf-transformers",
            runtime_image_digest=ZERO_DIGEST,
            metric="accuracy",
        )


def test_preparation_rejects_incoherent_trust_modes(tmp_path: Path) -> None:
    key = tmp_path / "key.pem"
    integration._write_private_key(key)
    common = {
        "integration": "hf-transformers",
        "runtime_image_digest": ZERO_DIGEST,
    }

    with pytest.raises(ValueError, match="must be supplied together"):
        integration._prepare_workspace(
            tmp_path / "partial-trust",
            evidence_signing_key=key,
            **common,
        )
    assert not (tmp_path / "partial-trust").exists()
    with pytest.raises(ValueError, match="cannot use ephemeral mode"):
        integration._prepare_workspace(
            tmp_path / "mixed-trust",
            evidence_signing_key=key,
            verifier_signing_key=key,
            trust_root=tmp_path / "mixed-trust-root",
            **common,
        )
    with pytest.raises(ValueError, match="caller-owned"):
        integration._prepare_workspace(
            tmp_path / "missing-trust",
            ephemeral_trust_root=False,
            **common,
        )
    with pytest.raises(ValueError, match="must be distinct"):
        integration._prepare_workspace(
            tmp_path / "shared-key",
            evidence_signing_key=key,
            verifier_signing_key=key,
            trust_root=tmp_path / "shared-key-trust",
            ephemeral_trust_root=False,
            **common,
        )


def test_hf_subject_transformation_rejects_a_nonpositive_margin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch
    import transformers

    model, tokenizer = compact_model_profile.load_model_and_tokenizer(
        torch=torch,
        transformers=transformers,
    )
    with torch.no_grad():
        model.lm_head.weight.zero_()
    monkeypatch.setattr(
        torch.linalg,
        "lstsq",
        lambda rows, _desired: SimpleNamespace(
            solution=torch.zeros((rows.shape[1], 1))
        ),
    )

    with pytest.raises(RuntimeError, match="missed a prompt"):
        integration._target_row_derivative(
            model,
            tokenizer,
            torch,
            expected_output=" target",
        )


@pytest.mark.parametrize(
    ("creator", "missing", "message"),
    (
        (
            integration._create_hf_checkpoints,
            "safetensors",
            "Hugging Face dependencies",
        ),
        (integration._create_peft_checkpoints, "peft", "PEFT example requires"),
        (
            integration._create_torchao_checkpoints,
            "torchao",
            "TorchAO example requires",
        ),
    ),
)
def test_checkpoint_authors_report_missing_optional_dependencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    creator: object,
    missing: str,
    message: str,
) -> None:
    real_import = builtins.__import__

    def import_without_optional(
        name: str,
        globals: object = None,
        locals: object = None,
        fromlist: object = (),
        level: int = 0,
    ) -> object:
        if name == missing:
            raise ImportError(f"missing {missing}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_without_optional)
    paths = integration._paths(tmp_path / missing)
    with pytest.raises(RuntimeError, match=message):
        if creator is integration._create_hf_checkpoints:
            creator(paths, expected_output=" target")  # type: ignore[operator]
        else:
            creator(paths)  # type: ignore[operator]


def test_integration_helpers_fail_closed_on_malformed_model_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class BadTargetTokenizer:
        def __call__(self, *_args: object, **_kwargs: object) -> dict[str, object]:
            return {"input_ids": [1, 2]}

    with pytest.raises(RuntimeError, match="one-token expected continuation"):
        integration._single_target_id(BadTargetTokenizer(), " target")

    class NonTensorTokenizer:
        def __call__(self, *_args: object, **_kwargs: object) -> dict[str, object]:
            return {"attention_mask": [], "input_ids": []}

    with pytest.raises(RuntimeError, match="did not return tensors"):
        integration._prompt_batch(
            NonTensorTokenizer(), object(), expected_output=" target"
        )

    class EmptyPromptTokenizer:
        pad_token_id = 0

        def __call__(self, value: object, **_kwargs: object) -> dict[str, object]:
            return {"input_ids": [7] if value == " target" else []}

    with pytest.raises(RuntimeError, match="empty prompt"):
        integration._continuation_training_batch(
            EmptyPromptTokenizer(), object(), expected_output=" target"
        )

    monkeypatch.setattr(
        integration,
        "_prompt_batch",
        lambda *_args, **_kwargs: {
            "input_ids": object(),
            "attention_mask": object(),
        },
    )
    model = type(
        "Model", (), {"base_model_prefix": "missing", "eval": lambda self: None}
    )()
    with pytest.raises(RuntimeError, match="does not expose its causal backbone"):
        integration._target_row_derivative(
            model, object(), object(), expected_output=" target"
        )

    with pytest.raises(ValueError, match="exact-match preparation"):
        integration._prepare_workspace(
            tmp_path / "invalid-metric-integration",
            integration="peft-lora",
            runtime_image_digest=ZERO_DIGEST,
            metric="exact_match",
        )
