from __future__ import annotations

import copy
import importlib
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import invarlock.runtime_providers._hf_transformers_config as model_config
import invarlock.runtime_providers.hf_transformers as hf
from invarlock.runtime_providers import _hf_qwen3_5_tensors as qwen

_EXPECTED_QWEN3_5_MTP_KEYS = {
    "mtp.fc.weight",
    "mtp.layers.0.input_layernorm.weight",
    "mtp.layers.0.mlp.down_proj.weight",
    "mtp.layers.0.mlp.gate_proj.weight",
    "mtp.layers.0.mlp.up_proj.weight",
    "mtp.layers.0.post_attention_layernorm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.norm.weight",
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
}


def _qwen_text_config() -> Any:
    transformers = pytest.importorskip("transformers")
    return transformers.Qwen3_5TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        layer_types=["full_attention"],
    )


def _qwen3_5_test_model() -> Any:
    transformers = pytest.importorskip("transformers")
    return transformers.Qwen3_5ForCausalLM(_qwen_text_config())


def _multimodal_model(text_config: object) -> Any:
    transformers = pytest.importorskip("transformers")
    vision_config = transformers.Qwen3_5VisionConfig(
        depth=1,
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        patch_size=2,
        spatial_merge_size=1,
        temporal_patch_size=1,
        out_hidden_size=16,
        num_position_embeddings=16,
    )
    config = transformers.Qwen3_5Config(
        text_config=text_config,
        vision_config=vision_config,
        image_token_id=30,
        video_token_id=29,
        vision_start_token_id=28,
        vision_end_token_id=27,
    )
    return transformers.Qwen3_5ForConditionalGeneration(config)


def _qwen3_5_multimodal_test_model() -> Any:
    return _multimodal_model(_qwen_text_config())


def _qwen3_5_linear_multimodal_test_model() -> Any:
    transformers = pytest.importorskip("transformers")
    text_config = transformers.Qwen3_5TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        layer_types=["linear_attention"],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        dtype="bfloat16",
    )
    return _multimodal_model(text_config)


def _authenticated_qwen_config(checkpoint: Path) -> object:
    transformers = pytest.importorskip("transformers")
    return transformers.AutoConfig.from_pretrained(
        checkpoint,
        local_files_only=True,
        trust_remote_code=False,
    )


def test_qwen_causal_projection_requires_authenticated_configuration() -> None:
    with pytest.raises(RuntimeError, match="configuration is unavailable"):
        model_config._authenticated_behavior_config(
            None,
            model=object(),
            live_config=SimpleNamespace(model_type="qwen3_5_text"),
        )


def test_qwen_causal_projection_requires_native_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(importlib, "import_module", lambda _name: SimpleNamespace())
    with pytest.raises(RuntimeError, match="compatibility profile is unavailable"):
        model_config._authenticated_behavior_config(
            SimpleNamespace(model_type="qwen3_5"), model=object(), live_config=object()
        )


def test_qwen_causal_projection_rejects_unrecognized_config_classes() -> None:
    authenticated_type = type(
        "UnsupportedAuthenticatedConfig", (), {"model_type": "unsupported"}
    )
    live_type = type("UnsupportedLiveConfig", (), {"model_type": "unsupported"})

    with pytest.raises(ValueError, match="config class does not match"):
        model_config._authenticated_behavior_config(
            authenticated_type(),
            model=object(),
            live_config=live_type(),
        )


def test_qwen_text_checkpoint_cannot_hide_visual_tensor_inventory() -> None:
    model = _qwen3_5_test_model()

    with pytest.raises(ValueError, match="unsupported non-executing"):
        qwen._qwen3_5_non_executing_checkpoint_keys(
            {"model.visual.forged.weight", "model.weight"},
            live_state={"model.weight": object()},
            model=model,
            authenticated_config=model.config,
        )


def test_qwen3_5_exact_mtp_inventory_is_explicitly_non_executing() -> None:
    model = _qwen3_5_test_model()

    assert qwen._qwen3_5_non_executing_checkpoint_keys(
        set(_EXPECTED_QWEN3_5_MTP_KEYS) | {"model.weight"},
        live_state={"model.weight": object()},
        model=model,
        authenticated_config=model.config,
    ) == set(_EXPECTED_QWEN3_5_MTP_KEYS)


def test_qwen3_5_multimodal_exact_mtp_inventory_is_explicitly_non_executing() -> None:
    model = _qwen3_5_multimodal_test_model()

    assert qwen._qwen3_5_non_executing_checkpoint_keys(
        set(_EXPECTED_QWEN3_5_MTP_KEYS) | {"model.weight"},
        live_state={"model.weight": object()},
        model=model,
        authenticated_config=model.config,
    ) == set(_EXPECTED_QWEN3_5_MTP_KEYS)


@pytest.mark.parametrize("mutation", ["forged", "partial", "live"])
def test_qwen3_5_mtp_exception_rejects_forged_partial_or_live_state(
    mutation: str,
) -> None:
    keys = set(_EXPECTED_QWEN3_5_MTP_KEYS)
    if mutation == "forged":
        keys.add("mtp.forged.weight")
    elif mutation == "partial":
        keys.remove("mtp.fc.weight")
    model = _qwen3_5_test_model()
    live_state = {"model.weight": object()}
    if mutation == "live":
        live_state["mtp.hidden"] = object()

    message = "overlap live" if mutation == "live" else "unsupported non-executing"
    with pytest.raises(ValueError, match=message):
        qwen._qwen3_5_non_executing_checkpoint_keys(
            keys,
            live_state=live_state,
            model=model,
            authenticated_config=model.config,
        )


def _write_mtp_checkpoint(checkpoint: Path, build_model: Callable[[], Any]) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    build_model().save_pretrained(checkpoint, safe_serialization=True)
    shard = checkpoint / "model.safetensors"
    tensors = safetensors_torch.load_file(shard)
    for index, key in enumerate(sorted(_EXPECTED_QWEN3_5_MTP_KEYS)):
        tensors[key] = torch.tensor([float(index)])
    safetensors_torch.save_file(tensors, shard, metadata={"format": "pt"})


def test_real_qwen_causal_checkpoint_accepts_exact_nonexecuting_mtp(
    tmp_path: Path,
) -> None:
    transformers = pytest.importorskip("transformers")
    _write_mtp_checkpoint(tmp_path, _qwen3_5_test_model)

    model = hf.load_hf_model_with_strict_loading_info(
        transformers.AutoModelForCausalLM.from_pretrained,
        tmp_path,
    )
    model.eval()

    assert type(model) is transformers.Qwen3_5ForCausalLM
    assert model.config.model_type == "qwen3_5_text"
    assert not any(key.startswith("mtp.") for key in model.state_dict())
    hf._require_safetensors_match(
        tmp_path,
        model=model,
        authenticated_config=_authenticated_qwen_config(tmp_path),
    )


def test_real_qwen_multimodal_checkpoint_accepts_exact_nonexecuting_mtp(
    tmp_path: Path,
) -> None:
    transformers = pytest.importorskip("transformers")
    _write_mtp_checkpoint(tmp_path, _qwen3_5_multimodal_test_model)

    model = hf.load_hf_model_with_strict_loading_info(
        transformers.AutoModelForImageTextToText.from_pretrained,
        tmp_path,
    )
    model.eval()

    assert type(model) is transformers.Qwen3_5ForConditionalGeneration
    assert model.config.model_type == "qwen3_5"
    assert not any(key.startswith("mtp.") for key in model.state_dict())
    hf._require_safetensors_match(
        tmp_path,
        model=model,
        authenticated_config=_authenticated_qwen_config(tmp_path),
    )


def test_real_qwen_multimodal_checkpoint_authenticates_causal_projection(
    tmp_path: Path,
) -> None:
    transformers = pytest.importorskip("transformers")
    _write_mtp_checkpoint(tmp_path, _qwen3_5_multimodal_test_model)

    model = hf.load_hf_model_with_strict_loading_info(
        transformers.AutoModelForCausalLM.from_pretrained,
        tmp_path,
    )
    model.eval()

    assert type(model) is transformers.Qwen3_5ForCausalLM
    assert model.config.model_type == "qwen3_5_text"
    authenticated_config = hf._require_model_config_match(tmp_path, model=model)
    hf._require_safetensors_match(
        tmp_path,
        model=model,
        authenticated_config=authenticated_config,
    )


def test_qwen_multimodal_causal_projection_authenticates_native_bfloat16_cast(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    transformers = pytest.importorskip("transformers")
    _qwen3_5_linear_multimodal_test_model().to(torch.bfloat16).save_pretrained(
        tmp_path,
        safe_serialization=True,
    )
    config_path = tmp_path / "config.json"
    config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    config_payload.pop("dtype", None)
    config_path.write_text(
        json.dumps(config_payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    shard = tmp_path / "model.safetensors"
    tensors = safetensors_torch.load_file(shard)
    for key in (
        "model.language_model.layers.0.linear_attn.A_log",
        "model.language_model.layers.0.linear_attn.norm.weight",
    ):
        tensors[key] = tensors[key].to(torch.float32)
    safetensors_torch.save_file(tensors, shard, metadata={"format": "pt"})

    model = hf.load_hf_model_with_strict_loading_info(
        transformers.AutoModelForCausalLM.from_pretrained,
        tmp_path,
    )
    model.eval()
    authenticated_config = hf._require_model_config_match(tmp_path, model=model)

    assert model.config.dtype == torch.bfloat16
    hf._require_safetensors_match(
        tmp_path,
        model=model,
        authenticated_config=authenticated_config,
    )


def test_qwen_multimodal_causal_projection_rejects_top_level_profile_drift(
    tmp_path: Path,
) -> None:
    transformers = pytest.importorskip("transformers")
    _qwen3_5_multimodal_test_model().save_pretrained(
        tmp_path,
        safe_serialization=True,
    )
    model = hf.load_hf_model_with_strict_loading_info(
        transformers.AutoModelForCausalLM.from_pretrained,
        tmp_path,
    )
    config_path = tmp_path / "config.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    payload["architectures"] = ["Qwen3_5ForCausalLM"]
    config_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="Qwen3.5 causal projection"):
        hf._require_model_config_match(tmp_path, model=model)


def test_qwen_multimodal_causal_projection_rejects_live_text_config_drift(
    tmp_path: Path,
) -> None:
    transformers = pytest.importorskip("transformers")
    _qwen3_5_multimodal_test_model().save_pretrained(
        tmp_path,
        safe_serialization=True,
    )
    model = hf.load_hf_model_with_strict_loading_info(
        transformers.AutoModelForCausalLM.from_pretrained,
        tmp_path,
    )
    model.config.hidden_size += 1

    with pytest.raises(ValueError, match="does not match"):
        hf._require_model_config_match(tmp_path, model=model)


def test_real_qwen_multimodal_checkpoint_accepts_exact_native_bfloat16_cast(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    transformers = pytest.importorskip("transformers")
    _qwen3_5_linear_multimodal_test_model().to(torch.bfloat16).save_pretrained(
        tmp_path,
        safe_serialization=True,
    )
    config_path = tmp_path / "config.json"
    config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    config_payload.pop("dtype", None)
    config_path.write_text(
        json.dumps(config_payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    shard = tmp_path / "model.safetensors"
    tensors = safetensors_torch.load_file(shard)
    for key in (
        "model.language_model.layers.0.linear_attn.A_log",
        "model.language_model.layers.0.linear_attn.norm.weight",
    ):
        tensors[key] = tensors[key].to(torch.float32)
    safetensors_torch.save_file(tensors, shard, metadata={"format": "pt"})

    model = hf.load_hf_model_with_strict_loading_info(
        transformers.AutoModelForImageTextToText.from_pretrained,
        tmp_path,
    )
    model.eval()

    assert model.config.dtype == torch.bfloat16
    assert model.config.text_config.dtype == torch.bfloat16
    hf._require_safetensors_match(
        tmp_path,
        model=model,
        authenticated_config=_authenticated_qwen_config(tmp_path),
    )


def test_real_qwen_multimodal_checkpoint_accepts_all_bfloat16_storage(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    _qwen3_5_linear_multimodal_test_model().to(torch.bfloat16).save_pretrained(
        tmp_path,
        safe_serialization=True,
    )

    model = hf.load_hf_model_with_strict_loading_info(
        transformers.AutoModelForImageTextToText.from_pretrained,
        tmp_path,
    )
    model.eval()

    hf._require_safetensors_match(
        tmp_path,
        model=model,
        authenticated_config=_authenticated_qwen_config(tmp_path),
    )


@pytest.mark.parametrize("mutation", ["partial", "extra"])
def test_qwen_native_bfloat16_cast_rejects_unexpected_storage_inventory(
    tmp_path: Path,
    mutation: str,
) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    transformers = pytest.importorskip("transformers")
    _qwen3_5_linear_multimodal_test_model().to(torch.bfloat16).save_pretrained(
        tmp_path,
        safe_serialization=True,
    )
    shard = tmp_path / "model.safetensors"
    tensors = safetensors_torch.load_file(shard)
    cast_keys = (
        "model.language_model.layers.0.linear_attn.A_log",
        "model.language_model.layers.0.linear_attn.norm.weight",
    )
    for key in cast_keys:
        tensors[key] = tensors[key].to(torch.float32)
    if mutation == "partial":
        tensors[cast_keys[1]] = tensors[cast_keys[1]].to(torch.bfloat16)
    else:
        extra_key = "model.language_model.layers.0.linear_attn.dt_bias"
        tensors[extra_key] = tensors[extra_key].to(torch.float32)
    safetensors_torch.save_file(tensors, shard, metadata={"format": "pt"})

    model = hf.load_hf_model_with_strict_loading_info(
        transformers.AutoModelForImageTextToText.from_pretrained,
        tmp_path,
    )
    model.eval()

    message = "profile is incomplete" if mutation == "partial" else "do not match"
    with pytest.raises(ValueError, match=message):
        hf._require_safetensors_match(
            tmp_path,
            model=model,
            authenticated_config=_authenticated_qwen_config(tmp_path),
        )


@pytest.mark.parametrize("mutation", ["value", "live_float32"])
def test_qwen_native_bfloat16_cast_rejects_live_tensor_drift(
    tmp_path: Path,
    mutation: str,
) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    transformers = pytest.importorskip("transformers")
    _qwen3_5_linear_multimodal_test_model().to(torch.bfloat16).save_pretrained(
        tmp_path,
        safe_serialization=True,
    )
    shard = tmp_path / "model.safetensors"
    tensors = safetensors_torch.load_file(shard)
    for key in (
        "model.language_model.layers.0.linear_attn.A_log",
        "model.language_model.layers.0.linear_attn.norm.weight",
    ):
        tensors[key] = tensors[key].to(torch.float32)
    safetensors_torch.save_file(tensors, shard, metadata={"format": "pt"})
    model = hf.load_hf_model_with_strict_loading_info(
        transformers.AutoModelForImageTextToText.from_pretrained,
        tmp_path,
    )
    model.eval()
    if mutation == "value":
        with torch.no_grad():
            model.model.language_model.layers[0].linear_attn.A_log.add_(1)
    else:
        model.float()

    with pytest.raises(ValueError, match="do not match"):
        hf._require_safetensors_match(
            tmp_path,
            model=model,
            authenticated_config=_authenticated_qwen_config(tmp_path),
        )


@pytest.mark.parametrize("dtype_name", ["float16", "float64"])
def test_qwen_native_bfloat16_profile_rejects_other_exact_floating_dtypes(
    tmp_path: Path,
    dtype_name: str,
) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    transformers = pytest.importorskip("transformers")
    _qwen3_5_linear_multimodal_test_model().to(torch.bfloat16).save_pretrained(
        tmp_path,
        safe_serialization=True,
    )
    shard = tmp_path / "model.safetensors"
    dtype = getattr(torch, dtype_name)
    tensors = safetensors_torch.load_file(shard)
    for key, tensor in tuple(tensors.items()):
        if tensor.is_floating_point():
            tensors[key] = torch.zeros_like(tensor, dtype=dtype)
    safetensors_torch.save_file(tensors, shard, metadata={"format": "pt"})
    model = hf.load_hf_model_with_strict_loading_info(
        transformers.AutoModelForImageTextToText.from_pretrained,
        tmp_path,
    )
    model.eval().to(dtype)

    with pytest.raises(ValueError, match="do not match"):
        hf._require_safetensors_match(
            tmp_path,
            model=model,
            authenticated_config=_authenticated_qwen_config(tmp_path),
        )


def test_qwen_native_bfloat16_profile_requires_authenticated_dtype(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    _qwen3_5_linear_multimodal_test_model().to(torch.bfloat16).save_pretrained(
        tmp_path,
        safe_serialization=True,
    )
    model = hf.load_hf_model_with_strict_loading_info(
        transformers.AutoModelForImageTextToText.from_pretrained,
        tmp_path,
    )
    model.eval()
    authenticated_config = _authenticated_qwen_config(tmp_path)
    authenticated_config.dtype = None
    authenticated_config.text_config.dtype = None

    with pytest.raises(ValueError, match="not authorized"):
        hf._require_safetensors_match(
            tmp_path,
            model=model,
            authenticated_config=authenticated_config,
        )


def test_qwen_native_bfloat16_cast_rejects_loader_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    model = _qwen3_5_linear_multimodal_test_model()
    model.config.dtype = torch.bfloat16
    authenticated_config = copy.deepcopy(model.config)
    monkeypatch.setattr(model, "_get_dtype_plan", lambda _dtype: {"weight": "float32"})
    with pytest.raises(ValueError, match="conversion plan is unsupported"):
        qwen._qwen3_5_native_float32_to_bfloat16_keys(
            model,
            authenticated_config=authenticated_config,
        )


@pytest.mark.parametrize("marker", ["config", "is_quantized", "hf_quantizer"])
def test_qwen_native_bfloat16_cast_rejects_quantization(marker: str) -> None:
    torch = pytest.importorskip("torch")
    model = _qwen3_5_linear_multimodal_test_model()
    model.config.dtype = torch.bfloat16
    authenticated_config = copy.deepcopy(model.config)
    if marker == "config":
        authenticated_config.quantization_config = {"quant_method": "unsupported"}
    elif marker == "is_quantized":
        model.is_quantized = True
    else:
        model.hf_quantizer = object()
    with pytest.raises(ValueError, match="requires an unquantized checkpoint"):
        qwen._qwen3_5_native_float32_to_bfloat16_keys(
            model,
            authenticated_config=authenticated_config,
        )
