"""Audit every inverse scale on CPU without allocating grid-sized masks."""

import json

import pytest

from invarlock.runtime_providers.vllm_offline import authenticate, identify


def test_inverse_scale_extrema_on_mixed_grids(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    tensors = pytest.importorskip("safetensors.torch")
    config = {
        "dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [1, 1],
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "tokenizer_config.json").write_text("{}")
    shape = (9, 17)
    scales = torch.ones(shape, dtype=torch.bfloat16)
    values = {
        "norm.weight": torch.ones(1, dtype=torch.bfloat16),
        "layer.weight": torch.zeros(shape, dtype=torch.float8_e4m3fn),
        "layer.weight_scale_inv": scales,
    }

    def audit():
        tensors.save_file(values, tmp_path / "model.safetensors")
        ids = identify(tmp_path)
        return authenticate(
            tmp_path,
            {
                "artifact": ids["artifact"],
                "settings": {
                    "precision": "fp8",
                    "fp8_scale_dtype": "bf16",
                    "tokenizer": ids["tokenizer"],
                },
            },
        )

    reductions = []
    original = torch.Tensor.aminmax

    def observe(grid, *args, **kwargs):
        reductions.append(tuple(grid.shape))
        return original(grid, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "aminmax", observe)
    scales[0, 0] = torch.finfo(torch.bfloat16).tiny
    scales[-1, -1] = torch.finfo(torch.bfloat16).max
    audit()
    assert reductions == [shape]
    for bad in (-1, -0.0, 0.0, float("-inf"), float("inf"), float("nan")):
        scales[4, 8] = bad
        with pytest.raises(ValueError, match="invalid BF16 inverse scale value"):
            audit()
