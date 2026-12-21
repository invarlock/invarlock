from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from tests.examples._support_tensorrt_llm import _load


@pytest.fixture
def prepare_helper(monkeypatch: pytest.MonkeyPatch) -> Any:
    modules = {
        name: ModuleType(name)
        for name in (
            "modelopt",
            "modelopt.torch",
            "modelopt.torch.export",
            "modelopt.torch.quantization",
            "tensorrt_llm",
            "tensorrt_llm.mapping",
            "tensorrt_llm.models",
            "tensorrt_llm.models.modeling_utils",
            "torch",
            "transformers",
        )
    }

    exported: list[tuple[Any, str, Any, Path, int, int]] = []

    class FakeTensor:
        def __init__(self) -> None:
            self.devices: list[str] = []

        def to(self, device: str) -> FakeTensor:
            self.devices.append(device)
            return self

    class FakeModel:
        def __init__(self) -> None:
            self.quantized = False
            self.devices: list[str] = []
            self.batches: list[dict[str, Any]] = []

        def to(self, device: str) -> FakeModel:
            self.devices.append(device)
            return self

        def __call__(self, **batch: Any) -> None:
            self.batches.append(batch)

    class FakeTokenizer:
        is_fast = True
        eos_token_id = 2
        pad_token_id = None
        backend_tokenizer = SimpleNamespace(to_str=lambda: '{"model":{}}')

        def __call__(self, prompts: list[str], **_kwargs: Any) -> dict[str, Any]:
            assert prompts
            return {"input_ids": FakeTensor(), "attention_mask": FakeTensor()}

    class FakeInferenceMode:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    def export(
        model: Any,
        decoder_type: str,
        dtype: Any,
        export_dir: Path,
        inference_tensor_parallel: int,
        inference_pipeline_parallel: int,
    ) -> None:
        exported.append(
            (
                model,
                decoder_type,
                dtype,
                export_dir,
                inference_tensor_parallel,
                inference_pipeline_parallel,
            )
        )
        export_dir.mkdir(mode=0o700)
        quantization = "FP8" if model.quantized else None
        (export_dir / "config.json").write_text(
            json.dumps({"quantization": {"quant_algo": quantization}}) + "\n",
            encoding="utf-8",
        )

    tokenizer = FakeTokenizer()
    dtype = object()
    model = FakeModel()
    modules["modelopt.torch.export"].export_tensorrt_llm_checkpoint = export  # type: ignore[attr-defined]
    modules["modelopt.torch.quantization"].FP8_DEFAULT_CFG = {  # type: ignore[attr-defined]
        "algorithm": "max"
    }

    def quantize(model: FakeModel, _config: Any, *, forward_loop: Any) -> None:
        model.quantized = True
        forward_loop()

    modules["modelopt.torch.quantization"].quantize = quantize  # type: ignore[attr-defined]
    modules["torch"].bfloat16 = dtype  # type: ignore[attr-defined]
    modules["torch"].inference_mode = FakeInferenceMode  # type: ignore[attr-defined]
    modules["transformers"].AutoTokenizer = SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *args, **kwargs: tokenizer
    )
    modules["transformers"].AutoModelForCausalLM = SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *args, **kwargs: model
    )
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    flat_runner = ModuleType("bounded_command")

    def unavailable_runner(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("test must replace the container command runner")

    flat_runner.run_bounded_command = unavailable_runner  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bounded_command", flat_runner)
    real_import = builtins.__import__

    def container_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "examples.integrations.bounded_command":
            error = ModuleNotFoundError("No module named 'examples'")
            error.name = "examples"
            raise error
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", container_import)
    try:
        helper = _load(
            "tensorrt_integration_prepare",
            Path(__file__).resolve().parents[2]
            / "examples/integrations/tensorrt-llm/prepare.py",
        )
    finally:
        monkeypatch.setattr(builtins, "__import__", real_import)
    helper._test_exported = exported
    helper._test_model = model
    helper._test_dtype = dtype
    helper._test_tensor_type = FakeTensor
    helper._test_flat_runner = unavailable_runner
    return helper


@pytest.mark.parametrize(
    "missing",
    ["examples", "examples.integrations", "examples.integrations.bounded_command"],
)
def test_prepare_helper_uses_flat_mounted_runner_when_package_is_unavailable(
    prepare_helper: Any, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    real_import = builtins.__import__

    def container_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "examples.integrations.bounded_command":
            raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", container_import)
    helper = _load("tensorrt_prepare_import_check", Path(prepare_helper.__file__))
    assert helper.run_bounded_command is prepare_helper._test_flat_runner


def test_prepare_helper_preserves_missing_runner_dependency(
    prepare_helper: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_import = builtins.__import__
    failure = ModuleNotFoundError("missing runner dependency", name="invarlock")

    def container_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "examples.integrations.bounded_command":
            raise failure
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", container_import)
    with pytest.raises(ModuleNotFoundError) as error:
        _load("tensorrt_prepare_missing_dependency", Path(prepare_helper.__file__))
    assert error.value is failure


def test_prepare_helper_contract_conversion_and_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prepare_helper: Any
) -> None:
    prepare = prepare_helper
    assert prepare.run_bounded_command is prepare._test_flat_runner
    contract = json.loads(prepare._canonical_tokenizer_contract(tmp_path))
    assert contract["pad_token_id"] == 2
    assert contract["tokenizer_json"] == {"model": {}}

    checkpoint = tmp_path / "checkpoint"
    prepare._convert(
        tmp_path,
        checkpoint,
        quantization="none",
        calibration_records=None,
    )
    assert checkpoint.is_dir()
    assert prepare._test_exported == [
        (
            prepare._test_model,
            "qwen",
            prepare._test_dtype,
            checkpoint,
            1,
            1,
        )
    ]

    fp8_records = tmp_path / "records.json"
    fp8_records.write_text(
        '[{"id":"one","prompt":"first"},{"id":"two","prompt":"second"}]',
        encoding="utf-8",
    )
    fp8_checkpoint = tmp_path / "fp8-checkpoint"
    prepare._convert(
        tmp_path,
        fp8_checkpoint,
        quantization="fp8",
        calibration_records=fp8_records,
    )
    assert prepare._test_model.quantized is True
    assert prepare._test_model.devices == ["cuda"]
    assert len(prepare._test_model.batches) == 1
    assert all(
        tensor.devices == ["cuda"] for tensor in prepare._test_model.batches[0].values()
    )
    with pytest.raises(RuntimeError, match="requires calibration"):
        prepare._convert(
            tmp_path,
            tmp_path / "missing-calibration",
            quantization="fp8",
            calibration_records=None,
        )

    engine = tmp_path / "engine"
    monkeypatch.setattr(prepare.shutil, "which", lambda _name: "/trtllm-build")

    def build(command: list[str], *, check: bool, **_options: Any) -> None:
        assert check and "--max_input_len" in command
        assert command[command.index("--output_timing_cache") + 1] == str(
            checkpoint.parent / "model.cache"
        )
        assert command[command.index("--gemm_plugin") + 1] == "bfloat16"
        engine.mkdir()
        (engine / "config.json").write_text("{}", encoding="utf-8")
        (engine / "rank0.engine").write_bytes(b"engine")

    monkeypatch.setattr(prepare, "run_bounded_command", build)
    prepare._build(checkpoint, engine, quantization="none")

    fp8_engine = tmp_path / "fp8-engine"

    def build_fp8(command: list[str], *, check: bool, **_options: Any) -> None:
        assert check
        assert command[command.index("--gemm_plugin") + 1] == "disable"
        fp8_engine.mkdir()
        (fp8_engine / "config.json").write_text("{}", encoding="utf-8")
        (fp8_engine / "rank0.engine").write_bytes(b"engine")

    monkeypatch.setattr(prepare, "run_bounded_command", build_fp8)
    prepare._build(fp8_checkpoint, fp8_engine, quantization="fp8")
    monkeypatch.setattr(prepare.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="unavailable"):
        prepare._build(checkpoint, tmp_path / "unused", quantization="none")


def test_prepare_helper_rejects_invalid_contract_calibration_and_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prepare_helper: Any
) -> None:
    prepare = prepare_helper
    tokenizer = prepare.AutoTokenizer.from_pretrained(tmp_path)
    tokenizer.is_fast = False
    with pytest.raises(RuntimeError, match="usable fast tokenizer"):
        prepare._canonical_tokenizer_contract(tmp_path)
    tokenizer.is_fast = True

    records = tmp_path / "records.json"
    records.write_text("[]", encoding="utf-8")
    with pytest.raises(RuntimeError, match="non-empty JSON array"):
        list(prepare._calibration_batches(tokenizer, records))
    records.write_text('[{"id":"missing-prompt"}]', encoding="utf-8")
    with pytest.raises(RuntimeError, match="contain a prompt"):
        list(prepare._calibration_batches(tokenizer, records))

    with pytest.raises(RuntimeError, match="unsupported TensorRT quantization"):
        prepare._convert(
            tmp_path,
            tmp_path / "unsupported",
            quantization="int4",
            calibration_records=None,
        )

    def export_with_wrong_quantization(
        _model: object,
        *,
        export_dir: Path,
        **_kwargs: object,
    ) -> None:
        export_dir.mkdir()
        export_dir.joinpath("config.json").write_text(
            '{"quantization":{"quant_algo":"FP8"}}\n',
            encoding="utf-8",
        )

    monkeypatch.setattr(
        prepare,
        "export_tensorrt_llm_checkpoint",
        export_with_wrong_quantization,
    )
    with pytest.raises(RuntimeError, match="metadata does not match"):
        prepare._convert(
            tmp_path,
            tmp_path / "wrong-quantization",
            quantization="none",
            calibration_records=None,
        )

    monkeypatch.setattr(prepare.shutil, "which", lambda _name: "/trtllm-build")
    engine = tmp_path / "bad-engine"

    def build_bad(_command: list[str], *, check: bool, **_options: Any) -> None:
        assert check
        engine.mkdir()
        (engine / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(prepare, "run_bounded_command", build_bad)
    with pytest.raises(RuntimeError, match="unexpected engine layout"):
        prepare._build(tmp_path, engine, quantization="none")


def test_prepare_helper_main_and_failure_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prepare_helper: Any
) -> None:
    prepare = prepare_helper
    model = tmp_path / "model"
    model.mkdir()
    checkpoint = tmp_path / "checkpoint"
    engine = tmp_path / "engine"
    contract = tmp_path / "contract.json"
    monkeypatch.setattr(
        prepare, "_canonical_tokenizer_contract", lambda _model: b"contract"
    )

    monkeypatch.setattr(
        prepare,
        "_convert",
        lambda _model, path, **_kwargs: path.mkdir(),
    )
    monkeypatch.setattr(
        prepare,
        "_build",
        lambda _checkpoint, path, **_kwargs: path.mkdir(),
    )
    arguments = [
        "--model",
        str(model),
        "--checkpoint",
        str(checkpoint),
        "--engine",
        str(engine),
        "--tokenizer-contract",
        str(contract),
        "--quantization",
        "none",
    ]
    assert prepare.main(arguments) == 0
    assert contract.read_bytes() == b"contract"
    with pytest.raises(RuntimeError, match="already exists"):
        prepare.main(arguments)
