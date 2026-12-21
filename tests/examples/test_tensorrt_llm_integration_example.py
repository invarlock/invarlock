from __future__ import annotations

import builtins
import importlib.util
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import yaml


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_prepared_launcher_finds_shared_helpers_outside_the_checkout(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    script = root / "examples/integrations/tensorrt-llm/run.py"
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--runtime-image" in result.stdout
    assert "--trust-root" in result.stdout


@pytest.fixture(scope="module")
def example() -> Any:
    return _load(
        "tensorrt_integration_example",
        Path(__file__).resolve().parents[2]
        / "examples/integrations/tensorrt-llm/run.py",
    )


@pytest.fixture(scope="module")
def showcase() -> Any:
    return _load(
        "tensorrt_integration_showcase",
        Path(__file__).resolve().parents[2]
        / "examples/integrations/tensorrt-llm/showcase.py",
    )


@pytest.fixture
def showcase_trust(example: Any, tmp_path: Path) -> list[str]:
    evidence = tmp_path / "evidence.pem"
    verifier = tmp_path / "verifier.pem"
    example._key(evidence)
    example._key(verifier)
    return [
        "--evidence-signing-key",
        str(evidence),
        "--verifier-signing-key",
        str(verifier),
        "--trust-root",
        str(tmp_path / "trust"),
    ]


@pytest.fixture
def inputs(tmp_path: Path) -> Path:
    root = tmp_path / "inputs"
    root.mkdir()
    for name in ("baseline-engine", "subject-engine"):
        (root / name).mkdir()
        (root / name / "config.json").write_text("{}\n", encoding="utf-8")
    (root / "tokenizer-contract.json").write_text("{}\n", encoding="utf-8")
    (root / "records.jsonl").write_text(
        '{"id":"1","prompt":"The sky is","expected":" blue"}\n',
        encoding="utf-8",
    )
    (root / "policy.json").write_text(
        '{"resolved_policy":{"metrics":{"exact_match":{"delta_min_pp":-1,"minimum_side_accuracy":0.40}}}}',
        encoding="utf-8",
    )
    return root


def _inspection() -> dict[str, object]:
    return {
        role: {
            "artifact_identity_sha256": "sha256:" + digit * 64,
            "model_id": f"tensorrt-llm-{role}",
            "settings": {"engine_bundle_tree_sha256": digit * 64},
        }
        for role, digit in (("baseline", "1"), ("subject", "2"))
    }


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


def test_showcase_uses_one_pinned_qwen3_family(showcase: Any) -> None:
    assert showcase._MODEL == (
        "Qwen/Qwen3-0.6B",
        "c1899de289a04d12100db370d81485cdf75e47ca",
    )
    assert showcase._VARIANTS == {"baseline": "none", "subject": "fp8"}


def test_image_requires_immutable_identity(example: Any) -> None:
    digest = "sha256:" + "a" * 64
    assert example._image(digest) == (digest, digest)
    reference = "registry.example/runtime@" + digest
    assert example._image(reference) == (reference, digest)
    with pytest.raises(ValueError, match="immutable"):
        example._image("runtime:latest")


def test_resource_root_is_closed_and_never_overwritten(
    example: Any, inputs: Path
) -> None:
    assert example._root(inputs) == inputs
    (inputs / "invarlock-tensorrt-example-request.yaml").write_text(
        "existing", encoding="utf-8"
    )
    with pytest.raises(FileExistsError, match="already exists"):
        example._root(inputs)


def test_resource_root_rejects_symlinked_artifacts(example: Any, inputs: Path) -> None:
    tokenizer = inputs / "tokenizer-contract.json"
    tokenizer.rename(inputs / "real-tokenizer.json")
    tokenizer.symlink_to("real-tokenizer.json")
    with pytest.raises(ValueError, match="missing or unsafe"):
        example._root(inputs)


def test_resource_root_rejects_a_symlinked_root(
    example: Any, inputs: Path, tmp_path: Path
) -> None:
    linked = tmp_path / "linked-inputs"
    linked.symlink_to(inputs, target_is_directory=True)

    with pytest.raises(ValueError, match="non-symlink directory"):
        example._root(linked)


def test_resource_root_rejects_oversized_and_unmountable_inputs(
    example: Any, inputs: Path, tmp_path: Path
) -> None:
    records = inputs / "records.jsonl"
    with records.open("r+b") as handle:
        handle.truncate(64 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="exceeds 64 MiB"):
        example._root(inputs)

    records.write_text("{}\n", encoding="utf-8")
    comma_root = tmp_path / "comma,root"
    inputs.rename(comma_root)
    with pytest.raises(ValueError, match="container mount"):
        example._root(comma_root)


@pytest.mark.parametrize("container_engine", ["docker", "podman"])
def test_inspect_runs_real_offline_gpu_probe_and_validates_output(
    example: Any,
    inputs: Path,
    monkeypatch: pytest.MonkeyPatch,
    container_engine: str,
) -> None:
    seen: list[str] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.extend(command)
        assert kwargs == {
            "check": False,
            "capture_output": True,
            "timeout_seconds": 1200,
            "label": "TensorRT-LLM engine inspection",
        }
        return subprocess.CompletedProcess(command, 0, json.dumps(_inspection()), "")

    monkeypatch.setattr(example, "run_bounded_command", run)
    digest = "sha256:" + "a" * 64
    assert (
        example._inspect(inputs, digest, digest, "cuda:1", container_engine)
        == _inspection()
    )
    assert seen[seen.index("--network") + 1] == "none"
    assert seen[0] == container_engine
    if container_engine == "docker":
        assert seen[seen.index("--gpus") + 1] == "device=1"
        assert "--device" not in seen
    else:
        assert seen[seen.index("--device") + 1] == "nvidia.com/gpu=1"
        assert "--gpus" not in seen
    assert "--cap-drop=ALL" in seen and "no-new-privileges" in seen
    assert "--read-only" in seen and "--pull=never" in seen
    assert "65532:65532" in seen
    assert f"INVARLOCK_RUNTIME_IMAGE_DIGEST={digest}" in seen
    assert f"type=bind,src={inputs},dst=/resources,readonly" in seen
    assert seen[-6:] == [
        "--context-length",
        "1024",
        "--max-output-tokens",
        "1",
        "--timeout-seconds",
        "300",
    ]


def test_inspect_surfaces_runtime_diagnostic(
    example: Any,
    inputs: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        example,
        "run_bounded_command",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 1, "", "unsupported tokenizer contract"
        ),
    )
    digest = "sha256:" + "a" * 64
    with pytest.raises(RuntimeError, match="unsupported tokenizer contract"):
        example._inspect(inputs, digest, digest, "cuda:0")


def test_inspect_rejects_same_engine_identity(
    example: Any, inputs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _inspection()
    payload["subject"]["artifact_identity_sha256"] = payload["baseline"][  # type: ignore[index]
        "artifact_identity_sha256"
    ]
    monkeypatch.setattr(
        example,
        "run_bounded_command",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, json.dumps(payload), ""
        ),
    )
    digest = "sha256:" + "a" * 64
    with pytest.raises(ValueError, match="must be distinct"):
        example._inspect(inputs, digest, digest, "cuda:0")


@pytest.mark.parametrize(
    "payload",
    (
        "not-json",
        "[]",
        '{"baseline":{},"subject":{}}',
    ),
)
def test_inspect_rejects_malformed_probe_output(
    example: Any,
    inputs: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: str,
) -> None:
    monkeypatch.setattr(
        example,
        "run_bounded_command",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, payload, ""),
    )
    digest = "sha256:" + "a" * 64
    with pytest.raises(ValueError, match="inspection"):
        example._inspect(inputs, digest, digest, "cuda:0")


def test_prepare_closes_request_keys_and_independent_trust(
    example: Any, inputs: Path, tmp_path: Path
) -> None:
    digest = "sha256:" + "a" * 64
    paths = example._prepare(
        inputs,
        tmp_path / "output",
        _inspection(),
        digest,
        ("hf://owner/baseline@rev", "hf://owner/subject@rev"),
    )
    request = yaml.safe_load(paths["request"].read_text(encoding="utf-8"))
    assert request["comparison"]["baseline"]["runtime"]["provider"] == ("tensorrt_llm")
    assert request["comparison"]["subject"]["artifact"]["path"] == ("subject-engine")
    assert request["comparison"]["metric"] == "exact_match"
    trust = json.loads(paths["trust"].read_text(encoding="utf-8"))
    assert trust["anchors"]["baseline_artifact_digest"] == "sha256:" + "1" * 64
    assert trust["anchors"]["subject_runtime_digest"] == digest
    assert trust["anchors"]["schedule_digest"].startswith("sha256:")
    assert stat.S_IMODE(paths["signer"].stat().st_mode) == 0o600
    assert stat.S_IMODE(paths["verifier"].stat().st_mode) == 0o600


def test_prepare_uses_external_keys_and_copies_the_signed_policy(
    example: Any, inputs: Path, tmp_path: Path
) -> None:
    evidence_key = tmp_path / "evidence.pem"
    verifier_key = tmp_path / "verifier.pem"
    example._key(evidence_key)
    example._key(verifier_key)
    trust_root = tmp_path / "trust" / "tensorrt"
    trust_root.parent.mkdir()
    output = tmp_path / "output"
    policy = (inputs / "policy.json").read_bytes()

    paths = example._prepare(
        inputs,
        output,
        _inspection(),
        "sha256:" + "a" * 64,
        ("hf://owner/baseline@rev", "hf://owner/subject@rev"),
        evidence_signing_key=evidence_key,
        verifier_signing_key=verifier_key,
        trust_root=trust_root,
        ephemeral_trust_root=False,
    )

    assert paths["signer"] == evidence_key.resolve()
    assert paths["verifier"] == trust_root / "verifier.pem"
    assert paths["trust"] == trust_root / "trusted-inputs.json"
    assert (trust_root / "policy/acceptance.json").read_bytes() == policy
    assert not (output / "keys").exists()


def test_prepare_rejects_incoherent_or_shared_external_trust(
    example: Any,
    inputs: Path,
    tmp_path: Path,
) -> None:
    common = (
        inputs,
        _inspection(),
        "sha256:" + "a" * 64,
        ("hf://owner/baseline@rev", "hf://owner/subject@rev"),
    )
    key = tmp_path / "shared.pem"
    example._key(key)

    with pytest.raises(ValueError, match="must be supplied together"):
        example._prepare(
            common[0],
            tmp_path / "partial-output",
            *common[1:],
            evidence_signing_key=key,
        )
    with pytest.raises(ValueError, match="cannot use ephemeral mode"):
        example._prepare(
            common[0],
            tmp_path / "mixed-output",
            *common[1:],
            evidence_signing_key=key,
            verifier_signing_key=key,
            trust_root=tmp_path / "mixed-trust",
        )
    with pytest.raises(ValueError, match="caller-owned"):
        example._prepare(
            common[0],
            tmp_path / "missing-output",
            *common[1:],
            ephemeral_trust_root=False,
        )

    trust_root = tmp_path / "trust" / "shared"
    trust_root.parent.mkdir()
    with pytest.raises(ValueError, match="must be distinct"):
        example._prepare(
            common[0],
            tmp_path / "shared-output",
            *common[1:],
            evidence_signing_key=key,
            verifier_signing_key=key,
            trust_root=trust_root,
            ephemeral_trust_root=False,
        )


def test_prepare_refuses_existing_output_and_non_object_policy(
    example: Any, inputs: Path, tmp_path: Path
) -> None:
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="output already exists"):
        example._prepare(
            inputs,
            existing,
            _inspection(),
            "sha256:" + "a" * 64,
            ("baseline", "subject"),
        )

    missing = tmp_path / "missing-output"
    linked = tmp_path / "linked-output"
    linked.symlink_to(missing, target_is_directory=True)
    with pytest.raises(FileExistsError, match="output already exists"):
        example._prepare(
            inputs,
            linked,
            _inspection(),
            "sha256:" + "a" * 64,
            ("baseline", "subject"),
        )
    assert not missing.exists()

    (inputs / "policy.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a JSON object"):
        example._prepare(
            inputs,
            tmp_path / "output",
            _inspection(),
            "sha256:" + "a" * 64,
            ("baseline", "subject"),
        )


@pytest.mark.parametrize(
    "policy",
    (
        '{"resolved_policy":{"metrics":{"exact_match":{}}}}',
        '{"resolved_policy":{"metrics":{"exact_match":{"minimum_side_accuracy":0.39}}}}',
    ),
)
def test_prepare_requires_signed_side_floor(
    example: Any, inputs: Path, tmp_path: Path, policy: str
) -> None:
    (inputs / "policy.json").write_text(policy, encoding="utf-8")
    with pytest.raises(ValueError, match="minimum_side_accuracy"):
        example._prepare(
            inputs,
            tmp_path / "output-floor",
            _inspection(),
            "sha256:" + "a" * 64,
            ("baseline", "subject"),
        )


def test_run_main_rejects_non_cuda_devices(example: Any, tmp_path: Path) -> None:
    assert (
        example.main(
            [
                "--runtime-image",
                "sha256:" + "a" * 64,
                "--resource-root",
                str(tmp_path / "unused"),
                "--baseline-locator",
                "baseline",
                "--subject-locator",
                "subject",
                "--baseline-device",
                "cpu",
            ]
        )
        == 2
    )


def test_run_main_rejects_incoherent_trust_modes(example: Any, tmp_path: Path) -> None:
    common = [
        "--runtime-image",
        "sha256:" + "a" * 64,
        "--resource-root",
        str(tmp_path / "unused"),
        "--baseline-locator",
        "baseline",
        "--subject-locator",
        "subject",
    ]
    key = tmp_path / "key.pem"

    assert example.main([*common, "--evidence-signing-key", str(key)]) == 2
    assert (
        example.main(
            [
                *common,
                "--evidence-signing-key",
                str(key),
                "--verifier-signing-key",
                str(key),
                "--trust-root",
                str(tmp_path / "trust"),
                "--ephemeral-trust-root",
            ]
        )
        == 2
    )
    assert (
        example.main([*common, "--ephemeral-trust-root", "--baseline-device", "cpu"])
        == 2
    )


@pytest.mark.parametrize("container_engine", ["docker", "podman"])
def test_execute_runs_preflight_evaluate_verify_report_with_provider_resources(
    example: Any,
    inputs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    container_engine: str,
) -> None:
    paths = {
        name: tmp_path / name
        for name in ("request", "evidence", "signer", "trust", "receipt", "report")
    }
    report = paths["evidence"] / "reports/evaluation.report.json"
    report.parent.mkdir(parents=True)
    report.write_text(
        '{"baseline":{"mean_score":0.5},'
        '"subject":{"mean_score":0.49},"verdict":"pass"}\n',
        encoding="utf-8",
    )
    paths["receipt"].write_text(
        '{"statement":{"verdict":{"ok":true,"integrity_ok":true,'
        '"policy_verdict":"pass"}}}\n',
        encoding="utf-8",
    )
    paths["report"].write_text("<html>comparison</html>\n", encoding="utf-8")
    calls: list[tuple[list[str], dict[str, str]]] = []

    def run(
        command: list[str], *, check: bool, environment: dict[str, str], **_options: Any
    ) -> subprocess.CompletedProcess[str]:
        assert check
        calls.append((command, environment))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(example, "run_bounded_command", run)
    digest = "sha256:" + "a" * 64
    example._execute(
        inputs, paths, digest, digest, ("cuda:0", "cuda:1"), container_engine
    )
    assert len(calls) == 4
    assert "--preflight" in calls[0][0] and calls[0][0][3] == "evaluate"
    assert "--preflight" not in calls[1][0] and calls[1][0][3] == "evaluate"
    assert calls[2][0][3] == "verify" and "--trust-profile" in calls[2][0]
    assert calls[3][0][3] == "report"
    for command, environment in calls[:2]:
        assert command[command.index("--container-engine") + 1] == container_engine
        assert command[command.index("--baseline-runtime-device") + 1] == "cuda:0"
        assert command[command.index("--subject-runtime-device") + 1] == "cuda:1"
        assert environment["INVARLOCK_TENSORRT_LLM_RESOURCE_ROOT"] == str(inputs)

    report.write_text(
        '{"baseline":{"mean_score":0.39},'
        '"subject":{"mean_score":0.49},"verdict":"pass"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="baseline engine solved fewer"):
        example._execute(
            inputs, paths, digest, digest, ("cuda:0", "cuda:1"), container_engine
        )

    paths["receipt"].unlink()
    with pytest.raises(ValueError, match="missing verified outputs"):
        example._execute(
            inputs, paths, digest, digest, ("cuda:0", "cuda:1"), container_engine
        )

    paths["receipt"].write_text("{}\n", encoding="utf-8")
    report.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid outputs"):
        example._execute(
            inputs, paths, digest, digest, ("cuda:0", "cuda:1"), container_engine
        )


@pytest.mark.parametrize(
    ("report", "receipt", "message"),
    (
        (
            {
                "baseline": {"mean_score": 0.5},
                "subject": {"mean_score": 0.5},
                "verdict": "fail",
            },
            {
                "statement": {
                    "verdict": {
                        "ok": True,
                        "integrity_ok": True,
                        "policy_verdict": "pass",
                    }
                }
            },
            "policy verdict",
        ),
        (
            {
                "baseline": {"mean_score": 0.5},
                "subject": {"mean_score": 0.5},
                "verdict": "pass",
            },
            {"statement": {"verdict": {"ok": False}}},
            "did not verify",
        ),
        (
            {
                "baseline": {"mean_score": 0.5},
                "subject": {"mean_score": 0.1},
                "verdict": "pass",
            },
            {
                "statement": {
                    "verdict": {
                        "ok": True,
                        "integrity_ok": True,
                        "policy_verdict": "pass",
                    }
                }
            },
            "subject engine solved fewer",
        ),
    ),
)
def test_execute_rejects_false_green_transaction_outputs(
    example: Any,
    inputs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    report: dict[str, object],
    receipt: dict[str, object],
    message: str,
) -> None:
    paths = {
        name: tmp_path / name
        for name in ("request", "evidence", "signer", "trust", "receipt", "report")
    }
    report_path = paths["evidence"] / "reports/evaluation.report.json"
    report_path.parent.mkdir(parents=True)
    report_path.write_text(json.dumps(report), encoding="utf-8")
    paths["receipt"].write_text(json.dumps(receipt), encoding="utf-8")
    paths["report"].write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(example, "run_bounded_command", lambda *args, **kwargs: None)
    digest = "sha256:" + "a" * 64
    with pytest.raises(ValueError, match=message):
        example._execute(inputs, paths, digest, digest, ("cuda:0", "cuda:1"))


@pytest.mark.parametrize("container_engine", ["docker", "podman"])
@pytest.mark.parametrize("engine_source", ["cli", "environment"])
def test_main_is_one_inspect_prepare_execute_transaction(
    example: Any,
    inputs: Path,
    monkeypatch: pytest.MonkeyPatch,
    container_engine: str,
    engine_source: str,
) -> None:
    observed: list[str] = []
    selected: list[str] = []
    monkeypatch.setenv(
        "INVARLOCK_CONTAINER_ENGINE",
        container_engine if engine_source == "environment" else "invalid-ignored",
    )
    digest = "sha256:" + "a" * 64
    paths = {name: inputs / name for name in ("evidence", "receipt")}
    monkeypatch.setattr(
        example,
        "_inspect",
        lambda *args: (
            selected.append(args[-1]),
            observed.append("inspect"),
            _inspection(),
        )[-1],
    )
    monkeypatch.setattr(
        example,
        "_prepare",
        lambda *_args, **_kwargs: observed.append("prepare") or paths,
    )
    monkeypatch.setattr(
        example,
        "_execute",
        lambda *args: (selected.append(args[-1]), observed.append("execute")),
    )
    assert (
        example.main(
            [
                "--runtime-image",
                digest,
                "--resource-root",
                str(inputs),
                "--baseline-locator",
                "hf://baseline@rev",
                "--subject-locator",
                "hf://subject@rev",
                "--ephemeral-trust-root",
                *(
                    ["--container-engine", container_engine]
                    if engine_source == "cli"
                    else []
                ),
            ]
        )
        == 0
    )
    assert observed == ["inspect", "prepare", "execute"]
    assert selected == [container_engine, container_engine]


def test_image_probe_uses_core_provider_and_official_runner(
    monkeypatch: pytest.MonkeyPatch, inputs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packages = {
        name: ModuleType(name)
        for name in (
            "invarlock.runtime_providers._tensorrt_llm_execution",
            "invarlock.runtime_providers.tensorrt_llm",
            "invarlock.runtime_providers.tensorrt_llm_session",
        )
    }

    class Bindings:
        def __init__(self, **values: Any) -> None:
            self.__dict__.update(values)

    class Provider:
        def inspect_runtime_spec(self, bindings: Any, **settings: Any) -> Any:
            role = bindings.engine_bundle_path.name.split("-", 1)[0]
            return SimpleNamespace(model_id=role, settings=settings)

        def identify_artifact(self, spec: Any) -> Any:
            return spec

    packages[
        "invarlock.runtime_providers._tensorrt_llm_execution"
    ].official_tensorrt_llm_runner_path = lambda: Path("/runner")  # type: ignore[attr-defined]
    packages["invarlock.runtime_providers.tensorrt_llm"].TensorRTLLMProvider = Provider  # type: ignore[attr-defined]
    packages[
        "invarlock.runtime_providers.tensorrt_llm_session"
    ].TensorRTLLMRuntimeBindings = Bindings  # type: ignore[attr-defined]
    for name, module in packages.items():
        monkeypatch.setitem(sys.modules, name, module)
    import invarlock.runtime_security_helpers as security

    monkeypatch.setattr(security, "strict_container_boundary_present", lambda: True)
    monkeypatch.setattr(
        "invarlock.core.runtime_provider.artifact_identity_sha256",
        lambda _value: "7" * 64,
    )
    digest = "sha256:" + "a" * 64
    monkeypatch.setenv("INVARLOCK_CONTAINER_EXECUTION", "1")
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE", digest)
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_DIGEST", digest)
    helper = _load(
        "tensorrt_integration_inspect",
        Path(__file__).resolve().parents[2]
        / "examples/integrations/tensorrt-llm/engine_inspect.py",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "engine_inspect.py",
            "--resource-root",
            str(inputs),
            "--context-length",
            "128",
            "--max-output-tokens",
            "2",
            "--timeout-seconds",
            "30",
        ],
    )
    helper.main()
    output = json.loads(capsys.readouterr().out)
    assert output["baseline"]["model_id"] == "baseline"
    assert output["subject"]["model_id"] == "subject"

    monkeypatch.setattr(helper, "strict_container_boundary_present", lambda: False)
    with pytest.raises(SystemExit, match="container boundary"):
        helper.main()
    monkeypatch.setattr(helper, "strict_container_boundary_present", lambda: True)
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE", "runtime:mutable")
    with pytest.raises(SystemExit, match="authenticated digest"):
        helper.main()


def test_showcase_workspace_download_and_input_materialization(
    showcase: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = showcase._create_workspace(tmp_path / "showcase")
    assert paths.workspace == tmp_path / "showcase"
    with pytest.raises(FileExistsError, match="already exists"):
        showcase._create_workspace(paths.workspace)

    real_parent = tmp_path / "real-parent"
    real_parent.mkdir()
    alias_parent = tmp_path / "alias-parent"
    alias_parent.symlink_to(real_parent, target_is_directory=True)
    canonical = showcase._create_workspace(alias_parent / "canonical-showcase")
    assert canonical.workspace == real_parent / "canonical-showcase"

    def download(**arguments: Any) -> str:
        destination = Path(arguments["local_dir"])
        destination.mkdir()
        (destination / "model.safetensors").write_bytes(b"weights")
        return str(destination)

    monkeypatch.setattr(showcase, "snapshot_download", download)
    model = showcase._download(paths)
    assert model == paths.models / "qwen3-0.6b"
    assert (model / "model.safetensors").stat().st_mode & 0o777 == 0o644

    monkeypatch.setattr(
        showcase,
        "snapshot_download",
        lambda **_arguments: str(tmp_path),
    )
    with pytest.raises(RuntimeError, match="unexpected destination"):
        showcase._download(paths)

    class Tokenizer:
        expected = ""

        def __call__(self, value: str, **_kwargs: Any) -> dict[str, list[int]]:
            self.expected = value
            return {"input_ids": [1]}

        def decode(self, _ids: list[int], **_kwargs: Any) -> str:
            return self.expected

    tokenizer = Tokenizer()
    for role in showcase._VARIANTS:
        directory = paths.work / role
        directory.mkdir()
        (directory / f"{role}.tokenizer-contract.json").write_bytes(b"same")
    showcase._prepare_inputs(paths, tokenizer=tokenizer)
    records = (
        (paths.resources / "records.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert len(records) == 102
    parsed_records = [json.loads(record) for record in records]
    assert len({record["id"] for record in parsed_records}) == 102
    assert len({record["prompt"] for record in parsed_records}) == 102
    assert all(record["expected"].startswith(" ") for record in parsed_records)
    policy = json.loads((paths.resources / "policy.json").read_text())
    assert (
        policy["resolved_policy"]["metrics"]["exact_match"]["minimum_record_count"]
        == 102
    )
    assert policy["resolved_policy"]["metrics"]["exact_match"] == {
        "delta_min_pp": -10.0,
        "maximum_interval_width_pp": 20.0,
        "minimum_record_count": 102,
        "minimum_side_accuracy": 0.40,
    }
    (paths.work / "subject/subject.tokenizer-contract.json").write_bytes(b"other")
    with pytest.raises(RuntimeError, match="share one tokenizer"):
        showcase._prepare_inputs(paths, tokenizer=tokenizer)


def test_showcase_default_workspace_and_record_shape_fail_closed(
    showcase: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generated = tmp_path / "generated"
    generated.mkdir()
    monkeypatch.setattr(showcase.tempfile, "mkdtemp", lambda **_kwargs: str(generated))
    paths = showcase._create_workspace(None)
    assert paths.workspace == generated

    for role in showcase._VARIANTS:
        directory = paths.work / role
        directory.mkdir()
        (directory / f"{role}.tokenizer-contract.json").write_bytes(b"same")

    monkeypatch.setattr(showcase.json, "loads", lambda _payload: [])
    with pytest.raises(RuntimeError, match="must contain 102 records"):
        showcase._prepare_inputs(paths, tokenizer=object())

    monkeypatch.setattr(showcase.json, "loads", lambda _payload: [{}] * 102)
    with pytest.raises(RuntimeError, match="preserve its leading space"):
        showcase._prepare_inputs(paths, tokenizer=object())


def test_showcase_rejects_non_lossless_exact_match_targets(
    showcase: Any, tmp_path: Path
) -> None:
    paths = showcase._create_workspace(tmp_path / "showcase")
    for role in showcase._VARIANTS:
        directory = paths.work / role
        directory.mkdir()
        (directory / f"{role}.tokenizer-contract.json").write_bytes(b"same")

    class Tokenizer:
        def __call__(self, _value: str, **_kwargs: Any) -> dict[str, list[int]]:
            return {"input_ids": [1, 2]}

        def decode(self, _ids: list[int], **_kwargs: Any) -> str:
            return " other"

    with pytest.raises(RuntimeError, match="losslessly decoded token"):
        showcase._prepare_inputs(paths, tokenizer=Tokenizer())


def test_showcase_policy_accepts_moderate_discordance_at_102_records() -> None:
    from invarlock.paired_exact_match import paired_exact_match_statistics

    baseline = [True] * 40 + [True] * 10 + [False] * 12 + [False] * 40
    subject = [True] * 40 + [False] * 10 + [True] * 12 + [False] * 40
    statistics = paired_exact_match_statistics(baseline, subject)

    interval = statistics.effect_size_confidence_interval
    assert interval.lower_pp >= -10.0
    assert interval.upper_pp - interval.lower_pp <= 20.0


def test_showcase_policy_rejects_high_discordance_at_102_records() -> None:
    from invarlock.paired_exact_match import paired_exact_match_statistics

    baseline = [True] * 26 + [True] * 25 + [False] * 25 + [False] * 26
    subject = [True] * 26 + [False] * 25 + [True] * 25 + [False] * 26
    interval = paired_exact_match_statistics(
        baseline, subject
    ).effect_size_confidence_interval

    assert interval.upper_pp - interval.lower_pp > 20.0


@pytest.mark.parametrize("container_engine", ["docker", "podman"])
def test_showcase_container_build_and_transaction_commands(
    showcase: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    container_engine: str,
) -> None:
    paths = showcase._create_workspace(tmp_path / "showcase")
    (paths.models / "qwen3-0.6b").mkdir()
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def run(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        calls.append((command, options))
        if "--engine" in command:
            mount = next(value for value in command if ",dst=/work" in value)
            engine = (
                Path(mount.removeprefix("type=bind,src=").split(",dst=/work", 1)[0])
                / "engine"
            )
            engine.mkdir()
            (engine / "config.json").write_text("{}\n", encoding="utf-8")
            (engine / "rank0.engine").write_bytes(b"engine")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(showcase, "run_bounded_command", run)
    monkeypatch.setattr(showcase.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(showcase.os, "getegid", lambda: 1000)
    digest = "sha256:" + "a" * 64
    showcase._container_build(
        paths,
        role="baseline",
        device="1",
        image=digest,
        container_engine=container_engine,
    )
    command = calls[-1][0]
    assert stat.S_IMODE((paths.work / "baseline").stat().st_mode) == 0o700
    assert command[command.index("--user") + 1] == "1000:1000"
    assert command[0] == container_engine
    if container_engine == "docker":
        assert command[command.index("--gpus") + 1] == "device=1"
        assert "--device" not in command and "--userns=keep-id" not in command
    else:
        assert command[command.index("--device") + 1] == "nvidia.com/gpu=1"
        assert "--gpus" not in command and "--userns=keep-id" in command
    assert "--cap-drop=ALL" in command and "no-new-privileges" in command
    assert "--pull=never" in command
    work_mount = f"type=bind,src={paths.work / 'baseline'},dst=/work"
    if container_engine == "podman":
        assert work_mount + ",relabel=shared" in command
    else:
        assert work_mount in command
    assert all(
        "relabel=" not in value or value == work_mount + ",relabel=shared"
        for value in command
    )
    assert "label=disable" not in command
    assert not any("relabel=private" in value for value in command)
    assert "--network" in command and "none" in command
    assert "LD_LIBRARY_PATH=/usr/local/tensorrt/lib" in command
    assert command[command.index("--engine") + 1] == "/work/engine"
    assert all("dst=/resources" not in value for value in command)
    assert (paths.resources / "baseline-engine/rank0.engine").read_bytes() == b"engine"
    assert not (paths.work / "baseline/engine").exists()
    assert command[command.index("--quantization") + 1] == "none"

    showcase._container_build(
        paths,
        role="subject",
        device="2",
        image=digest,
        container_engine=container_engine,
    )
    subject = calls[-1][0]
    assert subject[subject.index("--quantization") + 1] == "fp8"
    assert subject[subject.index("--calibration-records") + 1] == (
        "/example/records.json"
    )
    with pytest.raises(ValueError, match="nonnegative"):
        showcase._container_build(
            paths,
            role="subject",
            device="cuda:1",
            image=digest,
            container_engine=container_engine,
        )

    showcase._run_transaction(
        paths,
        image=digest,
        devices=("0", "1"),
        container_engine=container_engine,
        evidence_signing_key=tmp_path / "evidence.pem",
        verifier_signing_key=tmp_path / "verifier.pem",
        trust_root=tmp_path / "trust",
    )
    transaction, options = calls[-1]
    assert transaction[1].endswith("tensorrt-llm/run.py")
    assert transaction[transaction.index("--baseline-device") + 1] == "cuda:0"
    assert transaction[transaction.index("--subject-device") + 1] == "cuda:1"
    assert options["environment"]["INVARLOCK_CONTAINER_ENGINE"] == container_engine
    assert transaction[transaction.index("--container-engine") + 1] == container_engine
    for flag, path in (
        ("--evidence-signing-key", tmp_path / "evidence.pem"),
        ("--verifier-signing-key", tmp_path / "verifier.pem"),
        ("--trust-root", tmp_path / "trust"),
    ):
        assert transaction[transaction.index(flag) + 1] == str(path)
        assert all(str(path) not in str(command) for command, _ in calls[:-1])
    assert "--ephemeral-trust-root" not in transaction


@pytest.mark.parametrize("container_engine", ["docker", "podman"])
def test_showcase_container_build_uses_unprivileged_identity_when_host_is_root(
    showcase: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    container_engine: str,
) -> None:
    paths = showcase._create_workspace(tmp_path / "showcase-root")
    (paths.models / "qwen3-0.6b").mkdir()
    ownership: list[tuple[Path, int, int]] = []
    commands: list[list[str]] = []
    monkeypatch.setattr(showcase.os, "geteuid", lambda: 0)
    monkeypatch.setattr(showcase.os, "getegid", lambda: 0)
    monkeypatch.setattr(
        showcase.os,
        "chown",
        lambda path, uid, gid: ownership.append((Path(path), uid, gid)),
    )

    def run(command: list[str], **_options: Any) -> None:
        commands.append(command)
        assert command[command.index("--engine") + 1] == "/work/engine"
        assert all("dst=/resources" not in value for value in command)
        assert stat.S_IMODE(paths.resources.stat().st_mode) == 0o755
        assert not (paths.resources / "baseline-engine").exists()
        engine = paths.work / "baseline/engine"
        assert not engine.exists()
        engine.mkdir()
        (engine / "config.json").write_text("{}\n", encoding="utf-8")
        (engine / "rank0.engine").write_bytes(b"engine")

    monkeypatch.setattr(showcase, "run_bounded_command", run)

    showcase._container_build(
        paths,
        role="baseline",
        device="0",
        image="sha256:" + "a" * 64,
        container_engine=container_engine,
    )

    assert commands[0][0] == container_engine
    work_mount = f"type=bind,src={paths.work / 'baseline'},dst=/work"
    assert (
        work_mount + (",relabel=shared" if container_engine == "podman" else "")
    ) in commands[0]
    assert "--userns=keep-id" not in commands[0]
    assert commands[0][commands[0].index("--user") + 1] == "65532:65532"
    assert ownership == [
        (paths.work, 65532, 65532),
        (paths.work / "baseline", 65532, 65532),
    ]
    assert (paths.resources / "baseline-engine/rank0.engine").read_bytes() == b"engine"
    assert not (paths.work / "baseline/engine").exists()


@pytest.mark.parametrize("existing", ["directory", "dangling_symlink"])
def test_showcase_container_build_preserves_existing_destination(
    showcase: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: str
) -> None:
    paths = showcase._create_workspace(tmp_path / "showcase-existing")
    destination = paths.resources / "baseline-engine"
    if existing == "directory":
        destination.mkdir()
    else:
        destination.symlink_to(tmp_path / "missing")
    monkeypatch.setattr(
        showcase,
        "run_bounded_command",
        lambda *_args, **_kwargs: pytest.fail("existing output must prevent the build"),
    )

    with pytest.raises(FileExistsError, match="engine output already exists"):
        showcase._container_build(
            paths,
            role="baseline",
            device="0",
            image="sha256:" + "a" * 64,
            container_engine="docker",
        )
    assert not (paths.work / "baseline").exists()
    assert showcase.os.path.lexists(destination)


@pytest.mark.parametrize(
    "invalid",
    ["failed", "missing", "symlink", "incomplete", "linked_file", "collision"],
)
def test_showcase_container_build_does_not_publish_invalid_output(
    showcase: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    paths = showcase._create_workspace(tmp_path / "showcase-invalid")
    monkeypatch.setattr(showcase.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(showcase.os, "getegid", lambda: 1000)
    destination = paths.resources / "baseline-engine"

    def run(command: list[str], **_options: Any) -> None:
        engine = paths.work / "baseline/engine"
        if invalid == "missing":
            return
        if invalid == "symlink":
            engine.symlink_to(paths.resources, target_is_directory=True)
            return
        engine.mkdir()
        (engine / "config.json").write_text("{}\n", encoding="utf-8")
        if invalid == "failed":
            raise subprocess.CalledProcessError(1, command)
        if invalid == "incomplete":
            return
        if invalid == "linked_file":
            (engine / "rank0.engine").symlink_to(engine / "config.json")
            return
        (engine / "rank0.engine").write_bytes(b"engine")
        destination.mkdir()
        (destination / "preserve").write_bytes(b"existing")

    monkeypatch.setattr(showcase, "run_bounded_command", run)
    expected_error = (
        subprocess.CalledProcessError
        if invalid == "failed"
        else FileExistsError
        if invalid == "collision"
        else RuntimeError
    )
    with pytest.raises(expected_error):
        showcase._container_build(
            paths,
            role="baseline",
            device="0",
            image="sha256:" + "a" * 64,
            container_engine="docker",
        )
    if invalid == "collision":
        assert [path.name for path in destination.iterdir()] == ["preserve"]
        assert (destination / "preserve").read_bytes() == b"existing"
    else:
        assert not showcase.os.path.lexists(destination)


@pytest.mark.parametrize("container_engine", ["docker", "podman"])
def test_showcase_main_runs_two_downloads_and_builds(
    showcase: Any,
    showcase_trust: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    container_engine: str,
) -> None:
    monkeypatch.setenv("INVARLOCK_CONTAINER_ENGINE", container_engine)
    paths = showcase._create_workspace(tmp_path / "prepared")
    events: list[str] = []
    transaction_values: dict[str, Any] = {}
    monkeypatch.setattr(showcase, "_require_committed_checkout", lambda _root: "c" * 40)
    monkeypatch.setattr(showcase, "_create_workspace", lambda _value: paths)
    monkeypatch.setattr(
        showcase,
        "_download",
        lambda _paths: events.append("download"),
    )
    monkeypatch.setattr(
        showcase,
        "_runtime_image",
        lambda **_arguments: ("sha256:" + "a" * 64,) * 2,
    )
    monkeypatch.setattr(
        showcase,
        "_container_build",
        lambda _paths, **values: events.append(f"build-{values['role']}"),
    )
    monkeypatch.setattr(
        showcase, "_prepare_inputs", lambda _paths: events.append("inputs")
    )
    monkeypatch.setattr(
        showcase,
        "_run_transaction",
        lambda _paths, **values: (
            transaction_values.update(values),
            events.append("transaction"),
        ),
    )
    assert (
        showcase.main(["--workspace", str(tmp_path / "ignored"), *showcase_trust]) == 0
    )
    assert transaction_values["container_engine"] == container_engine
    assert transaction_values["evidence_signing_key"] == Path(showcase_trust[1])
    assert transaction_values["verifier_signing_key"] == Path(showcase_trust[3])
    assert transaction_values["trust_root"] == Path(showcase_trust[5])
    assert events[0] == "download"
    assert set(events[1:3]) == {"build-baseline", "build-subject"}
    assert events[-2:] == ["inputs", "transaction"]
    assert "Complete TensorRT-LLM" in capsys.readouterr().out

    assert showcase.main(["--baseline-device", "0", "--subject-device", "0"]) == 2
    assert "distinct GPU" in capsys.readouterr().err
    monkeypatch.setattr(
        showcase,
        "_runtime_image",
        lambda **_arguments: ("sha256:" + "a" * 64, "sha256:" + "b" * 64),
    )
    (paths.workspace / "runtime-build").rmdir()
    assert showcase.main(showcase_trust) == 2
    assert "not immutable" in capsys.readouterr().err


@pytest.mark.parametrize(
    "invalid",
    [
        "missing",
        "incomplete",
        "malformed",
        "same_key",
        "symlink",
        "existing_trust",
        "inside_workspace",
    ],
)
def test_showcase_authenticates_caller_trust_before_download_or_gpu_build(
    showcase: Any,
    showcase_trust: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid: str,
) -> None:
    paths = showcase._create_workspace(tmp_path / "workspace")
    monkeypatch.setattr(showcase, "_require_committed_checkout", lambda _root: "c" * 40)
    monkeypatch.setattr(showcase, "_create_workspace", lambda _value: paths)
    monkeypatch.setattr(
        showcase,
        "_download",
        lambda _paths: pytest.fail("invalid trust reached download"),
    )
    monkeypatch.setattr(
        showcase,
        "_runtime_image",
        lambda **_kwargs: pytest.fail("invalid trust reached image build"),
    )
    args = list(showcase_trust)
    if invalid == "missing":
        args = []
    elif invalid == "incomplete":
        args = args[:2]
    elif invalid == "malformed":
        Path(args[1]).write_text("invalid private key")
    elif invalid == "same_key":
        Path(args[3]).write_bytes(Path(args[1]).read_bytes())
    elif invalid == "symlink":
        alias = tmp_path / "alias.pem"
        alias.symlink_to(args[1])
        args[1] = str(alias)
    elif invalid == "existing_trust":
        Path(args[5]).mkdir()
    else:
        local = paths.workspace / "evidence.pem"
        local.write_bytes(Path(args[1]).read_bytes())
        args[1] = str(local)
    assert showcase.main(args) == 2


def test_showcase_rejects_dirty_source_before_downloads(
    showcase: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    downloads: list[str] = []
    monkeypatch.setattr(
        showcase,
        "_require_committed_checkout",
        lambda _root: (_ for _ in ()).throw(RuntimeError("tracked source is dirty")),
    )
    monkeypatch.setattr(
        showcase,
        "_download",
        lambda _paths: downloads.append("download"),
    )

    assert showcase.main([]) == 2
    assert downloads == []
    assert "tracked source is dirty" in capsys.readouterr().err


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


@pytest.mark.parametrize("module_name", ["example", "showcase"])
def test_tensorrt_rejects_invalid_engine_environment_before_work(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    inputs: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = request.getfixturevalue(module_name)
    monkeypatch.setenv("INVARLOCK_CONTAINER_ENGINE", "unsupported")
    monkeypatch.setattr(
        module,
        "run_bounded_command",
        lambda *_a, **_kw: pytest.fail("invalid engine reached subprocess"),
    )
    arguments = (
        []
        if module_name == "showcase"
        else [
            "--runtime-image",
            "sha256:" + "a" * 64,
            "--resource-root",
            str(inputs),
            "--baseline-locator",
            "baseline",
            "--subject-locator",
            "subject",
            "--ephemeral-trust-root",
        ]
    )
    assert module.main(arguments) == 2
    assert "container engine must be docker or podman" in capsys.readouterr().err


def test_tensorrt_helpers_reject_unknown_engine_before_launch(
    example: Any,
    showcase: Any,
    inputs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for module in (example, showcase):
        monkeypatch.setattr(
            module,
            "run_bounded_command",
            lambda *_a, **_kw: pytest.fail("invalid engine reached subprocess"),
        )
    digest = "sha256:" + "a" * 64
    with pytest.raises(ValueError, match="container engine"):
        example._inspect(inputs, digest, digest, "cuda:0", "unknown")
    with pytest.raises(ValueError, match="container engine"):
        example._execute(inputs, {}, digest, digest, ("cuda:0", "cuda:1"), "unknown")
    paths = showcase._create_workspace(tmp_path / "invalid-engine")
    with pytest.raises(ValueError, match="container engine"):
        showcase._container_build(
            paths, role="baseline", device="0", image=digest, container_engine="unknown"
        )
    assert not (paths.work / "baseline").exists()


@pytest.mark.parametrize("failure", ["unavailable", "cdi", "timeout", "output_limit"])
def test_prepared_engine_failure_never_falls_back_or_publishes(
    example: Any,
    inputs: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: str,
) -> None:
    calls: list[list[str]] = []

    def run(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if failure == "cdi":
            return subprocess.CompletedProcess(
                command, 1, "", "unresolvable CDI device nvidia.com/gpu=0"
            )
        raise RuntimeError(f"engine inspection {failure}")

    monkeypatch.setattr(example, "run_bounded_command", run)
    monkeypatch.setattr(
        example,
        "_prepare",
        lambda *_a, **_kw: pytest.fail("failed inspection published outputs"),
    )
    assert (
        example.main(
            [
                "--container-engine",
                "podman",
                "--runtime-image",
                "sha256:" + "a" * 64,
                "--resource-root",
                str(inputs),
                "--baseline-locator",
                "baseline",
                "--subject-locator",
                "subject",
                "--ephemeral-trust-root",
            ]
        )
        == 2
    )
    assert len(calls) == 1 and calls[0][0] == "podman"
    assert "FAIL" in capsys.readouterr().err
    assert not (inputs / example._REQUEST).exists()
    assert not (inputs / example._EVIDENCE).exists()
