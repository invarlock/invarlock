"""Conformance for the hardware-independent part of the offline provider."""

import json
import sys
from dataclasses import replace

import pytest

from invarlock.core.registry import CoreRegistry
from invarlock.core.runtime_provider import ModelRuntimeSpec
from invarlock.workflows.contracts import digest


def configuration(root):
    from invarlock.runtime_providers.vllm_offline import identify

    for name in ("tokenizer", "tokenizer_config", "config"):
        (root / f"{name}.json").write_text("{}")
    (root / "model.safetensors").write_bytes(b"fixture")
    bindings = identify(root)
    profile = {
        "provider": "vllm_offline",
        "model": "test",
        "revision": "a" * 40,
        "artifact": bindings["artifact"],
        "context": 4096,
        "batch_size": 4,
        "batch_tokens": 8192,
        "seed": 1,
        "output": 80,
        "settings": {
            "image": "approved/image@sha256:" + "a" * 64,
            "wheel": digest("wheel"),
            "backend": "1.2.3",
            "device": "example",
            "precision": "bf16",
            "tokenizer": bindings["tokenizer"],
            "chat_template": digest("template"),
            "cache": True,
            "stop_ids": [],
            "strict": False,
            "memory_fraction": 0.8,
            "parser": "json-call-v1",
            "reasoning": "disabled",
        },
    }
    return ModelRuntimeSpec(
        "vllm_offline",
        "test",
        {
            "profile": json.dumps(profile),
            "batch_size": 4,
            "context_length": 4096,
            "seed": 1,
            "timeout_seconds": 60,
            "max_output_tokens": 80,
        },
    )


def test_discovery_and_local_artifact_rejection(tmp_path):
    p = CoreRegistry().get_runtime_provider("vllm_offline")
    assert p.capabilities().metrics == ("exact_match",)
    assert "vllm" not in sys.modules
    spec = configuration(tmp_path)
    assert p.authenticate_artifact(spec, tmp_path) == p.identify_artifact(spec)
    with pytest.raises(ValueError, match="batch_size.*1 to 64"):
        p.validate_config(replace(spec, settings={**spec.settings, "batch_size": 65}))
    for k, v in [("url", "https://example.invalid"), ("seed", 2), ("batch_size", 1)]:
        with pytest.raises(ValueError):
            p.validate_config(replace(spec, settings={**spec.settings, k: v}))
    for name in ("tokenizer.json", "model.safetensors"):
        target = tmp_path / name
        saved = target.read_bytes()
        target.write_bytes(b"changed")
        with pytest.raises(ValueError):
            p.authenticate_artifact(spec, tmp_path)
        target.write_bytes(saved)


def test_native_scoring_and_receipt_binding(tmp_path):
    import hashlib
    from types import SimpleNamespace

    from invarlock.core.runtime_provider import (
        EvaluationBatch,
        EvaluationInputPart,
        EvaluationRecord,
        evaluation_input_parts_sha256,
    )
    from invarlock.runtime_provider_evidence import (
        decode_runtime_provider_receipt,
        encode_runtime_provider_receipt,
        runtime_request_binding_errors,
    )
    from invarlock.runtime_providers.vllm_provider import _Session

    spec = configuration(tmp_path)
    model = json.loads(spec.settings["profile"])

    closed = []

    class Engine:
        receipt = {**model["settings"], "cuda": "fixture"}
        tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(text.encode()))

        def generate_tokens(self, ids, op):
            assert op == "generate"
            return [{"text": bytes(row).decode().upper()} for row in ids]

        def close(self):
            closed.append(True)

    def record(text):
        part = EvaluationInputPart(
            kind="text",
            role="prompt",
            text=text,
            sha256=hashlib.sha256(text.encode()).hexdigest(),
        )
        return EvaluationRecord(
            text, text, evaluation_input_parts_sha256((part,)), (part,)
        )

    session = _Session(spec, model, Engine())
    with pytest.raises(RuntimeError):
        session.runtime_receipt()
    for inputs in (["a", "b", "c"], ["b", "a", "c"]):
        batch = EvaluationBatch("a" * 64, tuple(map(record, inputs)))
        assert [x.output_text for x in session.score(batch).records] == [
            s.upper() for s in inputs
        ]
    receipt = decode_runtime_provider_receipt(
        encode_runtime_provider_receipt(session.runtime_receipt())
    )

    def errors(r):
        return runtime_request_binding_errors(
            provider_name=spec.provider_name,
            settings=spec.settings,
            artifact_identity=receipt.artifact_identity,
            receipt=r,
        )

    assert not errors(receipt)
    assert errors(replace(receipt, backend=replace(receipt.backend, version="other")))
    assert errors(replace(receipt, device=replace(receipt.device, device_name="other")))
    assert errors(replace(receipt, outer_image_digest="sha256:" + "b" * 64))
    with pytest.raises(ValueError):
        session.score(EvaluationBatch("b" * 64, (record("z" * 4096),)))
    session.close()
    session.close()
    assert closed == [True]
    with pytest.raises(ValueError):
        session.score(batch)


@pytest.mark.gpu
@pytest.mark.manual
def test_real_offline_generation(tmp_path):
    import os
    from pathlib import Path

    from invarlock.workflows import collect, preflight
    from invarlock.workflows.contracts import read

    if "INVARLOCK_OFFLINE_CANARY" not in os.environ:
        pytest.skip("requires an explicitly authorized local canary")
    root = Path(os.environ["INVARLOCK_OFFLINE_CANARY"])
    plan, trust, key = root / "plan.json", root / "trust.json", root / "signing.pem"
    assert read(plan)["baseline"]["provider"] == "vllm_offline"
    assert preflight(plan, trust)["sessions"] == 28
    assert collect(plan, trust, key, tmp_path / "journal", "baseline")["complete"]


def test_authenticated_precision_and_scales(tmp_path):
    torch = pytest.importorskip("torch")
    storage = pytest.importorskip("safetensors.torch")

    from invarlock.runtime_providers.vllm_offline import authenticate, identify

    spec = configuration(tmp_path)
    model = json.loads(spec.settings["profile"])
    tensors = {"norm.weight": torch.ones(8, dtype=torch.bfloat16)}
    config = {"dtype": "bfloat16"}

    def refresh():
        storage.save_file(tensors, tmp_path / "model.safetensors")
        (tmp_path / "config.json").write_text(json.dumps(config))
        bindings = identify(tmp_path)
        model["artifact"] = bindings["artifact"]
        model["settings"]["tokenizer"] = bindings["tokenizer"]

    refresh()
    original = authenticate(tmp_path, model)
    model["settings"]["precision"] = "fp8"
    with pytest.raises(ValueError, match="quantization"):
        authenticate(tmp_path, model)
    config["quantization_config"] = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
    }
    tensors["layer.weight"] = torch.zeros((128, 128), dtype=torch.float8_e4m3fn)
    refresh()
    with pytest.raises(ValueError, match="scale"):
        authenticate(tmp_path, model)
    tensors["layer.weight_scale_inv"] = torch.ones((1, 1))
    refresh()
    assert authenticate(tmp_path, model)["tensor_types"] != original["tensor_types"]
    for invalid in (
        torch.ones((2, 1)),
        torch.ones((1, 1), dtype=torch.int32),
        torch.ones((0, 1)),
    ):
        tensors["layer.weight_scale_inv"] = invalid
        refresh()
        with pytest.raises(ValueError, match="scale"):
            authenticate(tmp_path, model)
    tensors["layer.weight_scale_inv"] = torch.ones((1, 1))
    config["quantization_config"].update(fmt="e4m3", activation_scheme="dynamic")
    tensors["layer.weight_scale_inv"] = torch.ones((1, 1), dtype=torch.bfloat16)
    refresh()
    with pytest.raises(ValueError, match="scale"):
        authenticate(tmp_path, model)
    model["settings"]["fp8_scale_dtype"] = "bf16"
    assert authenticate(tmp_path, model)["tensor_types"] != original["tensor_types"]
    for invalid in (
        torch.ones((1, 1)),
        torch.ones((1, 1), dtype=torch.float16),
        *(
            torch.full((1, 1), v, dtype=torch.bfloat16)
            for v in (0, -1, float("inf"), float("nan"))
        ),
    ):
        tensors["layer.weight_scale_inv"] = invalid
        refresh()
        with pytest.raises(ValueError, match="scale"):
            authenticate(tmp_path, model)
    tensors["layer.weight_scale_inv"] = torch.ones((1, 1), dtype=torch.bfloat16)
    tensors["orphan.weight_scale_inv"] = torch.ones((1, 1), dtype=torch.bfloat16)
    refresh()
    with pytest.raises(ValueError, match="scale"):
        authenticate(tmp_path, model)
    del tensors["orphan.weight_scale_inv"]
    config["quantization_config"].pop("weight_block_size")
    refresh()
    with pytest.raises(ValueError, match="block"):
        authenticate(tmp_path, model)
    for invalid_block in ([0, 128], [True, 128], [128], None):
        config["quantization_config"]["weight_block_size"] = invalid_block
        refresh()
        with pytest.raises(ValueError, match="block"):
            authenticate(tmp_path, model)
    config["auto_map"] = {"custom": "unsupported"}
    refresh()
    with pytest.raises(ValueError, match="remote"):
        authenticate(tmp_path, model)


def test_profile_rejects_unbounded_or_floating_inputs(tmp_path):
    from invarlock.core.runtime_provider import offline_profile

    spec = configuration(tmp_path)
    p = CoreRegistry().get_runtime_provider("vllm_offline")
    local = json.loads(spec.settings["profile"])
    local["settings"]["image"] = "sha256:" + "b" * 64
    with pytest.raises(ValueError):
        offline_profile.decode({**spec.settings, "profile": json.dumps(local)})
    for raw in (None, "{}", "x" * 16385):
        with pytest.raises(ValueError):
            offline_profile.decode({**spec.settings, "profile": raw})
    with pytest.raises(ValueError):
        p.validate_config(replace(spec, model_id="other"))
    model = json.loads(spec.settings["profile"])
    for override in (
        {"revision": "latest"},
        {"context": 60},
        {"settings": {**model["settings"], "strict": True}},
    ):
        with pytest.raises(ValueError):
            offline_profile.validate_model({**model, **override})


@pytest.fixture
def offline_backend(tmp_path, monkeypatch):
    """Set up in-memory backend modules and an isolated worker environment."""
    from types import SimpleNamespace as Obj

    from invarlock.runtime_providers import vllm_offline as lib

    spec = configuration(tmp_path)
    model = json.loads(spec.settings["profile"])
    conf = model["settings"]
    marker = tmp_path / "marker"
    marker.write_text(conf["wheel"])
    monkeypatch.setattr(lib, "Path", lambda _: marker)
    monkeypatch.setattr(
        lib, "os", Obj(environ={"HF_HUB_OFFLINE": "1"}, listdir=lambda _: ["lo"])
    )
    monkeypatch.setattr(
        lib, "authenticate", lambda root, m: {"artifact": m["artifact"]}
    )
    tokenizer = Obj(
        chat_template="template",
        apply_chat_template=lambda messages, **options: messages[0]["content"],
        encode=lambda x, **opts: list(x.encode()),
    )
    runtime = Obj(
        speculative_config=None,
        model_config=Obj(
            dtype="bf16", quantization=None, max_model_len=model["context"]
        ),
        cache_config=Obj(enable_prefix_caching=True, gpu_memory_utilization=0.8),
        scheduler_config=Obj(max_num_seqs=4, max_num_batched_tokens=8192),
        parallel_config=Obj(world_size=1),
    )
    choice = Obj(text="done", token_ids=[1], finish_reason="stop")

    def generate(inputs, sampling, use_tqdm):
        assert sampling.temperature == 0 and not use_tqdm
        return [
            Obj(
                prompt_token_ids=item["prompt_token_ids"],
                finished=True,
                outputs=[choice],
            )
            for item in inputs
        ]

    calls = []
    core = Obj(shutdown=lambda: calls.append("shutdown"))

    def engine(**args):
        assert args["load_format"] == "safetensors" and not args["trust_remote_code"]
        return Obj(
            llm_engine=Obj(vllm_config=runtime, engine_core=core), generate=generate
        )

    modules = {
        "transformers": Obj(
            AutoTokenizer=Obj(from_pretrained=lambda *a, **kw: tokenizer)
        ),
        "vllm": Obj(__version__=conf["backend"], LLM=engine, SamplingParams=Obj),
        "vllm.inputs": Obj(TokensPrompt=Obj(__annotations__={"cache_salt": str})),
        "vllm.distributed.parallel_state": Obj(
            cleanup_dist_env_and_memory=lambda: calls.append("partial")
        ),
        "vllm.envs": Obj(VLLM_DEEP_GEMM_WARMUP="skip"),
        "torch": Obj(
            __version__="fixture",
            bfloat16="bf16",
            version=Obj(cuda="fixture"),
            cuda=Obj(
                get_device_name=lambda _: conf["device"],
                device_count=lambda: 1,
                get_device_properties=lambda _: Obj(total_memory=1024),
            ),
        ),
    }
    monkeypatch.setattr(lib, "importlib", Obj(import_module=modules.__getitem__))
    return spec, model, modules, runtime, choice, core, calls


@pytest.mark.parametrize("seconds_per_group,completed_groups", [(60, 1), (30, 2)])
def test_native_token_admission_and_deadline(
    tmp_path, monkeypatch, offline_backend, seconds_per_group, completed_groups
):
    from types import SimpleNamespace

    from invarlock.core.runtime_provider import (
        EvaluationBatch,
        EvaluationRecord,
        RuntimeArtifactResources,
        evaluation_input_parts_sha256,
    )
    from invarlock.runtime_providers import vllm_provider as abi
    from tests._support_prompt import text_parts

    spec, model, modules, *_ = offline_backend
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(abi, "strict_container_boundary_present", lambda: True)
    for k in ("network_allowed", "remote_code_allowed", "third_party_plugins_allowed"):
        monkeypatch.setattr(abi, k, lambda: False)

    now = 65_476_002_000_000  # Cross 2**16 seconds at the exact deadline.
    elapsed = 0
    groups = []
    clock = SimpleNamespace(
        monotonic=lambda: now / 1_000_000_000, monotonic_ns=lambda: now
    )
    monkeypatch.setattr(abi, "time", clock)
    load = modules["vllm"].LLM

    def engine(**kwargs):
        backend = load(**kwargs)
        generate = backend.generate

        def timed_generate(inputs, sampling, use_tqdm):
            nonlocal now
            groups.append([len(item["prompt_token_ids"]) for item in inputs])
            now += elapsed * 1_000_000_000
            return generate(inputs, sampling, use_tqdm)

        backend.generate = timed_generate
        return backend

    modules["vllm"].LLM = engine
    provider = CoreRegistry().get_runtime_provider(spec.provider_name)
    resources = RuntimeArtifactResources(
        tmp_path.parent,
        tmp_path.name,
        {},
        "cuda",
        model["settings"]["image"].split("@")[1],
    )
    context = provider.prepare_execution(spec, resources)
    session = provider.open(spec, context)
    try:
        # Two prompts with output reserves exactly fill the 8192-token budget.
        records = []
        for key, size in (("a", 4016), ("b", 4016), ("c", 1)):
            text = key * size
            parts = text_parts(text)
            records.append(
                EvaluationRecord(key, text, evaluation_input_parts_sha256(parts), parts)
            )
        batch = EvaluationBatch("a" * 64, tuple(records))
        observed = session.score(batch)
        assert groups == [[4016, 4016], [1]]
        assert [r.record_id for r in observed.records] == ["a", "b", "c"]
        assert session.runtime_receipt().execution_settings.timeout_seconds == 60

        # Expiry before the next group or after the last invalidates the receipt.
        groups.clear()
        elapsed = seconds_per_group
        with pytest.raises(TimeoutError, match="deadline exceeded"):
            session.score(batch)
        assert len(groups) == completed_groups
        with pytest.raises(RuntimeError, match="no complete observation"):
            session.runtime_receipt()
    finally:
        session.close()


def test_single_device_contract_without_hardware(
    tmp_path, monkeypatch, offline_backend
):
    """Exercise the engine adapter with deterministic, in-memory backend objects."""
    from types import SimpleNamespace as Obj

    from invarlock.runtime_providers import vllm_offline as lib
    from invarlock.runtime_providers import vllm_provider as abi

    spec, model, modules, runtime, choice, core, calls = offline_backend
    conf = model["settings"]
    inputs = {"messages": [[{"role": "user", "content": "abc"}]], "op": "count"}
    assert (
        lib.OfflineEngine(model, tokenize_only=True).run(inputs)[0]["input_tokens"] == 3
    )
    resources = Obj(
        primary_path=lambda: tmp_path,
        device_kind="cuda",
        support_resources={},
        container_image_digest=conf["image"].split("@")[1],
    )
    provider = abi.VLLMProvider()
    monkeypatch.setattr(abi, "strict_container_boundary_present", lambda: False)
    with pytest.raises(ValueError, match="offline native"):
        provider.prepare_execution(spec, resources)
    monkeypatch.setattr(abi, "strict_container_boundary_present", lambda: True)
    for k in ("network_allowed", "remote_code_allowed", "third_party_plugins_allowed"):
        monkeypatch.setattr(abi, k, lambda: False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(ValueError, match="device"):
        provider.prepare_execution(
            spec, Obj(**{**vars(resources), "device_kind": "cpu"})
        )
    context = provider.prepare_execution(spec, resources)
    session = provider.open(spec, context)
    inputs["op"] = "generate"
    assert session.engine.run(inputs)[0]["text"] == "done"
    with pytest.raises(ValueError, match="admission"):
        session.engine.generate_tokens([[1] * 4096], "generate")
    choice.text = "<think>unavailable</think>"
    with pytest.raises(ValueError, match="reasoning"):
        session.engine.run(inputs)
    session.close()
    assert calls == ["shutdown"]
    assert "VLLM_DEEP_GEMM_WARMUP" not in lib.os.environ
    with pytest.raises(ValueError, match="mismatched"):
        provider.open(spec, context)
    conf["scheduler"] = "continuous-v1"
    loop = Obj(
        vllm_config=runtime,
        engine_core=core,
        add_request=lambda *a: None,
        abort_request=lambda *a: None,
        step=lambda: [],
        has_unfinished_requests=lambda: False,
    )
    modules["vllm.v1.engine.llm_engine"] = Obj(LLMEngine=loop)
    modules["vllm.inputs"] = Obj(TokensPrompt=Obj(__annotations__={}))
    modules["vllm.sampling_params"] = Obj(RequestOutputKind=Obj(FINAL_ONLY="final"))
    modules["vllm"].LLM = lambda **kw: Obj(llm_engine=loop)
    with pytest.raises(ValueError, match="salts"):
        lib.OfflineEngine(model, tokenize_only=True)
    modules["vllm.inputs"].TokensPrompt.__annotations__["cache_salt"] = str
    count = lib.OfflineEngine(model, tokenize_only=True)
    with pytest.raises(ValueError, match="unavailable"):
        count.run({"op": "tick", "add": [], "cancel": []})
    real = lib.OfflineEngine(model, tokenize_only=False)
    assert real.sampling.output_kind == "final"
    assert real.receipt["cache_scope"] == "session"
    with pytest.raises(ValueError, match="batch operation"):
        real.run(inputs)
    with pytest.raises(ValueError, match="changed"):
        real.run(
            {
                "op": "tick",
                "cancel": [],
                "add": [
                    {
                        "id": digest(1),
                        "scope": digest(1),
                        "messages": inputs["messages"][0],
                        "rendered": digest([]),
                    }
                ],
            }
        )
    real.stepper.close = lambda: calls.append("drain")
    real.close()
    real.close()
    assert calls[-2:] == ["drain", "shutdown"]
    runtime.cache_config.gpu_memory_utilization = 0.9
    with pytest.raises(ValueError, match="unexpected effective"):
        lib.OfflineEngine(model, tokenize_only=False)
    runtime.cache_config.gpu_memory_utilization = conf["memory_fraction"]
    runtime.model_config.dtype = "fallback"
    with pytest.raises(ValueError, match="unexpected effective"):
        lib.OfflineEngine(model, tokenize_only=False)
    assert calls[-2:] == ["shutdown", "shutdown"]
    conf.update(precision="fp8", strict=True, cache=False)
    modules["vllm.envs"].VLLM_DEEP_GEMM_WARMUP = "relax"
    with pytest.raises(ValueError, match="warmup"):
        lib.OfflineEngine(model, tokenize_only=True)
    modules["vllm.envs"].VLLM_DEEP_GEMM_WARMUP = "skip"

    def failed_init(**kwargs):
        assert lib.os.environ["VLLM_DEEP_GEMM_WARMUP"] == "skip"
        raise RuntimeError("startup failed")

    modules["vllm"].LLM = failed_init
    with pytest.raises(RuntimeError, match="startup failed"):
        lib.OfflineEngine(model, tokenize_only=False)
    assert calls[-1] == "partial"


def test_batch_invariant_worker_rejects_unrequested_or_unsupported_mode(
    offline_backend,
):
    from invarlock.runtime_providers import vllm_offline as lib

    _, model, modules, _, _, _, calls = offline_backend
    config = model["settings"]
    flag = "VLLM_BATCH_INVARIANT"
    env = lib.os.environ
    envs = modules["vllm.envs"]
    legacy = lib.OfflineEngine(model, tokenize_only=True)
    assert "batch_invariant" not in legacy.receipt and flag not in env
    env[flag] = "1"
    with pytest.raises(ValueError, match="batch invariant"):
        lib.OfflineEngine(model, tokenize_only=True)
    del env[flag]
    setattr(envs, flag, True)
    with pytest.raises(ValueError, match="batch invariant"):
        lib.OfflineEngine(model, tokenize_only=True)
    delattr(envs, flag)
    config.update(scheduler="continuous-v1", cache=False, batch_invariant=True)
    for override in (
        {"batch_invariant": False},
        {"batch_invariant": 1},
        {"batch_invariant": "true"},
        {"cache": True},
        {"strict": True},
        {"scheduler": "batch"},
    ):
        invalid = {**model, "settings": {**config, **override}}
        with pytest.raises(ValueError, match="batch invariant"):
            lib.OfflineEngine(invalid, tokenize_only=True)
        assert flag not in env
    env[flag] = "0"
    with pytest.raises(ValueError, match="batch invariant"):
        lib.OfflineEngine(model, tokenize_only=False)
    assert env.pop(flag) == "0"
    with pytest.raises(ValueError, match="batch invariant"):
        lib.OfflineEngine(model, tokenize_only=True)
    for value in (False, 1, "1"):
        setattr(envs, flag, value)
        with pytest.raises(ValueError, match="batch invariant"):
            lib.OfflineEngine(model, tokenize_only=False)
    assert not calls


@pytest.mark.parametrize("tokenize_only", [True, False])
def test_batch_invariant_worker_flag_and_receipt(offline_backend, tokenize_only):
    from types import SimpleNamespace as Obj

    from invarlock.runtime_providers import vllm_offline as lib

    _, model, modules, runtime, _, core, calls = offline_backend
    model["settings"].update(
        scheduler="continuous-v1", cache=False, batch_invariant=True
    )
    runtime.cache_config.enable_prefix_caching = False
    loop = Obj(
        vllm_config=runtime,
        engine_core=core,
        add_request=lambda *a: None,
        abort_request=lambda *a: None,
        step=lambda: [],
        has_unfinished_requests=lambda: False,
    )
    modules["vllm.v1.engine.llm_engine"] = Obj(LLMEngine=loop)
    modules["vllm.sampling_params"] = Obj(RequestOutputKind=Obj(FINAL_ONLY="final"))
    modules["vllm"].LLM = lambda **kw: Obj(llm_engine=loop)
    modules["vllm.envs"].VLLM_BATCH_INVARIANT = True
    if not tokenize_only:
        lib.os.environ["VLLM_BATCH_INVARIANT"] = "1"

    def check_import(name):
        assert lib.os.environ.get("VLLM_BATCH_INVARIANT") == "1"
        return modules[name]

    lib.importlib.import_module = check_import
    worker = lib.OfflineEngine(model, tokenize_only=tokenize_only)
    assert worker.receipt["batch_invariant"] is True
    assert worker.receipt["cache_scope"] == "disabled"
    assert worker.receipt["model"] == digest(model)
    worker.close()
    assert calls == ([] if tokenize_only else ["shutdown"])
    if not tokenize_only:

        def fallback(**kw):
            modules["vllm.envs"].VLLM_BATCH_INVARIANT = False
            return Obj(llm_engine=loop)

        modules["vllm"].LLM = fallback
        with pytest.raises(ValueError, match="batch invariant"):
            lib.OfflineEngine(model, tokenize_only=False)
        assert calls == ["shutdown", "shutdown"]


def test_failed_drain_still_shuts_down_engine():
    from types import SimpleNamespace

    from invarlock.runtime_providers.vllm_offline import OfflineEngine

    closed = []
    engine = object.__new__(OfflineEngine)
    engine._shutdown = lambda: closed.append(True)

    def failed_drain():
        raise RuntimeError("failed to drain")

    engine.stepper = SimpleNamespace(close=failed_drain)
    with pytest.raises(RuntimeError, match="failed to drain"):
        engine.close()
    engine.close()
    assert closed == [True]


def test_discovery_without_worker_or_shared_metadata(monkeypatch):
    from invarlock.workflows import providers

    with monkeypatch.context() as guard:
        guard.setitem(sys.modules, "invarlock.runtime_providers.vllm_offline", None)
        first = next(row for row in providers() if row["provider"] == "vllm_offline")
        first["tasks"].clear()
        first["session_schedulers"].clear()
        second = next(row for row in providers() if row["provider"] == "vllm_offline")
        assert second["tasks"] == ["chat_text"]
        assert second["session_schedulers"] == ["batch", "continuous-v1"]

    from invarlock.runtime_providers.vllm_offline import CAPABILITIES

    assert second == CAPABILITIES
    assert second["tasks"] is not CAPABILITIES["tasks"]
    assert second["session_schedulers"] is not CAPABILITIES["session_schedulers"]


def test_worker_frames_and_drain(tmp_path, monkeypatch):
    import importlib
    import subprocess
    from types import SimpleNamespace

    from invarlock.runtime_providers import vllm_offline
    from invarlock.workflows import providers

    host = importlib.import_module("invarlock.workflows.providers")
    assert any(p["provider"] == "vllm_offline" for p in providers())
    spec = configuration(tmp_path)
    model = json.loads(spec.settings["profile"])
    launched = []
    removed = []
    original = subprocess.Popen
    # A Python child runs the real framing loop with no backend imports.
    code = """
import invarlock.runtime_providers.vllm_offline as worker
from invarlock.workflows.contracts import digest
class Fixture:
    def __init__(self, model, tokenize_only):
        s=model["settings"]
        self.receipt = {k:s[k] for k in ("tokenizer","wheel","image","backend","device","precision")}
        self.receipt.update(model=digest(model),artifact=model["artifact"],quantization=digest(None),tensor_types=digest([]),torch="test",cuda="test",memory=1024)
        if tokenize_only:
            for key in ("device","torch","cuda","memory"):
                del self.receipt[key]
    def run(self, request):
        return [{"input_tokens":len(m)} for m in request["messages"]]
    def close(self):
        pass
worker.OfflineEngine=Fixture
worker.main()
"""

    def start(argv, **opts):
        assert (
            "--network=none" in argv
            and "--pull=never" in argv
            and "--read-only" in argv
        )
        assert sum(str(s).startswith("type=bind") for s in argv) == 1
        launched.append(argv)
        return original([sys.executable, "-c", code], **opts)

    def remove(argv, **opts):
        removed.append(argv)

    monkeypatch.setattr(host.subprocess, "Popen", start)
    monkeypatch.setattr(host.subprocess, "run", remove)
    root = tmp_path / "baseline"
    root.mkdir()
    with host.worker(model, tmp_path, "baseline", {"seconds": 20}) as engine:
        assert engine.call(
            [SimpleNamespace(messages=[{"role": "user", "content": "hello"}])], "count"
        ) == [{"input_tokens": 1}]
        host.receipt_check(model, engine.receipt)
        with pytest.raises(ValueError, match="receipt mismatch"):
            host.receipt_check(model, {**engine.receipt, "artifact": digest("other")})
    assert "--gpus=device=0" in launched[0]
    assert (
        "--tmpfs=/run/invarlock-jit:rw,exec,nosuid,nodev,size=4g,mode=0700,uid=65532,gid=65532"
        in launched[0]
    )
    assert "--env=TRITON_CACHE_DIR=/run/invarlock-jit/triton" in launched[0]
    assert any(x.startswith("--tmpfs=/tmp:rw,noexec,") for x in launched[0])
    with pytest.raises(TimeoutError):
        with host.worker(
            model, tmp_path, "baseline", {"seconds": 20}, preflight=True
        ) as engine:
            assert "--gpus=device=0" not in launched[-1]
            assert not any("/run/invarlock-jit" in x for x in launched[-1])
            engine.timeout = 0
            engine.exchange({"op": "count", "messages": []})
    assert removed and removed[0][:3] == ["docker", "rm", "-f"]
    code = code.replace(
        'artifact=model["artifact"]', 'artifact=digest("wrong weights")'
    )
    with pytest.raises(ValueError, match="receipt mismatch"):
        with host.worker(model, tmp_path, "baseline", {"seconds": 20}, preflight=True):
            pass
    # Exercise framing in-process too, without taking over test process streams.
    import io

    class NonClosing(io.BytesIO):
        def close(self):
            pass

    stream = NonClosing()
    payload = vllm_offline.encode(
        {"model": model, "preflight": True}
    ) + vllm_offline.encode({"op": "count"})
    monkeypatch.setattr(
        vllm_offline,
        "os",
        SimpleNamespace(
            fdopen=lambda *a: stream, dup=lambda _: 1, dup2=lambda *a: None
        ),
    )
    monkeypatch.setattr(
        vllm_offline,
        "sys",
        SimpleNamespace(stdin=SimpleNamespace(buffer=io.BytesIO(payload))),
    )
    monkeypatch.setattr(
        vllm_offline,
        "OfflineEngine",
        lambda *a, **kw: SimpleNamespace(
            receipt={}, run=lambda r: [], close=lambda: None
        ),
    )
    vllm_offline.main()
    assert stream.getvalue().splitlines() == [b"{}", b"[]"]


def test_session_cli_with_simulated_offline_deployment_and_judge(tmp_path, monkeypatch):
    """Exercise the offline model route with signed simulated responses and no GPU."""
    from typer.testing import CliRunner

    from examples.workflow_review.generate import generate
    from invarlock.cli.app import app
    from invarlock.workflows import expectations
    from invarlock.workflows.contracts import encode, read
    from invarlock.workflows.providers import DockerWorker

    path, trust, key = generate(tmp_path, selection=["writing"])
    plan = read(path)
    for role in ("subject", "judge"):
        root = tmp_path / role
        root.mkdir()
        model = json.loads(configuration(root).settings["profile"])
        model.update(context=32768, batch_tokens=65536)
        plan[role] = model
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    cli = CliRunner()
    opens = []
    calls = []

    def init(self, model, root, preflight, timeout):
        opens.append((root.name, preflight))
        self.role = root.name
        s = model["settings"]
        self.receipt = {
            k: s[k]
            for k in ("tokenizer", "wheel", "image", "backend", "device", "precision")
        }
        self.receipt.update(
            model=digest(model),
            artifact=model["artifact"],
            quantization=digest(None),
            tensor_types=digest([]),
            torch="test",
            cuda="test",
            memory=1024,
        )
        if preflight:
            for k in ("torch", "cuda", "memory", "device"):
                self.receipt.pop(k)

    def exchange(self, request):
        rows = []
        for m in request["messages"]:
            row = {
                "input_tokens": sum(len(part["content"].split()) for part in m),
                "rendered": digest(m),
            }
            if request["op"] == "generate":
                if self.role == "judge":
                    question = json.loads(m[1]["content"])
                    assert set(question) == {
                        "question",
                        "reference",
                        "answer",
                        "rubric",
                    }
                    text = '{"rating":1}'
                else:
                    assert "reference" not in m[1]["content"]
                    text = "promise"
                row.update(text=text, output_tokens=1, elapsed_ms=2, finish="stop")
            rows.append(row)
        if request["op"] == "generate":
            calls.append((self.role, len(rows)))
        return rows

    with monkeypatch.context() as m:
        m.setattr(DockerWorker, "__init__", init)
        m.setattr(DockerWorker, "close", lambda self, force: None)
        m.setattr(DockerWorker, "exchange", exchange)
        result = cli.invoke(
            app,
            [
                "evaluate",
                str(path),
                "--workflow-trust",
                str(trust),
                "--signing-key",
                str(key),
                "--json",
                "--fail-on-policy",
            ],
        )
        assert result.exit_code == 7, result.output
    assert opens == [
        ("judge", True),
        ("subject", True),
        ("subject", False),
        ("judge", False),
    ]
    # The long question repeated four times cannot fit the 65,536 token
    # budget. The worker keeps one resident judge across both pages.
    assert calls == [("subject", 2), ("judge", 3), ("judge", 1), ("judge", 4)]
    assert json.loads(result.output)["synthetic"]
    for cmd in ("verify", "report"):
        replay = cli.invoke(
            app,
            [cmd, str(tmp_path / "evidence"), "--trust-profile", str(trust), "--json"],
        )
        assert replay.exit_code == 0, replay.output
        assert json.loads(replay.output) == json.loads(result.output)


@pytest.mark.parametrize("setting", [False, 0, "", {}, [], {"draft": True}])
def test_unplanned_speculative_config_stops_live_worker(offline_backend, setting):
    from invarlock.runtime_providers.vllm_offline import OfflineEngine

    _, model, _, runtime, _, _, calls = offline_backend
    runtime.speculative_config = setting
    with pytest.raises(ValueError, match="speculative"):
        OfflineEngine(model, tokenize_only=False)
    assert calls == ["shutdown"]


def test_speculation_requires_explicit_none_after_start(offline_backend):
    from invarlock.runtime_providers.vllm_offline import OfflineEngine

    _, model, modules, runtime, _, _, calls = offline_backend
    del runtime.speculative_config
    OfflineEngine(model, tokenize_only=True).close()
    assert not calls
    with pytest.raises(ValueError, match="speculative"):
        OfflineEngine(model, tokenize_only=False)
    runtime.speculative_config = None
    worker = OfflineEngine(model, tokenize_only=False)
    assert "speculative_config" not in worker.receipt
    worker.close()
    original = modules["vllm"].SamplingParams

    def drift(**kwargs):
        runtime.speculative_config = {}
        return original(**kwargs)

    modules["vllm"].SamplingParams = drift
    with pytest.raises(ValueError, match="speculative"):
        OfflineEngine(model, tokenize_only=False)
    assert calls == ["shutdown", "shutdown", "shutdown"]


@pytest.mark.parametrize("tokenize_only", [True, False])
def test_batch_cache_requires_salt_support_before_loading(
    offline_backend, tokenize_only
):
    from invarlock.runtime_providers.vllm_offline import OfflineEngine

    _, model, modules, runtime, _, _, calls = offline_backend
    modules["vllm.inputs"].TokensPrompt.__annotations__.clear()
    with pytest.raises(ValueError, match="salts"):
        OfflineEngine(model, tokenize_only=tokenize_only)
    assert not calls

    model["settings"]["cache"] = runtime.cache_config.enable_prefix_caching = False
    OfflineEngine(model, tokenize_only=tokenize_only).close()
    assert calls == ([] if tokenize_only else ["shutdown"])


def test_batch_cache_never_reuses_salt_for_identical_prompts(offline_backend):
    from invarlock.runtime_providers.vllm_offline import OfflineEngine

    _, model, _, _, _, _, calls = offline_backend
    engine = OfflineEngine(model, tokenize_only=False)
    salts = []
    generate = engine.engine.generate

    def capture(inputs, sampling, use_tqdm):
        salts.extend(item["cache_salt"] for item in inputs)
        return generate(inputs, sampling, use_tqdm)

    engine.engine.generate = capture
    try:
        for _ in range(2):
            engine.generate_tokens([[1], [1]], "generate")
    finally:
        engine.close()
    assert len(set(salts)) == 4
    assert calls == ["shutdown"]
