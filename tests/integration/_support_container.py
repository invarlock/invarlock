"""Checkpoint and device fixtures for container journeys."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from invarlock.core.checkpoint_identity import checkpoint_tree_sha256
from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.evidence_pack_integrity import public_key_fingerprint


def _module(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except ImportError as exc:  # pragma: no cover - exercised by the opt-in target
        pytest.fail(f"container smoke fixture requires {name}: {exc}")


def _runtime_device() -> str:
    device = os.environ.get("INVARLOCK_RUNTIME_DEVICE", "cpu")
    if re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device) is None:
        raise ValueError("INVARLOCK_RUNTIME_DEVICE must be cpu, cuda, or cuda:index")
    return device


def _assert_runtime_device(
    manifest_bytes: bytes, receipt_bytes: bytes, *, device: str, image_digest: str
) -> dict[str, object]:
    """Check original provider observations, bound by the runtime manifest."""
    manifest = json.loads(manifest_bytes)
    receipt = json.loads(receipt_bytes)
    assert manifest["execution_mode"] == "container"
    assert manifest["outer_container"]["image_digest"] == image_digest
    assert manifest["runtime_provider"]["receipt"]["sha256"] == (
        hashlib.sha256(receipt_bytes).hexdigest()
    )
    assert receipt["plugin"]["name"] == "hf_transformers"
    facts = receipt["device"]
    assert facts["device_kind"] == device.split(":", 1)[0]
    assert facts["device_name"]
    if device.startswith("cuda"):
        assert re.fullmatch(r"[0-9]+\.[0-9]+", facts["compute_capability"] or "")
        assert "CPU" not in facts["device_name"]
    return facts


def _private_key(path: Path) -> tuple[Path, str]:
    key = ed25519.Ed25519PrivateKey.generate()
    path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    path.chmod(0o600)
    return path, public_key_fingerprint(key.public_key())


def _run_host(
    arguments: list[str],
    *,
    timeout: int = 180,
) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    for variable in (
        "INVARLOCK_CONTAINER_EXECUTION",
        "INVARLOCK_RUNTIME_IMAGE_DIGEST",
        "INVARLOCK_ALLOW_NETWORK",
        "INVARLOCK_ALLOW_REMOTE_CODE",
        "INVARLOCK_ALLOW_THIRD_PARTY_PLUGINS",
    ):
        environment.pop(variable, None)
    if os.environ.get("INVARLOCK_CONTAINER_SMOKE_INSTALLED_WHEEL") == "1":
        environment.pop("PYTHONPATH", None)
    else:
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    return subprocess.run(
        [sys.executable, "-m", "invarlock", *arguments],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=environment,
    )


def _tiny_checkpoint(
    workspace: Path, *, metric: str = "exact_match"
) -> tuple[Path, str, str]:
    torch = _module("torch")
    tokenizers = _module("tokenizers")
    transformers = _module("transformers")
    from invarlock.runtime_providers.hf_transformers import (
        hf_tokenizer_contract_sha256,
    )

    torch.manual_seed(19)
    model = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(
            vocab_size=32,
            n_positions=16,
            n_embd=8,
            n_layer=1,
            n_head=1,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    )
    model.eval()
    checkpoint = workspace / "models" / "tiny-hf"
    checkpoint.mkdir(parents=True)
    model.save_pretrained(checkpoint, safe_serialization=True)
    # safetensors >= 0.8.0 writes checkpoints mode 0600, which the non-root
    # container worker cannot read through the read-only artifact mount.
    for artifact_file in checkpoint.iterdir():
        artifact_file.chmod(0o644)
    vocabulary = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        **{f"token-{index}": index + 4 for index in range(28)},
    }
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocabulary, unk_token="<unk>")
    )
    backend.pre_tokenizer = (
        tokenizers.pre_tokenizers.WhitespaceSplit()
        if metric == "normalized_nll_per_utf8_byte"
        else tokenizers.pre_tokenizers.Whitespace()
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    tokenizer.save_pretrained(checkpoint)
    return (
        checkpoint,
        checkpoint_tree_sha256(checkpoint),
        hf_tokenizer_contract_sha256(tokenizer),
    )


def _request(
    workspace: Path,
    *,
    checkpoint_digest: str,
    tokenizer_digest: str,
    output: str,
    provider: str = "hf_transformers",
    metric: str = "exact_match",
) -> Path:
    inputs = workspace / "inputs"
    inputs.mkdir(exist_ok=True)
    expected = (
        " token-4 token-5"
        if metric == "normalized_nll_per_utf8_byte"
        else "not-the-random-model-output"
    )
    dataset_bytes = (
        json.dumps(
            {"id": "tiny-1", "prompt": "token-1 token-2 token-3", "expected": expected},
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    inputs.joinpath("records.jsonl").write_bytes(dataset_bytes)
    inputs.joinpath("policy.json").write_bytes(
        canonical_json_bytes(
            {
                "resolved_policy": {
                    # This one-record fixture qualifies transaction plumbing,
                    # not an effect-size claim. Real published qualification
                    # uses the authenticated 400-record suites.
                    "metrics": {
                        metric: (
                            {"delta_min_pp": -100.0}
                            if metric == "exact_match"
                            else {"ratio_max": 1.1}
                        )
                    }
                }
            }
        )
    )

    def side() -> dict[str, object]:
        return {
            "artifact": {
                "path": "models/tiny-hf",
                "model_id": "tiny/reference",
                "locator": f"hf://tiny/reference@{'b' * 40}",
            },
            "runtime": {
                "provider": provider,
                "settings": {
                    "batch_size": 1,
                    "checkpoint_tree_sha256": checkpoint_digest,
                    "context_length": 12,
                    "max_output_tokens": 2
                    if metric == "normalized_nll_per_utf8_byte"
                    else 1,
                    "offline": True,
                    "seed": 19,
                    "timeout_seconds": 30,
                    "tokenizer_metadata_sha256": tokenizer_digest,
                },
            },
        }

    payload = {
        "format_version": "invarlock/evaluation-request-v1",
        "comparison": {
            "baseline": side(),
            "subject": side(),
            "dataset": {
                "path": "inputs/records.jsonl",
                "sha256": hashlib.sha256(dataset_bytes).hexdigest(),
                "format": "jsonl",
                "name": "container-front-door-smoke",
                "split": "validation",
                "input_field": "prompt",
                "expected_output_field": "expected",
                "id_field": "id",
            },
            "policy": "inputs/policy.json",
            "task": "text_causal",
            "metric": metric,
        },
        "execution": {"mode": "run"},
        "output": {"evidence": output},
    }
    request = workspace / f"request-{output.replace('/', '-')}.yaml"
    request.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return request
