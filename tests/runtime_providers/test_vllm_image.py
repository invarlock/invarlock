"""Opt-in CPU-only smoke of the installed vLLM worker and its actual tokenization."""

import json
import os
import re
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

from invarlock.runtime_providers.vllm_offline import identify
from invarlock.workflows.contracts import digest, encode
from invarlock.workflows.providers import worker


def probe(root: Path, image: str, wheel: str, backend: str):
    if not all(re.fullmatch(r"sha256:[a-f0-9]{64}", x) for x in (image, wheel)):
        raise ValueError("provide full local image and candidate wheel digests")
    directory = root / "baseline"
    directory.mkdir(mode=0o755)
    template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    resources = {
        "config.json": {"model_type": "gpt2", "dtype": "bfloat16"},
        "tokenizer_config.json": {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "chat_template": template,
            "unk_token": "<unk>",
        },
        "tokenizer.json": {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [],
            "normalizer": None,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": None,
            "decoder": None,
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "hello": 1, "world": 2},
                "unk_token": "<unk>",
            },
        },
    }
    for name, data in resources.items():
        (directory / name).write_bytes(encode(data))
    # A single scalar is enough to exercise storage verification. This is
    # deliberately not a loadable model.
    header = encode(
        {"probe": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}
    ).rstrip()
    header += b" " * (-len(header) % 8)
    (directory / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + b"\0\0"
    )
    directory.chmod(0o755)
    for file in directory.iterdir():
        file.chmod(0o644)
    ids = identify(directory)
    model = {
        "provider": "vllm_offline",
        "model": "tokenizer-probe",
        "revision": "a" * 40,
        "artifact": ids["artifact"],
        "context": 32768,
        "output": 128,
        "batch_size": 2,
        "batch_tokens": 65536,
        "seed": 1,
        "settings": {
            "image": image,
            "wheel": wheel,
            "backend": backend,
            "device": "unused",
            "precision": "bf16",
            "tokenizer": ids["tokenizer"],
            "chat_template": digest(template),
            "cache": True,
            "stop_ids": [],
            "strict": False,
            "scheduler": "continuous-v1",
            "memory_fraction": 0.8,
            "parser": "json-call-v1",
            "reasoning": "disabled",
        },
    }
    with worker(model, root, "baseline", {"seconds": 120}, preflight=True) as client:
        from types import SimpleNamespace

        prompts = [
            SimpleNamespace(messages=[{"role": "user", "content": "hello world"}]),
            SimpleNamespace(messages=[{"role": "user", "content": "hello " * 20899}]),
        ]
        result = client.call(prompts, "count")
        assert result == [
            {"input_tokens": 2, "rendered": digest([1, 2])},
            {"input_tokens": 20899, "rendered": digest([1] * 20899)},
        ]
        assert "device" not in client.receipt
        return {"receipt": client.receipt, "counts": result}


def test_installed_tokenizer_only(tmp_path):
    import pytest

    if "INVARLOCK_VLLM_PROBE_IMAGE" not in os.environ:
        pytest.skip("requires an approved local vLLM image")
    probe(
        tmp_path,
        os.environ["INVARLOCK_VLLM_PROBE_IMAGE"],
        os.environ["INVARLOCK_VLLM_PROBE_WHEEL"],
        os.environ["INVARLOCK_VLLM_PROBE_BACKEND"],
    )


if __name__ == "__main__":
    import sys

    with TemporaryDirectory() as directory:
        print(json.dumps(probe(Path(directory), *sys.argv[1:])))
