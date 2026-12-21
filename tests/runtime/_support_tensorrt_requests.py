"""Create a fresh engine and tokenizer layout for each runner request."""

from __future__ import annotations

import json
from pathlib import Path


def _runtime_request(tmp_path: Path) -> tuple[bytes, Path]:
    root = tmp_path.resolve() / "run"
    engine = root / "engine"
    engine.mkdir(parents=True)
    engine.joinpath("config.json").write_text(
        json.dumps(
            {
                "build_config": {
                    "max_batch_size": 8,
                    "max_input_len": 64,
                    "max_seq_len": 96,
                },
                "pretrained_config": {
                    "architecture": "LlamaForCausalLM",
                    "dtype": "float16",
                    "mapping": {
                        "cp_size": 1,
                        "pp_size": 1,
                        "tp_size": 1,
                        "world_size": 1,
                    },
                    "num_hidden_layers": 2,
                },
                "version": "1.0.0",
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    engine.joinpath("rank0.engine").write_bytes(b"authenticated-engine")
    tokenizer = root / "tokenizer.json"
    tokenizer.write_text(
        json.dumps(
            {
                "add_special_tokens": False,
                "clean_up_tokenization_spaces": False,
                "eos_token_id": 1,
                "format_version": "invarlock/tensorrt-llm-tokenizer-contract-v1",
                "pad_token_id": 0,
                "skip_special_tokens": True,
                "tokenizer_json": {
                    "model": {"type": "test"},
                    "version": "1.0",
                },
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    request = {
        "engine_bundle": str(engine),
        "format_version": "invarlock/tensorrt-llm-runner-request-v1",
        "input_text": "hello world",
        "protocol_version": "invarlock/tensorrt-llm-runner-v1",
        "settings": {
            "allow_network": False,
            "batch_size": 4,
            "context_length": 64,
            "max_output_tokens": 16,
            "seed": 17,
            "timeout_seconds": 30,
        },
        "tokenizer_contract": str(tokenizer),
    }
    return (
        json.dumps(request, sort_keys=True, separators=(",", ":")).encode(),
        engine,
    )


def _runtime_batch_request(
    tmp_path: Path,
    *,
    records: list[dict[str, object]] | None = None,
) -> tuple[bytes, Path]:
    payload, engine = _runtime_request(tmp_path)
    request = json.loads(payload)
    del request["input_text"]
    request["format_version"] = "invarlock/tensorrt-llm-runner-batch-request-v1"
    request["records"] = records or [
        {"input_text": "hello world", "record_id": "record/0"},
        {"input_text": "goodbye world", "record_id": "record/1"},
    ]
    return (
        json.dumps(request, sort_keys=True, separators=(",", ":")).encode(),
        engine,
    )
