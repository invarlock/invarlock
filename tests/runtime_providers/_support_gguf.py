"""GGUF metadata and tensor fixtures."""

from __future__ import annotations

import struct


def _string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _metadata(key: str, value_type: int, value: bytes) -> bytes:
    return _string(key) + struct.pack("<I", value_type) + value


def _string_value(value: str) -> bytes:
    return _string(value)


def _string_array(values: list[str]) -> bytes:
    return struct.pack("<IQ", 8, len(values)) + b"".join(
        _string(value) for value in values
    )


def _tensor(
    name: str,
    dimensions: tuple[int, ...] = (2, 2),
    tensor_type: int = 0,
    offset: int = 0,
) -> bytes:
    return (
        _string(name)
        + struct.pack("<I", len(dimensions))
        + struct.pack("<" + "Q" * len(dimensions), *dimensions)
        + struct.pack("<IQ", tensor_type, offset)
    )


def _fixture(
    *,
    version: int = 3,
    architecture: str = "llama",
    alignment: int = 32,
    tokens: list[str] | None = None,
    tensors: list[bytes] | None = None,
    extra_metadata: list[bytes] | None = None,
    tensor_data: bytes | None = None,
) -> bytes:
    metadata = [
        _metadata("general.architecture", 8, _string_value(architecture)),
        _metadata("general.alignment", 4, struct.pack("<I", alignment)),
        _metadata("tokenizer.ggml.model", 8, _string_value("llama")),
        _metadata(
            "tokenizer.ggml.tokens",
            9,
            _string_array(tokens if tokens is not None else ["a", "b"]),
        ),
    ]
    metadata.extend(extra_metadata or [])
    tensor_infos = tensors if tensors is not None else [_tensor("token_embd.weight")]
    header = (
        b"GGUF"
        + struct.pack("<IQQ", version, len(tensor_infos), len(metadata))
        + b"".join(metadata)
        + b"".join(tensor_infos)
    )
    padding_alignment = alignment if alignment >= 1 else 1
    padding = b"\x00" * (
        (padding_alignment - len(header) % padding_alignment) % padding_alignment
    )
    return header + padding + (tensor_data if tensor_data is not None else b"\x00" * 16)
