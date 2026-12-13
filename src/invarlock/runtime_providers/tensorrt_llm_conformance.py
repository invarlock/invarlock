"""Local conformance command for the TensorRT-LLM provider."""

from __future__ import annotations

from ._conformance import check_provider, print_result
from .tensorrt_llm import TensorRTLLMProvider


def conformance_payload() -> dict[str, object]:
    """Return a machine-readable provider ABI conformance result."""
    return check_provider(TensorRTLLMProvider(), "tensorrt_llm")


def main() -> int:
    return print_result(conformance_payload())


__all__ = ["conformance_payload", "main"]


if __name__ == "__main__":  # pragma: no cover - exercised by image smoke
    raise SystemExit(main())
