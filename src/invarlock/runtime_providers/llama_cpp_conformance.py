"""Local conformance command for the GGUF runtime provider."""

from __future__ import annotations

from ._conformance import check_provider, print_result
from .llama_cpp import LlamaCppProvider


def conformance_payload() -> dict[str, object]:
    """Return a machine-readable provider ABI conformance result."""
    return check_provider(LlamaCppProvider(), "llama_cpp")


def main() -> int:
    return print_result(conformance_payload())


__all__ = ["conformance_payload", "main"]


if __name__ == "__main__":  # pragma: no cover - exercised by image smoke
    raise SystemExit(main())
