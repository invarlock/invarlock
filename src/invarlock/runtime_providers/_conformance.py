"""Build and print the common runtime provider conformance result."""

import json
from collections.abc import Callable

from invarlock.core.runtime_provider import (
    INVARLOCK_RUNTIME_PROVIDER_ABI,
    RuntimeProvider,
)


def check_provider(
    provider: object,
    name: str,
    extra_checks: Callable[[RuntimeProvider], list[str]] | None = None,
) -> dict[str, object]:
    errors: list[str] = []
    actual_name: str | None = None
    abi: str | None = None
    if isinstance(provider, RuntimeProvider):
        actual_name, abi = provider.name, provider.abi_version
        if actual_name != name:
            errors.append(f"provider name must be {name}")
        if abi != INVARLOCK_RUNTIME_PROVIDER_ABI:
            errors.append("provider ABI does not match the installed core")
        if extra_checks is not None:
            errors.extend(extra_checks(provider))
    else:
        errors.append("provider does not implement RuntimeProvider")
    return {
        "abi_version": abi,
        "errors": errors,
        "format_version": "invarlock/runtime-provider-conformance-v1",
        "ok": not errors,
        "provider": actual_name,
    }


def print_result(payload: dict[str, object]) -> int:
    print(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    return 0 if payload["ok"] else 1
