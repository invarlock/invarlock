"""Judge measurement capture, import, analysis, and reporting helpers."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .collector import (
        INSPECT_VERSION,
        CollectionOptions,
        InspectJudgeError,
        bind_requests,
        import_export,
        prepare_collection,
        prepare_inspect_config,
        render_request,
    )
    from .configured import collect_configured, validate_collection_environment
    from .openai_compatible import (
        OPENAI_COMPATIBLE_API_KEY_ENV,
        OPENAI_COMPATIBLE_COLLECTION_PROFILE,
        OPENAI_COMPATIBLE_SOURCE_FORMAT,
        OPENAI_COMPATIBLE_SOURCE_PROFILE,
        OpenAICompatibleJudgeError,
        OpenAICompatibleJudgeOptions,
        collect_openai_compatible,
        openai_compatible_service_identity,
        preflight_openai_compatible,
        validate_openai_compatible_collection,
    )
    from .runner import RunnerOptions, collect
    from .runtime_provider import (
        RUNTIME_PROVIDER_COLLECTION_PROFILE,
        RuntimeProviderJudgeError,
        RuntimeProviderJudgeOptions,
        collect_runtime_provider,
        preflight_runtime_provider,
        validate_runtime_provider_collection,
    )

# Statistical analysis and retained evidence do not need the live collectors.
_EXPORTS = {
    "INSPECT_VERSION": ".collector",
    "CollectionOptions": ".collector",
    "InspectJudgeError": ".collector",
    "OPENAI_COMPATIBLE_API_KEY_ENV": ".openai_compatible",
    "OPENAI_COMPATIBLE_COLLECTION_PROFILE": ".openai_compatible",
    "OPENAI_COMPATIBLE_SOURCE_FORMAT": ".openai_compatible",
    "OPENAI_COMPATIBLE_SOURCE_PROFILE": ".openai_compatible",
    "OpenAICompatibleJudgeError": ".openai_compatible",
    "OpenAICompatibleJudgeOptions": ".openai_compatible",
    "RunnerOptions": ".runner",
    "RUNTIME_PROVIDER_COLLECTION_PROFILE": ".runtime_provider",
    "RuntimeProviderJudgeError": ".runtime_provider",
    "RuntimeProviderJudgeOptions": ".runtime_provider",
    "bind_requests": ".collector",
    "collect": ".runner",
    "collect_configured": ".configured",
    "collect_openai_compatible": ".openai_compatible",
    "collect_runtime_provider": ".runtime_provider",
    "import_export": ".collector",
    "prepare_collection": ".collector",
    "prepare_inspect_config": ".collector",
    "openai_compatible_service_identity": ".openai_compatible",
    "preflight_openai_compatible": ".openai_compatible",
    "preflight_runtime_provider": ".runtime_provider",
    "render_request": ".collector",
    "validate_collection_environment": ".configured",
    "validate_openai_compatible_collection": ".openai_compatible",
    "validate_runtime_provider_collection": ".runtime_provider",
}
__all__ = list(_EXPORTS)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:
        if name not in _EXPORTS:
            raise AttributeError(name)
        return getattr(import_module(_EXPORTS[name], __name__), name)
