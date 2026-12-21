"""Classify Inspect call failures using only permitted diagnostic fields."""

from __future__ import annotations

_PROVIDER_ERROR_TYPES = frozenset(
    {
        "APIError",
        "APIConnectionError",
        "APITimeoutError",
        "APIStatusError",
        "APIResponseValidationError",
        "BadRequestError",
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
        "ConflictError",
        "UnprocessableEntityError",
        "RateLimitError",
        "InternalServerError",
    }
)
_TRANSPORT_ERROR_TYPES = frozenset(
    {
        "ConnectError",
        "ConnectTimeout",
        "PoolTimeout",
        "ReadError",
        "ReadTimeout",
        "WriteError",
        "WriteTimeout",
        "RemoteProtocolError",
        "LocalProtocolError",
        "ProxyError",
        "TimeoutException",
    }
)
_ERROR_TYPES = {
    "openai": _PROVIDER_ERROR_TYPES,
    "openai._exceptions": _PROVIDER_ERROR_TYPES,
    "anthropic": _PROVIDER_ERROR_TYPES,
    "anthropic._exceptions": _PROVIDER_ERROR_TYPES,
    "httpx": _TRANSPORT_ERROR_TYPES,
    "httpx._exceptions": _TRANSPORT_ERROR_TYPES,
    "httpx2": _TRANSPORT_ERROR_TYPES,
    "httpx2._exceptions": _TRANSPORT_ERROR_TYPES,
    "httpcore": _TRANSPORT_ERROR_TYPES,
    "httpcore._exceptions": _TRANSPORT_ERROR_TYPES,
    "httpcore2": _TRANSPORT_ERROR_TYPES,
    "httpcore2._exceptions": _TRANSPORT_ERROR_TYPES,
    "inspect_ai.model._model": frozenset({"ModelGenerateError", "AttemptTimeoutError"}),
    "builtins": frozenset(
        {
            "TimeoutError",
            "ConnectionRefusedError",
            "ConnectionResetError",
            "ConnectionAbortedError",
            "ValueError",
            "TypeError",
            "RuntimeError",
            "OSError",
            "PermissionError",
            "FileNotFoundError",
        }
    ),
    "ssl": frozenset({"SSLError", "SSLCertVerificationError"}),
    "socket": frozenset({"gaierror"}),
}
_PROVIDER_ERROR_CODES = frozenset(
    {
        "invalid_api_key",
        "insufficient_quota",
        "rate_limit_exceeded",
        "context_length_exceeded",
        "model_not_found",
        "invalid_request_error",
        "unsupported_value",
        "invalid_value",
        "unsupported_parameter",
        "content_policy_violation",
        "server_error",
        "account_deactivated",
    }
)


def _safe_failure(exception: Exception) -> tuple[str, dict[str, str]]:
    """Retain only closed diagnostic identifiers, never provider error text."""
    names: list[str] = []
    seen: set[int] = set()
    status_code: int | None = None
    provider_code: str | None = None
    incomplete = False
    current: BaseException | None = exception
    while current is not None and id(current) not in seen and len(seen) < 8:
        seen.add(id(current))
        kind = type(current)
        known = kind.__name__ in _ERROR_TYPES.get(kind.__module__, ())
        names.append(kind.__name__ if known else "UnknownError")
        if known and kind.__module__.split(".", 1)[0] in {"openai", "anthropic"}:
            fields = vars(current)
            status = fields.get("status_code")
            if status_code is None and type(status) is int and 100 <= status <= 599:
                status_code = status
            code = fields.get("code")
            if (
                provider_code is None
                and type(code) is str
                and code in _PROVIDER_ERROR_CODES
            ):
                provider_code = code
        cause = current.__cause__
        if cause is None:
            if current.__suppress_context__:
                incomplete = incomplete or current.__context__ is not None
            else:
                cause = current.__context__
                # An exception raised while handling another is not proof that
                # the earlier operation caused the current failure.
                incomplete = incomplete or cause is not None
        current = cause
    incomplete = incomplete or current is not None
    # Connection/pool failures precede sending application bytes. A provider's
    # generic APIConnectionError can wrap read/write failures, so is insufficient.
    error_types = set(names)
    before_send = bool({"ConnectError", "ConnectTimeout", "PoolTimeout"} & error_types)
    ambiguous = bool(
        {
            "ReadError",
            "ReadTimeout",
            "WriteError",
            "WriteTimeout",
            "RemoteProtocolError",
            "LocalProtocolError",
        }
        & error_types
    )
    transport = (
        before_send
        and not ambiguous
        and not incomplete
        and "UnknownError" not in error_types
        and status_code is None
    )
    return (
        "transport_error" if transport else "timeout_ambiguous",
        {
            "code": "inspect-connect-failed" if transport else "inspect-call-failed",
            "message": (
                "Inspect judge call failed; exception_chain="
                + ">".join(names)
                + f"; http_status={status_code if status_code is not None else 'unavailable'}"
                + f"; provider_code={provider_code or 'unavailable'}"
            ),
        },
    )
