"""One explicitly permitted HTTPS exchange with a whole-request deadline."""

import http.client
import os
import re
import subprocess
import sys
import time

from invarlock.evidence_pack_json import parse_json_bytes
from invarlock.judge_measurements.openai_compatible_contract import (
    contains_secret,
    has_credential_field,
)
from invarlock.security import network_policy_allows

_SERVICES = {
    "openai": ("api.openai.com", "/v1/chat/completions", "OPENAI_API_KEY"),
    "openrouter": ("openrouter.ai", "/api/v1/chat/completions", "OPENROUTER_API_KEY"),
}
_MAX_REQUEST = 1024 * 1024
_MAX_RESPONSE = 4 * _MAX_REQUEST
_MAX_TOKEN = 4096


def _endpoint(service: str) -> tuple[str, str, str]:
    if type(service) is not str or service not in _SERVICES:
        raise ValueError("unsupported hosted service")
    if os.environ.get("INVARLOCK_ALLOW_NETWORK") != "1" or not network_policy_allows():
        raise ValueError("hosted service requires explicit network access")
    return _SERVICES[service]


def _valid_token(token: str) -> bool:
    return 0 < len(token) <= _MAX_TOKEN and bool(re.fullmatch(r"[!-~]+", token))


def _credential(service: str) -> str:
    _, _, name = _endpoint(service)
    token = os.environ.get(name, "")
    if not _valid_token(token):
        del token
        raise ValueError(f"hosted service requires a valid {name}")
    return token


def check_access(service: str) -> None:
    """Check opt-ins and availability without creating a connection or process."""
    _credential(service)


def _safe_json(raw: bytes, token: str) -> bool:
    if token.encode() in raw:
        return False
    value = parse_json_bytes(raw, label="hosted service message")
    return (
        isinstance(value, dict)
        and not has_credential_field(value)
        and not contains_secret(value, token)
    )


def _read(response: http.client.HTTPResponse, limit: int) -> bytes:
    length = response.getheader("Content-Length")
    transfer = response.getheader("Transfer-Encoding", "").lower()
    if (
        response.status != 200
        or response.getheader("Content-Encoding", "identity").lower() != "identity"
        or transfer not in ("", "chunked")
        or length is not None
        and (transfer or not re.fullmatch(r"[0-9]+", length) or int(length) > limit)
    ):
        raise ValueError("unsupported hosted service response")
    raw = response.read(limit + 1)
    if len(raw) > limit or length is not None and len(raw) != int(length):
        raise ValueError("invalid hosted service response size")
    return raw


def _exchange(service: str, deadline: float, limit: int, payload: bytes) -> bytes:
    host, path, _ = _endpoint(service)
    key, _, body = payload.partition(b"\n")
    token = key.decode("ascii")
    if not (
        _valid_token(token)
        and 0 < len(body) <= _MAX_REQUEST
        and 0 < limit <= _MAX_RESPONSE
        and _safe_json(body, token)
    ):
        raise ValueError("invalid hosted service request")
    remaining = deadline - time.monotonic()
    if not 0 < remaining <= 600:
        raise TimeoutError
    # HTTPSConnection verifies certificates and hostnames by default. It has
    # no environment proxy discovery, redirect handler or POST retry policy.
    connection = http.client.HTTPSConnection(host, timeout=remaining)
    try:
        connection.connect()
        if time.monotonic() >= deadline:
            raise TimeoutError
        connection.request(
            "POST",
            path,
            body=body,
            headers={
                "Authorization": "Bearer " + token,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Accept-Encoding": "identity",
            },
        )
        with connection.getresponse() as response:
            raw = _read(response, limit)
        if not _safe_json(raw, token):
            raise ValueError("unsafe hosted service response")
        return raw
    finally:
        connection.close()


def _attempt(
    service: str, body: bytes, deadline: float, limit: int, token: str
) -> bytes | None:
    # A socket timeout alone cannot bound DNS, TLS and a slowly trickling
    # response. Give the child only the selected credential on a private pipe.
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        result = subprocess.run(
            [sys.executable, "-IB", __file__, service, str(deadline), str(limit)],
            input=token.encode("ascii") + b"\n" + body,
            env={"INVARLOCK_ALLOW_NETWORK": "1"},
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=remaining,
            check=False,
        )
        if (
            result.returncode == 0
            and 0 < len(result.stdout) <= limit
            and _safe_json(result.stdout, token)
            and time.monotonic() < deadline
        ):
            return result.stdout
    except Exception:
        # Never chain an exception carrying credentials, output or diagnostics.
        pass
    return None


def post(
    service: str, body: bytes, *, timeout_seconds: float, max_response_bytes: int
) -> bytes:
    """Return the exact response bytes or fail without retrying an uncertain POST."""
    if not (
        type(body) is bytes
        and 0 < len(body) <= _MAX_REQUEST
        and type(timeout_seconds) in (float, int)
        and 0 < timeout_seconds <= 600
        and type(max_response_bytes) is int
        and 0 < max_response_bytes <= _MAX_RESPONSE
    ):
        raise ValueError("invalid hosted service request bounds")
    deadline = time.monotonic() + timeout_seconds
    result = _attempt(service, body, deadline, max_response_bytes, _credential(service))
    if result is None:
        raise ValueError("hosted service request failed or expired")
    return result


def _main() -> int:
    try:
        _, service, deadline, limit = sys.argv
        payload = sys.stdin.buffer.read(_MAX_TOKEN + _MAX_REQUEST + 2)
        sys.stdout.buffer.write(
            _exchange(service, float(deadline), int(limit), payload)
        )
    except Exception:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
