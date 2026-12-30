"""Offline checks of the fixed HTTPS transport. No actual service or credentials."""

import http.client
import io
import subprocess
from types import SimpleNamespace

import pytest

from invarlock.workflows import hosted_transport as transport

BODY = b'{"messages":[]}'
REPLY = b'{"choices":[]}'


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.setattr(
        transport.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected worker")
    )
    monkeypatch.setattr(
        transport.http.client,
        "HTTPSConnection",
        lambda *a, **kw: pytest.fail("unexpected HTTPS connection"),
    )
    monkeypatch.setattr(transport, "network_policy_allows", lambda: True)
    monkeypatch.setattr(
        transport,
        "os",
        SimpleNamespace(
            environ={
                "INVARLOCK_ALLOW_NETWORK": "1",
                "OPENAI_API_KEY": "sample-alpha",
                "OPENROUTER_API_KEY": "sample-bravo",
                "HTTPS_PROXY": "ignored",
                "SSLKEYLOGFILE": "ignored",
            }
        ),
    )


def send(service="openai", body=BODY, timeout_seconds=5.0, max_response_bytes=1024):
    return transport.post(
        service,
        body,
        timeout_seconds=timeout_seconds,
        max_response_bytes=max_response_bytes,
    )


@pytest.mark.parametrize("value", ["", "yes", "true", " 1", "0"])
def test_exact_network_opt_in_required(value):
    transport.os.environ["INVARLOCK_ALLOW_NETWORK"] = value
    with pytest.raises(ValueError, match="network"):
        transport.check_access("openai")
    with pytest.raises(ValueError, match="network"):
        send()


def test_permitted_request_keeps_credential_and_body_off_command_line(monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(args, 0, stdout=REPLY)

    monkeypatch.setattr(transport.subprocess, "run", run)
    transport.check_access("openai")
    assert not calls
    assert send() == REPLY
    ((args, options),) = calls
    assert options["input"] == b"sample-alpha\n" + BODY
    assert options["env"] == {"INVARLOCK_ALLOW_NETWORK": "1"}
    assert options["stderr"] == subprocess.DEVNULL
    assert 0 < options["timeout"] <= 5
    assert "sample-alpha" not in repr(args) and "messages" not in repr(args)


def test_negated_policy_after_admission_blocks_request(monkeypatch):
    transport.check_access("openrouter")
    monkeypatch.setattr(transport, "network_policy_allows", lambda: False)
    with pytest.raises(ValueError, match="network"):
        send("openrouter")


@pytest.mark.parametrize(
    "service", ["openai/", "https://example.invalid", "OPENAI", [], None]
)
def test_reject_unlisted_service_before_credential_lookup(service, monkeypatch):
    monkeypatch.setattr(transport, "os", None)
    with pytest.raises(ValueError, match="unsupported hosted service"):
        send(service)


@pytest.mark.parametrize(
    "value", [None, "", " sample", "two words", "a\r\nb", "λ", "a" * 4097]
)
def test_missing_or_malformed_credential_never_falls_back(value):
    env = transport.os.environ
    env.pop("OPENAI_API_KEY")
    if value is not None:
        env["OPENAI_API_KEY"] = value
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        send()


@pytest.mark.parametrize(
    "change",
    [
        {"body": b""},
        {"body": bytearray(BODY)},
        {"body": b"x" * (1024**2 + 1)},
        {"timeout_seconds": True},
        {"timeout_seconds": 0},
        {"timeout_seconds": 601},
        {"timeout_seconds": float("nan")},
        {"timeout_seconds": float("inf")},
        {"max_response_bytes": False},
        {"max_response_bytes": -1},
        {"max_response_bytes": 4 * 1024**2 + 1},
    ],
    ids=[
        "empty",
        "mutable",
        "request-cap",
        "bool",
        "zero",
        "long",
        "nan",
        "inf",
        "flag",
        "negative",
        "response-cap",
    ],
)
def test_invalid_bounds_do_not_start_collection(change):
    with pytest.raises(ValueError, match="bounds"):
        send(**change)


def simulate(monkeypatch, incoming):
    """Connect the pipe and the HTTP parser entirely in memory."""
    requests = []
    closed = []
    reads = []

    class Response(http.client.HTTPResponse):
        def read(self, amt=None):
            reads.append(amt)
            return super().read(amt)

    class Connection:
        def __init__(self, host, timeout):
            self.host = host
            assert 0 < timeout <= 5

        def connect(self):
            self.connected = True

        def request(self, method, path, *, body, headers):
            assert self.connected
            requests.append((self.host, method, path, body, headers))

        def getresponse(self):
            if isinstance(incoming, Exception):
                raise incoming
            sock = SimpleNamespace(makefile=lambda _: io.BytesIO(incoming))
            response = Response(sock)
            response.begin()
            return response

        def close(self):
            closed.append(self.host)

    def run(args, **options):
        result = io.BytesIO()
        stub = SimpleNamespace(
            argv=args[2:],
            stdin=SimpleNamespace(buffer=io.BytesIO(options["input"])),
            stdout=SimpleNamespace(buffer=result),
        )
        with monkeypatch.context() as patch:
            patch.setattr(transport, "sys", stub)
            patch.setattr(transport, "os", SimpleNamespace(environ=options["env"]))
            status = transport._main()
        return subprocess.CompletedProcess(args, status, stdout=result.getvalue())

    monkeypatch.setattr(transport.http.client, "HTTPSConnection", Connection)
    monkeypatch.setattr(transport.subprocess, "run", run)
    return requests, closed, reads


@pytest.mark.parametrize(
    "service, host, path, token",
    [
        ("openai", "api.openai.com", "/v1/chat/completions", "sample-alpha"),
        ("openrouter", "openrouter.ai", "/api/v1/chat/completions", "sample-bravo"),
    ],
)
def test_exact_exchange_and_chunked_body(monkeypatch, service, host, path, token):
    raw = REPLY + b" " * (1024 - len(REPLY))
    incoming = (
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n"
        b"Content-Type: application/json\r\n\r\n400\r\n" + raw + b"\r\n0\r\n\r\n"
    )
    requests, closed, reads = simulate(monkeypatch, incoming)
    assert send(service) == raw
    assert requests == [
        (
            host,
            "POST",
            path,
            BODY,
            {
                "Authorization": "Bearer " + token,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Accept-Encoding": "identity",
            },
        )
    ]
    assert closed == [host] and reads == [1025]


@pytest.mark.parametrize("status", [204, 301, 307, 401, 429, 503])
def test_no_redirect_retry_or_error_payload(monkeypatch, status, capsys):
    response = (
        f"HTTP/1.1 {status} private\r\nLocation: https://example.invalid\r\n"
        "Retry-After: 1\r\n\r\nprivate"
    ).encode()
    requests, closed, reads = simulate(monkeypatch, response)
    with pytest.raises(ValueError, match="hosted service request failed") as caught:
        send()
    assert len(requests) == len(closed) == 1 and not reads
    assert "private" not in str(caught.value) and capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "headers, body",
    [
        (b"Content-Length: 1025\r\n", REPLY),
        (b"Content-Length: 123\r\n", REPLY),
        (b"Content-Length: invalid\r\n", REPLY),
        (b"Content-Length: 2\r\nContent-Length: 2\r\n", b"{}"),
        (b"Content-Length: 2\r\nTransfer-Encoding: chunked\r\n", b"{}"),
        (b"Transfer-Encoding: gzip\r\n", REPLY),
        (b"Content-Encoding: gzip\r\n", REPLY),
        (b"", b"{}" + b" " * 1023),
        (b"", b""),
        (b"", b'{"x":0,"x":1}'),
        (b"", b'{"x":"sample-alpha"}'),
        (b"", rb'{"x":"sample-\u0061lpha"}'),
        (b"", rb'{"sample-\u0061lpha":null}'),
        (b"", b'{"extra":{"api_key":"something"}}'),
        (b"", b'{"x":NaN}'),
        (b"", b"not json"),
    ],
    ids=[
        "large",
        "truncated",
        "bad-length",
        "duplicate-length",
        "ambiguous",
        "transfer",
        "compressed",
        "no-length-oversize",
        "missing",
        "duplicate-key",
        "echo",
        "escaped",
        "key-echo",
        "credential-field",
        "nan",
        "malformed",
    ],
)
def test_discard_invalid_or_sensitive_reply(monkeypatch, headers, body):
    requests, closed, reads = simulate(
        monkeypatch, b"HTTP/1.1 200 OK\r\n" + headers + b"\r\n" + body
    )
    with pytest.raises(ValueError) as caught:
        send()
    assert len(requests) == len(closed) == 1
    assert reads in ([], [1025])
    assert "sample-alpha" not in str(caught.value)
    assert caught.value.__context__ is caught.value.__cause__ is None


def test_reject_credential_in_request_before_connection(monkeypatch):
    requests, closed, _ = simulate(monkeypatch, b"")
    with pytest.raises(ValueError):
        send(body=rb'{"messages":[{"content":"sample-\u0061lpha"}]}')
    assert not requests and not closed


def test_exchange_failure_closes_connection_without_public_details(monkeypatch):
    requests, closed, _ = simulate(monkeypatch, TimeoutError("sample-alpha"))
    with pytest.raises(ValueError) as caught:
        send()
    assert "sample-alpha" not in str(caught.value)
    assert caught.value.__context__ is caught.value.__cause__ is None
    assert len(requests) == len(closed) == 1


def test_whole_process_timeout_hides_diagnostics(monkeypatch):
    def stalled(*args, **kwargs):
        raise subprocess.TimeoutExpired("sample-alpha", 1, output=BODY, stderr=REPLY)

    monkeypatch.setattr(transport.subprocess, "run", stalled)
    with pytest.raises(ValueError) as caught:
        send()
    assert caught.value.__context__ is caught.value.__cause__ is None
    assert "sample-alpha" not in str(caught.value)


@pytest.mark.parametrize("times", [[0, 5], [0, 1, 5], [0, 1, 2, 5], [0, 1, 2, 3, 5]])
def test_deadline_includes_admission_connect_and_return(monkeypatch, times):
    requests, _, _ = simulate(
        monkeypatch, b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"
    )
    monkeypatch.setattr(
        transport, "time", SimpleNamespace(monotonic=iter(times).__next__)
    )
    with pytest.raises(ValueError):
        send()
    assert len(requests) == int(len(times) == 5)
