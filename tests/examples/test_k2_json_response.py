"""Exercise the restricted codec without installing the server stack in core CI."""

import asyncio
import importlib.util
import sys
from datetime import date, time
from enum import Enum
from json import JSONDecodeError
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import numpy as np
import pytest


@pytest.fixture
def codec(monkeypatch):
    # Only the HTTP boundary is a fixture. Load the same module copied into SGLang.
    class Request:
        def __init__(self, scope, receive):
            self.scope, self.receive = scope, receive

        async def body(self):
            return await self.receive()

    class Route:
        def get_route_handler(self):
            return self.endpoint

    class Response:
        def __init__(self, content, status_code):
            self.body, self.status_code = self.render(content), status_code

    monkeypatch.setitem(
        sys.modules,
        "fastapi",
        SimpleNamespace(HTTPException=RuntimeError, Request=Request, Response=Response),
    )
    monkeypatch.setitem(sys.modules, "fastapi.routing", SimpleNamespace(APIRoute=Route))
    path = Path(__file__).parents[2] / "examples/qualification/k2_json_response.py"
    spec = importlib.util.spec_from_file_location(
        "examples.qualification.k2_json_response", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bytes_and_normalized_values(codec):
    class Kind(Enum):
        TEXT = "é"

    value = {
        7: (Kind.TEXT, None, True, -(2**63), 2**64 - 1),
        "numbers": [np.array([1, 2]), np.float32(1.25), np.int64(3), np.bool_(False)],
        "metadata": [date(2026, 1, 1), time(1, 2, 3), UUID(int=1)],
    }
    expected = (
        '{"7":["é",null,true,-9223372036854775808,18446744073709551615],'
        '"numbers":[[1,2],1.25,3,false],'
        '"metadata":["2026-01-01","01:02:03","00000000-0000-0000-0000-000000000001"]}'
    )
    response = codec.orjson_response(value, status_code=201)
    assert isinstance(response, codec.SGLangORJSONResponse)
    assert response.media_type == "application/json"
    assert response.status_code == 201
    assert response.body == codec.dumps_json(value) == expected.encode()
    for raw in (
        expected,
        response.body,
        bytearray(response.body),
        memoryview(response.body),
    ):
        assert codec.dumps(codec.loads(raw)) == response.body


@pytest.mark.parametrize(
    "raw",
    [
        None,
        b"\xff",
        "{",
        '{"a":0,"a":1}',
        r'"\ud800"',
        "NaN",
        "1e1000",
        str(-(2**63) - 1),
        str(2**64),
        "[" * 2000 + "]" * 2000,
    ],
)
def test_decode_rejects_invalid_data(codec, raw):
    with pytest.raises(JSONDecodeError):
        codec.loads(raw)


@pytest.mark.parametrize(
    "value, error",
    [
        ({1: 1, "1": 2}, ValueError),
        ({False: 0}, TypeError),
        (b"raw", TypeError),
        ([float("inf")], ValueError),
        (np.nan, ValueError),
        (2**64, ValueError),
        ("\ud800", UnicodeError),
    ],
)
def test_encode_rejects_ambiguous_or_invalid_data(codec, value, error):
    with pytest.raises(error):
        codec.orjson_response(value)


def test_json_route_reuses_body_and_rejects_before_endpoint_work(codec):
    dispatched = []

    async def handle(request):
        body = await request.json()
        assert await request.json() is body
        dispatched.append(body)
        return codec.orjson_response(body)

    route = codec.StrictRoute()
    route.endpoint = handle
    handler = route.get_route_handler()

    def invoke(raw):
        chunks = iter([raw])

        async def receive():
            return next(chunks)

        return asyncio.run(handler(codec.Request({}, receive)))

    assert invoke(b'{"ok":true}').body == b'{"ok":true}'
    with pytest.raises(RuntimeError) as error:
        invoke(b'{"a":0,"a":1}')
    assert error.value.args == (400, "Invalid JSON")
    assert dispatched == [{"ok": True}]
