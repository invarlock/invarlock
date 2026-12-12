"""Strict JSON for the restricted K2 runtime, with the original bytes API."""

from __future__ import annotations

import json
import math
from datetime import date, time
from enum import Enum
from json import JSONDecodeError
from uuid import UUID

import numpy as np
from fastapi import HTTPException, Request, Response
from fastapi.routing import APIRoute


def _reject_constant(value):
    raise ValueError("non-finite JSON number")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _scalar(value):
    if isinstance(value, str):
        value.encode("utf-8")
    elif isinstance(value, int):
        if not -(1 << 63) <= value < 1 << 64:
            raise ValueError("integer outside JSON transport range")
    elif isinstance(value, float):
        if not math.isfinite(value):
            _reject_constant(value)
    elif value is not None:
        raise TypeError("unsupported JSON value")
    return value


def _validate(value):
    if isinstance(value, dict):
        for key, item in value.items():
            _scalar(key)
            _validate(item)
    elif isinstance(value, list):
        for item in value:
            _validate(item)
    else:
        _scalar(value)


def loads(raw):
    """Accept UTF-8 bytes or text. Keep decoder failures catchable at call sites."""
    try:
        if isinstance(raw, (bytearray, bytes, memoryview)):
            raw = bytes(raw).decode("utf-8")
        if not isinstance(raw, str):
            raise TypeError("expected JSON text or bytes")
        result = json.loads(
            raw, object_pairs_hook=_object, parse_constant=_reject_constant
        )
        _validate(result)
        return result
    except JSONDecodeError:
        raise
    except (TypeError, ValueError, RecursionError) as error:
        raise JSONDecodeError("Invalid JSON", "", 0) from error


def _normalize(value):
    if isinstance(value, Enum):
        return _normalize(value.value)
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, np.ndarray):
        return _normalize(value.tolist())
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        item = value.item()
        if isinstance(item, np.generic):
            raise TypeError("unsupported NumPy scalar")
        return _normalize(item)
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if type(key) not in (str, int):
                raise TypeError("expected a string or integer JSON key")
            key = str(_scalar(key))
            if key in result:
                raise ValueError("JSON key collision")
            result[key] = _normalize(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    return _scalar(value)


def dumps(content):
    return json.dumps(
        _normalize(content), allow_nan=False, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


class StrictRequest(Request):
    async def json(self):
        if not hasattr(self, "_json"):
            try:
                self._json = loads(await self.body())
            except JSONDecodeError as error:
                raise HTTPException(400, "Invalid JSON") from error
        return self._json


class StrictRoute(APIRoute):
    def get_route_handler(self):
        original = super().get_route_handler()

        async def handler(request: Request):
            return await original(StrictRequest(request.scope, request.receive))

        return handler


class StrictResponse(Response):
    media_type = "application/json"

    def render(self, content):
        return dumps(content)


# Retain the local SGLang helper names used throughout the pinned source.
dumps_json = dumps
SGLangORJSONResponse = StrictResponse


def orjson_response(content, status_code=200):
    return StrictResponse(content=content, status_code=status_code)
