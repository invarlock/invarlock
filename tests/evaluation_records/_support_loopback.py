"""Reserve a real HTTP listener before its address enters a frozen protocol."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
from types import ModuleType
from typing import Any, Self
from unittest.mock import patch


class LoopbackServer(HTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), BaseHTTPRequestHandler)

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/v1/tasks"

    def _attach(
        self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler]
    ) -> Self:
        assert address == self.server_address
        self.RequestHandlerClass = handler
        return self

    def make_server(
        self, service: ModuleType, *args: Any, **kwargs: Any
    ) -> tuple[Self, dict[str, Any]]:
        # The example derives task digests before constructing its HTTPServer.
        # Keep its endpoint validation and handler, reusing the listening socket.
        with patch.object(service, "HTTPServer", self._attach):
            server, clients = service.make_server(*args, **kwargs)
        assert server is self
        return self, clients
