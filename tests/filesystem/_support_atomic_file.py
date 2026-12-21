"""Inject failures between atomic payload creation and stream ownership."""

from __future__ import annotations

import pytest

from invarlock.filesystem import atomic_file


def fail_payload_fdopen(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Return the payload descriptors opened while stream creation fails."""
    real_open = atomic_file.os.open
    opened: list[int] = []

    def _tracked_open(path, flags, *args, **kwargs):
        descriptor = real_open(path, flags, *args, **kwargs)
        if path == "payload":
            opened.append(descriptor)
        return descriptor

    def _fail_fdopen(_descriptor: int, _mode: str, **_kwargs):
        raise RuntimeError("injected stream construction failure")

    monkeypatch.setattr(atomic_file.os, "open", _tracked_open)
    monkeypatch.setattr(atomic_file.os, "fdopen", _fail_fdopen)
    return opened
