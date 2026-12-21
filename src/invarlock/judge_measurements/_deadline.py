"""Whole-request deadlines for live judge calls."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def request_deadline(seconds: float) -> Iterator[None]:
    """Keep the deadline active through nested connection and SDK cancellation."""
    # Only live collection needs the HTTP clients' asynchronous runtime.
    from anyio import current_time, fail_after

    with fail_after(seconds) as scope:
        try:
            yield
        except Exception:
            if current_time() >= scope.deadline:
                raise TimeoutError from None
            raise
        # A provider may absorb cancellation or block the timer callback.
        if current_time() >= scope.deadline:
            raise TimeoutError
