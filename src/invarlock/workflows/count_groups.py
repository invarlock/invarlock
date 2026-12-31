"""Bound the token-count protocol independently of generation concurrency."""

from collections.abc import Iterable, Iterator

from .contracts import PAGE_LIMIT, encode, require
from .sessions import Session

_MAX_COUNTS = 64
_EMPTY_FRAME = len(b'{"messages":[],"op":"count"}\n')


def _bound(session: Session) -> int:
    """Avoid a second serialization when even maximal JSON escaping fits."""
    messages = session.messages
    if type(messages) is not list:
        return PAGE_LIMIT + 1
    size = 2  # Array delimiters.
    for message in messages:
        if type(message) is not dict:
            return PAGE_LIMIT + 1
        size += 3  # Object delimiters and a possible comma.
        for key, value in message.items():
            if type(key) is not str or type(value) is not str:
                return PAGE_LIMIT + 1
            # Validate UTF-8 before grouping, including isolated surrogates.
            try:
                if not key.isascii():
                    key.encode()
                if not value.isascii():
                    value.encode()
            except UnicodeEncodeError:
                return PAGE_LIMIT + 1
            # Four quotes, colon, comma and at most six bytes per character.
            size += 6 + 6 * (len(key) + len(value))
    return size


def _exact(session: Session) -> int:
    return len(encode(session.messages, newline=False))


def count_groups(sessions: Iterable[Session]) -> Iterator[list[Session]]:
    """Pack consecutive count inputs, including JSON separators and final newline."""
    group: list[Session] = []
    used = _EMPTY_FRAME
    exact = False
    for session in sessions:
        size = _exact(session) if exact else _bound(session)
        if not exact and used + 1 + size > PAGE_LIMIT:
            # Refine the pending group once. Keep exact sizes across a byte
            # split, since the first session of the next group is already sized.
            exact = True
            used = _EMPTY_FRAME + sum(map(_exact, group)) + max(0, len(group) - 1)
            size = _exact(session)
        if group and used + 1 + size > PAGE_LIMIT:
            yield group
            group = []
            used = _EMPTY_FRAME
        require(_EMPTY_FRAME + size <= PAGE_LIMIT, "worker input exceeds frame limit")
        used += size + int(bool(group))
        group.append(session)
        if len(group) == _MAX_COUNTS:
            yield group
            group = []
            used = _EMPTY_FRAME
            exact = False
    if group:
        yield group
