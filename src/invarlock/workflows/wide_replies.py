"""Transport wide continuous worker completions separately from stored replies."""

from base64 import b64decode, b64encode
from copy import deepcopy
from typing import NamedTuple

from .contracts import MIB, PAGE_LIMIT, Doc, encode, fields, require

_MAX_REQUESTS = 512
_MAX_ENCODED = 4 * ((MIB + 2) // 3)
_EMPTY_FRAME_BYTES = len(b'{"active":[],"cancelled":[],"done":[]}\n')


def _pack(text: str) -> str:
    require(len(text) <= MIB, "oversized wide reply")
    raw = text.encode("utf-8")
    require(len(raw) <= MIB, "oversized wide reply")
    return b64encode(raw).decode("ascii")


def _unpack(text: str) -> str:
    require(len(text) <= _MAX_ENCODED, "oversized wide reply")
    raw = b64decode(text, validate=True)
    # Strict decoding alone accepts nonzero pad bits in the final quantum.
    require(len(raw) <= MIB, "oversized wide reply")
    require(b64encode(raw).decode("ascii") == text, "noncanonical wide reply")
    return raw.decode("utf-8")


def _convert(result: Doc, *, packing: bool) -> Doc:
    fields(result, "active done cancelled")
    active, done, cancelled = result["active"], result["done"], result["cancelled"]
    require(
        all(
            isinstance(v, list) and len(v) <= _MAX_REQUESTS
            for v in (active, done, cancelled)
        )
        and len(active) + len(done) <= _MAX_REQUESTS,
        "invalid wide tick size",
    )
    source, target = ("text", "text_b64") if packing else ("text_b64", "text")
    entries: list[Doc] = []
    texts: list[str] = []
    wire_bytes = 0
    for item in done:
        fields(item, "id reply")
        reply = item["reply"]
        require(
            isinstance(reply, dict)
            and target not in reply
            and isinstance(reply.get(source), str),
            "invalid wide reply text",
        )
        value = reply[source]
        converted = _pack(value) if packing else _unpack(value)
        wire_bytes += len(converted if packing else value)
        require(wire_bytes <= PAGE_LIMIT, "oversized wide tick")
        texts.append(converted)
        # Keep downstream fields unchanged, including any unrecognized keys.
        meta = deepcopy(reply)
        del meta[source]
        meta["text_b64"] = ""
        entries.append({"id": item["id"], "reply": meta})

    ids = [*active, *cancelled, *(item["id"] for item in entries)]
    require(
        all(isinstance(key, str) and key for key in ids) and len(set(ids)) == len(ids),
        "invalid wide tick identities",
    )
    frame = {"active": active.copy(), "cancelled": cancelled.copy(), "done": entries}
    # Empty decode quanta carry only identities. An ASCII character needs
    # at most six JSON bytes, plus two quotes and at most one comma per ID.
    # Fall back to the exact envelope near the limit or for non-ASCII.
    if not entries and all(type(key) is str and key.isascii() for key in ids):
        bound = _EMPTY_FRAME_BYTES + 6 * sum(map(len, ids)) + 3 * len(ids)
        if bound <= PAGE_LIMIT:
            return frame
    # Base64 is JSON-safe ASCII. Count only the envelope here, avoiding a
    # second serialization of the complete payload at the pipe boundary.
    # With sparse completions the live IDs dominate the envelope. Bound
    # their maximum escaped size and still serialize every reply field.
    # Near the limit fall back to sizing the complete frame exactly.
    fits = False
    if active and entries and all(type(key) is str and key.isascii() for key in active):
        bound = 6 * sum(map(len, active)) + 3 * len(active)
        fits = len(encode({**frame, "active": []})) + wire_bytes + bound <= PAGE_LIMIT
    require(
        fits or len(encode(frame)) + wire_bytes <= PAGE_LIMIT, "oversized wide tick"
    )
    for item, text in zip(entries, texts, strict=True):
        reply = item["reply"]
        del reply["text_b64"]
        reply[target] = text
    return frame


def pack_tick(result: Doc) -> Doc:
    """Encode every wide completion, including ordinary unescaped text."""
    return _convert(result, packing=True)


def unpack_tick(result: Doc) -> Doc:
    """Restore the regular reply shape before session and evidence checks."""
    return _convert(result, packing=False)


class QuietTick(NamedTuple):
    """One worker's last validated wide tick with no completed or cancelled IDs."""

    wire: bytes
    active: tuple[str, ...]

    @classmethod
    def remember(cls, result: Doc, wire: bytes) -> "QuietTick | None":
        # Only call after pack_tick or unpack_tick. Bound even a noncanonical
        # frame from a worker. Never retain completions, messages or replies.
        if len(wire) > 64 * 1024 or result["done"] or result["cancelled"]:
            return None
        return cls(wire, tuple(result["active"]))

    def result(self) -> Doc:
        return {"active": list(self.active), "cancelled": [], "done": []}
