"""Lossless wide worker replies, independently of durable transcript encoding."""

from base64 import b64encode
from types import SimpleNamespace

import pytest

from invarlock.workflows.continuous import _results
from invarlock.workflows.contracts import MIB, PAGE_LIMIT, digest, encode
from invarlock.workflows.wide_replies import pack_tick, unpack_tick


def tick(text, count=1):
    done = []
    for i in range(count):
        key = digest(i)
        done.append(
            {
                "id": key,
                "reply": {
                    "text": text,
                    "request_id": key,
                    "rendered": key,
                    "elapsed_ms": 123,
                    "input_tokens": 128,
                    "output_tokens": 2048,
                    "finish": "length",
                    "tokens": {
                        "sha256": key,
                        "stop_id": None,
                        "worker": digest("worker"),
                        "ordinal": i,
                        "width": count,
                        "cohort": digest("cohort"),
                    },
                },
            }
        )
    return {"active": [], "cancelled": [], "done": done}


@pytest.mark.parametrize(
    "invalid",
    [None, 1, True, {}, [], "?", "TQ", "TQ==\n", "TQ===", "TR==", "é", "/w=="],
)
def test_reject_invalid_wide_text(invalid):
    wire = pack_tick(tick("M"))
    wire["done"][0]["reply"]["text_b64"] = invalid
    with pytest.raises(ValueError):
        unpack_tick(wire)


@pytest.mark.parametrize("transform", [pack_tick, unpack_tick])
def test_reject_missing_mixed_and_malformed_frames(transform):
    for result in (
        None,
        {},
        {"active": [], "done": []},
        {**tick(""), "extra": 1},
        {**tick(""), "cancelled": "a"},
        {**tick(""), "active": [True]},
        {**tick(""), "done": None},
        {**tick(""), "done": ["bad"]},
        {**tick(""), "done": [{"id": "a", "reply": {"text": "M", "text_b64": "TQ=="}}]},
        {**tick(""), "done": [{"id": "a", "reply": {}}]},
        {**tick(""), "done": [{"id": "a", "reply": None}]},
        {**tick(""), "done": [{"id": "a"}]},
        {**tick(""), "done": [{"reply": {"text": "M"}}]},
    ):
        with pytest.raises(ValueError):
            transform(result)


@pytest.mark.parametrize("transform", [pack_tick, unpack_tick])
def test_reject_duplicate_or_mismatched_tick_identities(transform):
    result = tick("same", 2)
    if transform is unpack_tick:
        result = pack_tick(result)
    one, two = result["done"]
    for invalid in (
        {**result, "done": [one, one]},
        {**result, "done": [one, {**two, "id": None}]},
        {**result, "done": [one, {**two, "unexpected": True}]},
        {**result, "active": [two["id"]]},
        {**result, "cancelled": [one["id"]]},
        {**result, "active": ["overlap"], "cancelled": ["overlap"]},
    ):
        with pytest.raises(ValueError):
            transform(invalid)


def test_one_canonical_encoding_including_empty_text():
    result = tick("")
    wire = pack_tick(result)
    with pytest.raises(ValueError):
        unpack_tick(result)
    with pytest.raises(ValueError):
        pack_tick(wire)


@pytest.mark.parametrize("value", [True, [], None, b"hello", "\ud800"])
def test_reject_wrong_worker_text(value):
    with pytest.raises(ValueError):
        pack_tick(tick(value))


def test_wide_limits_include_padding_and_decoded_bytes():
    single = tick("é" * (MIB // 2))
    assert unpack_tick(pack_tick(single)) == single
    with pytest.raises(ValueError):
        pack_tick(tick("é" * (MIB // 2 + 1)))
    with pytest.raises(ValueError):
        pack_tick(tick("x" * (MIB + 1)))
    wire = pack_tick(tick(""))
    for extra in (1, 3):
        # An extra byte may still fit the same padded base64 quantum.
        encoded = b64encode(b"a" * (MIB + extra)).decode()
        wire["done"][0]["reply"]["text_b64"] = encoded
        with pytest.raises(ValueError):
            unpack_tick(wire)


def test_exact_frame_limit_includes_headers_and_newline(monkeypatch):
    from invarlock.workflows import wide_replies

    result = tick("☃\x00", 2)
    result.update(active=["live"], cancelled=["stopped"])
    wire = pack_tick(result)
    limit = len(encode(wire))
    monkeypatch.setattr(wide_replies, "PAGE_LIMIT", limit)
    assert unpack_tick(pack_tick(result)) == result
    monkeypatch.setattr(wide_replies, "PAGE_LIMIT", limit - 1)
    with pytest.raises(ValueError, match="oversized wide tick"):
        pack_tick(result)
    with pytest.raises(ValueError, match="oversized wide tick"):
        unpack_tick(wire)


@pytest.mark.parametrize("transform", [pack_tick, unpack_tick])
def test_reject_excessive_completion_count_or_total_text(transform):
    result = tick("", 513)
    if transform is unpack_tick:
        for item in result["done"]:
            del item["reply"]["text"]
            item["reply"]["text_b64"] = ""
    with pytest.raises(ValueError):
        transform(result)
    result = tick("x" * MIB, 13)
    if transform is unpack_tick:
        encoded = b64encode(b"x" * MIB).decode()
        for item in result["done"]:
            del item["reply"]["text"]
            item["reply"]["text_b64"] = encoded
    with pytest.raises(ValueError):
        transform(result)


@pytest.mark.parametrize("text", ["", "plain", '☃🌐\n\t\x00"\\'])
def test_wide_reply_no_aliasing_or_lost_fields(text):
    original = tick(text, 2)
    original.update(active=["live"], cancelled=["cancelled"])
    original["done"][0]["reply"]["extra"] = "check downstream"
    before = encode(original)
    wire = pack_tick(original)
    item = wire["done"][0]["reply"]
    assert "text" not in item
    assert item["text_b64"] == b64encode(text.encode()).decode("ascii")
    packed = encode(wire)
    restored = unpack_tick(wire)
    assert encode(restored) == before
    restored["cancelled"].clear()
    restored["done"][0]["reply"]["tokens"]["ordinal"] = 9
    assert encode(wire) == packed
    wire["active"].clear()
    item["tokens"]["ordinal"] = 9
    assert encode(original) == before


def test_wide_empty_tick_and_existing_identity_checks():
    empty = {"active": ["ongoing"], "cancelled": ["aborted"], "done": []}
    assert unpack_tick(pack_tick(empty)) == empty
    wire = pack_tick(tick("done"))
    item = wire["done"][0]
    key = item["id"]
    live = {key: SimpleNamespace(count={"rendered": key, "input_tokens": 128})}
    assert _results(unpack_tick(wire), live, {})[0][1]["text"] == "done"
    item["reply"]["rendered"] = digest("different")
    with pytest.raises(ValueError, match="unmatched engine reply"):
        _results(unpack_tick(wire), live, {})


@pytest.mark.parametrize("width,size", [(128, 32768), (256, 32768), (512, 16384)])
def test_simultaneous_worst_case_escape_burst(width, size):
    text = "\x00" * size
    assert width * (len(encode(text)) - 3) > PAGE_LIMIT
    result = tick(text, width)
    wire = pack_tick(result)
    assert len(encode(wire)) <= PAGE_LIMIT
    assert unpack_tick(wire) == result


@pytest.mark.parametrize("transform", [pack_tick, unpack_tick])
def test_quiet_wide_tick_avoids_reencoding_but_keeps_exact_limit(
    monkeypatch, transform
):
    from invarlock.workflows import wide_replies

    frames = []

    def observe(frame):
        frames.append(frame)
        return encode(frame)

    monkeypatch.setattr(wide_replies, "encode", observe)
    frame = {
        "active": [digest(i) for i in range(256)],
        "cancelled": ["x\0"],
        "done": [],
    }
    copy = transform(frame)
    assert copy == frame and not frames
    copy["active"].clear()
    assert len(frame["active"]) == 256
    with pytest.raises(ValueError):
        transform({**frame, "cancelled": ["\ud800"]})
    limit = len(encode(frame))
    monkeypatch.setattr(wide_replies, "PAGE_LIMIT", limit)
    assert transform(frame) == frame
    monkeypatch.setattr(wide_replies, "PAGE_LIMIT", limit - 1)
    with pytest.raises(ValueError, match="oversized wide tick"):
        transform(frame)
