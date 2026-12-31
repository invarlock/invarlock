"""Use the exact authenticated wire text on each independent replay."""

import pytest

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.workflows import contracts, storage
from invarlock.workflows.contracts import encode, read


def test_checkpoint_uses_canonical_body_slice(tmp_path, monkeypatch):
    path, trust, key = generate(tmp_path, selection=["intake"], answer_bytes=8192)
    journal = tmp_path / "journal"
    for role in ("baseline", "subject"):
        assert workflows.collect(path, trust, key, journal, role)["complete"]
    expected = {encode(read(page)["body"]) for page in journal.glob("*.json")}
    checks, serialized = [], []
    authenticate = contracts.authenticate_manifest

    def auth(body, raw, signature):
        if "rows" in body:
            checks.append(raw)
        return authenticate(body, raw, signature)

    def observe(value, **kwargs):
        if isinstance(value, dict) and "rows" in value:
            serialized.append(1)
        return encode(value, **kwargs)

    monkeypatch.setattr(contracts, "authenticate_manifest", auth)
    monkeypatch.setattr(contracts, "encode", observe)
    out = tmp_path / "evidence"
    profile = workflows.publish(path, trust, key, journal, out)
    assert workflows.verify(out, trust) == profile
    assert set(checks) == expected and len(checks) == 3 * len(expected)
    assert serialized == []


def test_printable_reply_size_without_second_json_encoding(monkeypatch):
    text = '{"values":["quote\\"","field"],"test":0}' * 500
    calls = []

    def observe(value):
        calls.append(value)
        return encode(value)

    monkeypatch.setattr(storage, "encode", observe)
    assert storage._reply({"text": text}) == {"text": text}
    assert not calls


def test_printable_reply_size_matches_wire_boundary():
    from base64 import b64encode

    samples = ["", "ë", "line\n", "😄", "".join(map(chr, range(128)))]
    samples.extend(
        "a" * (length - escaped) + ('"\\' * escaped)[:escaped]
        for length in range(1, 64)
        for escaped in range(length + 1)
    )
    for text in samples:
        raw = text.encode()
        expected = (
            {"text": text}
            if len(encode(text)) <= 4 * ((len(raw) + 2) // 3) + 2
            else {"text_b64": b64encode(raw).decode("ascii")}
        )
        assert storage._reply({"text": text}) == expected


def test_checkpoint_envelope_rejects_reencoding_and_substitution(tmp_path):
    from invarlock.evidence_pack_publication import _load_private_key

    _, trust, key = generate(tmp_path, selection=["intake"])
    signer = read(trust)["signer"]
    body = {
        "nested": [{"value": '大阪 🧪 "},\\"signature\\":{', "zero": -0.0}],
        "signature": {"body": [1, True, None, "\n"]},
    }
    signed = contracts.signed(body, _load_private_key(key))
    raw = encode(signed)

    def check(data):
        return contracts.authenticate(contracts.CheckpointWire(data, "page"), signer)

    assert encode(check(raw)) == encode(signed["body"])
    for altered in (
        raw.replace(b'"body":', b'"body": ', 1),
        raw.replace(b'"body":', b'"body":null,"body":', 1),
        raw.replace(b"-0.0", b"0.0"),
        raw.replace(b"-0.0", b"-0.00"),
        raw[:-1],
        raw + b"\n",
        encode({**signed, "extra": True}),
        bytearray(raw),
    ):
        with pytest.raises(ValueError):
            check(altered)


def test_checkpoint_writer_serializes_body_once(tmp_path, monkeypatch):
    from invarlock.evidence_pack_publication import _load_private_key
    from invarlock.workflows import collection

    path, trust, key = generate(tmp_path, selection=["intake"])
    private = _load_private_key(key)
    store = collection.Store(read(path), read(trust), tmp_path, key=private)
    value = {
        "rows": [{"text": '大阪 🧪 "},\\"signature\\":{' * 512, "zero": -0.0}],
        "signature": {"body": [1, True, None, "\n"]},
    }
    expected = encode(contracts.signed(value, private))
    bodies = []

    def observe(obj, **kwargs):
        if isinstance(obj, dict) and ("rows" in obj or "rows" in obj.get("body", {})):
            bodies.append(obj)
        return encode(obj, **kwargs)

    monkeypatch.setattr(contracts, "encode", observe)
    monkeypatch.setattr(collection, "encode", observe)
    page = tmp_path / "checkpoint.json"
    assert store._write(page, value) == page.read_bytes() == expected
    assert len(bodies) == 1
    assert "rows" in bodies[0]


def test_checkpoint_writer_frames_the_authenticated_snapshot(tmp_path, monkeypatch):
    from invarlock.evidence_pack_publication import _load_private_key
    from invarlock.workflows import collection

    path, trust, key = generate(tmp_path, selection=["intake"])
    private = _load_private_key(key)
    pins = read(trust)
    store = collection.Store(read(path), pins, tmp_path, key=private)
    value = {"rows": [{"answer": "before signing"}]}
    sign = contracts.manifest_signature

    def after_signature(raw, signer):
        result = sign(raw, signer)
        value["rows"][0]["answer"] = "after signing"
        return result

    monkeypatch.setattr(contracts, "manifest_signature", after_signature)
    raw = store._write(tmp_path / "page.json", value)
    assert value["rows"][0]["answer"] == "after signing"
    body = contracts.authenticate(contracts.CheckpointWire(raw, "page"), pins["signer"])
    assert body["rows"] == [{"answer": "before signing"}]
