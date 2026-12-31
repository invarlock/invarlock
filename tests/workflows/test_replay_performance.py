"""Keep replay costs proportional to the signed pages and the volumes they occupy."""

import shutil

import pytest

from examples.workflow_review.generate import generate
from invarlock import captured_contracts
from invarlock.evidence_pack_publication import _load_private_key
from invarlock.workflows import collection, contracts
from invarlock.workflows.contracts import digest, encode, read
from invarlock.workflows.schedule import jobs, session


@pytest.fixture
def pages(tmp_path):
    path, pins, key = generate(
        tmp_path, selection=["analysis"], scenarios=3, batch_size=1, compact=True
    )
    plan, trust = read(path), read(pins)
    root = tmp_path / "evidence"
    root.mkdir()
    store = collection.Store(plan, trust, root, key=_load_private_key(key))
    for index, job in enumerate(jobs(plan, "baseline", {})):
        turn = session(plan, "baseline", job)
        turn.apply(
            {
                "finish": "stop",
                "text": "done",
                "input_tokens": sum(
                    2 + len(m["content"].split()) for m in turn.messages
                ),
                "rendered": digest(turn.messages),
                "output_tokens": 1,
                "elapsed_ms": 1,
            }
        )
        store._write(
            root / f"baseline-{index:06d}.json",
            {
                **store._base("baseline", index, [job]),
                "receipt": {"model": digest(plan["baseline"]), "synthetic": True},
                "ended_ns": 1,
                "attempts": [{"attempt": 1, "started_ns": 0, "status": "completed"}],
                "rows": [turn.record()],
            },
        )
    return plan, trust, root


def test_one_pin_per_volume_and_authentication_per_page(pages, monkeypatch):
    plan, trust, root = pages
    locations = {}
    for index, page in enumerate(sorted(root.glob("*.json"))):
        volume = root / f"volume-{index // 3:04d}"
        volume.mkdir(exist_ok=True)
        locations[page.name] = volume.name
        page.rename(volume / page.name)

    pins, checks = [], []
    original = captured_contracts.pinned_directory
    verify = collection.authenticate

    def pin(path, *, create=False):
        pins.append(path.name)
        return original(path, create=create)

    def authenticate(value, signer):
        body = verify(value, signer)
        checks.append(body["index"])
        return body

    monkeypatch.setattr(captured_contracts, "pinned_directory", pin)
    monkeypatch.setattr(collection, "authenticate", authenticate)
    for _ in range(2):
        store = collection.Store(plan, trust, root, locations=locations)
        assert store.stage("baseline")
        assert len(store.records["baseline"]) == 6
    assert checks == list(range(6)) * 2
    assert pins == ["volume-0000", "volume-0001"] * 2

    last = root / "volume-0001" / "baseline-000005.json"
    document = read(last)
    document["body"]["ended_ns"] += 1
    last.write_bytes(encode(document))
    with pytest.raises(ValueError, match="signature"):
        collection.Store(plan, trust, root, locations=locations).stage("baseline")


def test_replay_rejects_replaced_volume_even_with_identical_pages(pages, monkeypatch):
    plan, trust, root = pages
    verify = collection.authenticate

    def replace(value, signer):
        body = verify(value, signer)
        if body["index"] == 1:
            original = root.rename(root.with_name("original"))
            shutil.copytree(original, root)
        return body

    monkeypatch.setattr(collection, "authenticate", replace)
    with pytest.raises(
        captured_contracts.CapturedIntegrityError, match="directory source"
    ):
        collection.Store(plan, trust, root).stage("baseline")


def test_plan_serialized_once_per_validation_without_reusing_approval(
    pages, monkeypatch
):
    plan, trust, _ = pages
    calls = []

    def record(value):
        if value is plan:
            calls.append(1)
        return encode(value)

    monkeypatch.setattr(contracts, "encode", record)
    contracts.validate(plan, trust)
    assert len(calls) == 1
    plan["workflows"][0]["scenarios"].pop()
    with pytest.raises(ValueError, match="approved inventory mismatch"):
        contracts.validate(plan, trust)
    assert len(calls) == 2
