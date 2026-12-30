"""Canonical page identities must match the original ordered job arrays."""

import pytest

from examples.workflow_review.generate import generate
from invarlock.workflows import collection, contracts, schedule


def test_sizing_binds_the_same_canonical_jobs_once(tmp_path, monkeypatch):
    path, trust, key = generate(
        tmp_path, selection=["writing"], scenarios=3, batch_size=3, compact=True
    )
    plan = contracts.read(path)
    plan["workflows"][0]["scenarios"][1]["variants"][0]["prompt"] += "é🌐\n\t\0"
    path.write_bytes(contracts.encode(plan))
    trust.write_bytes(
        contracts.encode(contracts.expectations(plan, contracts.read(trust)["signer"]))
    )
    jobs = schedule.jobs(plan, "subject", {})
    groups = list(schedule.pages(plan, "subject", jobs))
    expected = [contracts.digest(group) for group in groups]
    encoded = []
    encode = contracts.encode

    def observe(value, **kwargs):
        if (
            isinstance(value, list)
            and value
            and isinstance(value[0], dict)
            and isinstance(value[0].get("case"), dict)
        ):
            encoded.extend(job["id"] for job in value)
        return encode(value, **kwargs)

    monkeypatch.setattr(contracts, "encode", observe)
    journal = tmp_path / "journal"
    assert collection.collect(path, trust, key, journal, "subject")["complete"]
    assert [
        contracts.read(f)["body"]["jobs"] for f in sorted(journal.glob("*.json"))
    ] == expected
    assert not encoded


def test_count_split_does_not_encode_the_next_page_early(tmp_path, monkeypatch):
    path, _, _ = generate(tmp_path, selection=["analysis"], scenarios=3, batch_size=2)
    plan = contracts.read(path)
    items = schedule.jobs(plan, "subject", {})
    seen = []

    def record(item):
        seen.append(item["id"])
        return contracts.encode(item)

    monkeypatch.setattr(schedule, "encode", record)
    binding = schedule.PageDigest()
    source = schedule.pages(plan, "subject", items, binding)
    for end in (2, 4, 6):
        group = next(source)
        assert seen == [item["id"] for item in items[:end]]
        assert contracts.digest(group) == binding.finish()
    assert list(source) == []


@pytest.mark.parametrize("byte_split", [False, True])
def test_bounded_page_digest_is_fresh_after_a_split(tmp_path, monkeypatch, byte_split):
    path, _, _ = generate(tmp_path, selection=["analysis"], scenarios=3, batch_size=2)
    plan = contracts.read(path)
    items = schedule.jobs(plan, "subject", {})
    if byte_split:
        # Byte splits still need lookahead. Give each job the same short prompt.
        plan["subject"]["batch_size"] = 5
        for item in items:
            item["case"]["prompt"] = "Original"
        limit = 4096 + 2 * (
            max(len(contracts.encode(item)) for item in items)
            + plan["limits"]["bytes"]
            + 8192
        )
        monkeypatch.setattr(schedule.volumes, "page_limit", lambda _: limit)
    binding = schedule.PageDigest()
    source = schedule.pages(plan, "subject", items, binding)
    assert contracts.digest(next(source)) == binding.finish()
    # Even a job already sized for a byte split must be hashed again on resume.
    items[2]["case"]["prompt"] = "Edited 🌐\t\n"
    assert contracts.digest(next(source)) == binding.finish()
    assert contracts.digest(next(source)) == binding.finish()


def test_page_digest_respects_exact_byte_boundary(tmp_path, monkeypatch):
    path, _, _ = generate(tmp_path, selection=["analysis"], scenarios=2, batch_size=4)
    plan = contracts.read(path)
    items = schedule.jobs(plan, "subject", {})
    for j, item in enumerate(items):
        item["case"]["prompt"] = "\n\u0000é🌐" + str(j)
    limit = 4096 + sum(
        len(contracts.encode(item)) + plan["limits"]["bytes"] + 8192
        for item in items[:2]
    )
    for capacity, sizes in ((limit, [2, 2]), (limit - 1, [1, 1, 1, 1])):
        monkeypatch.setattr(
            schedule.volumes, "page_limit", lambda plan, size=capacity: size
        )
        binding = schedule.PageDigest()
        actual = []
        for page in schedule.pages(plan, "subject", items, binding):
            assert binding.finish() == contracts.digest(page)
            actual.append(len(page))
        assert actual == sizes
