"""A page must reserve its observed runtime receipt before starting work."""

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from invarlock.workflows import collect, expectations, storage
from invarlock.workflows.contracts import digest, encode, read, signed
from invarlock.workflows.providers import DockerWorker, receipt_check
from invarlock.workflows.schedule import jobs
from tests.workflows.test_continuous import install, setup_plan


@pytest.mark.parametrize("compact", [True, False])
def test_runtime_receipt_reserved_before_admission(tmp_path, monkeypatch, compact):
    path, trust, key = setup_plan(tmp_path, "analysis", count=1)
    plan = read(path)
    if compact:
        plan["checkpoint_encoding"] = "replies-v1"
    plan["limits"]["bytes"] = 64
    group = jobs(plan, "subject", {})[:1]
    initial = storage.reserve(plan, "subject", group)
    machines = install(monkeypatch)
    init = DockerWorker.__init__

    def with_metadata(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.receipt.update(torch="\0" * 1800, cuda="λ" * 500)
        receipt_check(plan["subject"], self.receipt)

    monkeypatch.setattr(DockerWorker, "__init__", with_metadata)
    journal = tmp_path / "journal"

    def run(limit):
        plan["limits"]["journal_bytes"] = limit
        path.write_bytes(encode(plan))
        trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
        return collect(path, trust, key, journal, "subject", max_batches=1)

    with pytest.raises(ValueError, match="capacity before admission"):
        run(initial + storage.marker_bytes(plan))
    assert not list(journal.iterdir())
    assert machines and not machines[0].adds

    if compact:
        # The ordinary row reserve and the observed header each fit a 32 KiB
        # page alone. Together they would exceed it, even with a large journal.
        plan["limits"]["bytes"] = 16384
        plan["packaging"] = {
            "format": "invarlock/workflow-volumes-v1",
            "volume_bytes": 65536,
            "total_bytes": 1048576,
            "max_volumes": 16,
        }
        with pytest.raises(ValueError, match="page capacity before admission"):
            run(1048576)
        assert not list(journal.iterdir())
        assert not machines[-1].adds
        del plan["packaging"]
        plan["limits"]["bytes"] = 64

    run(65536)
    checkpoint = journal / "subject-000000.json"
    receipt = read(checkpoint)["body"]["receipt"]
    bound = storage.reserve(plan, "subject", group, receipt=receipt)
    assert initial < checkpoint.stat().st_size <= bound
    ordinary = dict(receipt, torch="fixture", cuda="fixture")
    assert storage.reserve(plan, "subject", group, receipt=ordinary) == initial
    # One receipt even when the durable page contains multiple rows.
    pair = jobs(plan, "subject", {})[:2]
    assert (
        storage.reserve(plan, "subject", pair, receipt=receipt)
        - storage.reserve(plan, "subject", pair)
        == bound - initial
    )


def test_maximum_signed_page_header_matches_reservation():
    # Combine the widest metadata fields across all workflow stages.
    clock = 2**63 - 1
    receipt = {"torch": "x" * 5000}
    body = {
        "format": "invarlock/workflow-checkpoint-v1",
        "role": "baseline",
        "plan": digest("plan"),
        "jobs": digest("jobs"),
        "index": 199999,
        "attempts": [
            {
                "attempt": i,
                "started_ns": clock,
                "status": "unresolved" if i < 8 else "completed",
            }
            for i in range(1, 9)
        ],
        "ended_ns": clock,
        "receipt": receipt,
        "rows": [],
    }
    raw = encode(signed(body, Ed25519PrivateKey.generate()))
    plan = {"checkpoint_encoding": "replies-v1"}
    assert storage.reserve(plan, "baseline", [], receipt=receipt) == len(raw)
    plan["packaging"] = {"volume_bytes": 65536}
    with pytest.raises(ValueError, match="page capacity before admission"):
        storage.reserve(plan, "baseline", [], receipt={"torch": "\0" * 6000})


@pytest.mark.parametrize("runner", ["synthetic", "r" * 151 + "@" + digest("runner")])
def test_software_receipts_fit_ordinary_header(runner):
    plan = {"checkpoint_encoding": "replies-v1"}
    checks = [{"rule": {"kind": "repair", "tests": [[1, 2]]}}]
    with_runner = storage.reserve(plan, "checks", checks, receipt={"runner": runner})
    assert with_runner == storage.reserve(plan, "checks", checks)
