"""Recipient expectations must survive omission, reordering and substitution."""

import json

import pytest

from invarlock.workflows import preflight, publish, verify
from invarlock.workflows.analysis import paired_summary, precision
from invarlock.workflows.grading import grade
from invarlock.workflows.sessions import transition


def test_shared_omission_and_valid_review(tmp_path):
    from examples.workflow_review.generate import generate
    from invarlock.workflows import collect

    plan, trust, key = generate(tmp_path)
    assert preflight(plan, trust)["sessions"] == 28
    source = json.loads(plan.read_text())
    source["workflows"][0]["scenarios"][0]["variants"].pop()
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(source))
    with pytest.raises(ValueError):
        preflight(bad, trust)
    for role in ("baseline", "subject", "checks", "judge"):
        collect(plan, trust, key, tmp_path / "journal", role)
    bundle = tmp_path / "pack"
    publish(plan, trust, key, tmp_path / "journal", bundle)
    result = verify(bundle, trust)
    assert result["verified"] and len(result["workflows"]) == 7
    assert result["policy_result"] == "pass"
    shard = next(bundle.glob("baseline-*.json"))
    shard.write_bytes(shard.read_bytes() + b" ")
    with pytest.raises(ValueError):
        verify(bundle, trust)


def test_precision_and_missing():
    assert precision(144, 2, 0.05) == pytest.approx(0.2467, abs=0.0001)
    assert precision(144, 14, 0.05) == pytest.approx(0.29646, abs=0.0001)
    assert precision(12, 2, 0.05) == pytest.approx(0.8546, abs=0.0001)
    with pytest.raises(ValueError):
        precision(0, 2, 0.05)
    values = paired_summary([(1, 0), (0, 1), (1, None), (None, None)])
    assert values["identification_bounds"] == [-0.5, 0.25]
    assert values["delta"] is None


def test_no_implicit_write_or_duplicate_fields():
    tools = {"read": ["x"], "write": []}
    assert not transition({"x": "a"}, tools, {"call": "set", "key": "x", "value": "b"})[
        "ok"
    ]
    spec = {"kind": "structured", "expected": {"x": None}, "unordered": []}
    assert grade(spec, '{"x":null}', {}) == 1
    assert grade(spec, "{}", {}) == 0
    assert grade(spec, '{"x":1,"x":null}', {}) == 0


def test_external_receipt_requires_exact_review(tmp_path):
    from examples.workflow_review.generate import generate
    from invarlock.workflows import collect, verify_receipt

    path, trust, key = generate(tmp_path, selection=["intake"], reject=True)
    _, other, reviewer = generate(tmp_path / "reviewer", selection=["writing"])
    for role in ("baseline", "subject"):
        collect(path, trust, key, tmp_path / "saved", role)
    pack = tmp_path / "pack"
    publish(path, trust, key, tmp_path / "saved", pack)
    receipt = tmp_path / "receipt.json"
    pin = json.loads(other.read_bytes())["signer"]
    with pytest.raises((OSError, ValueError)):
        verify_receipt(pack, trust, receipt, pin, "recipient")
    verify(
        pack,
        trust,
        receipt=receipt,
        verifier_signing_key=reviewer,
        verifier_identity="recipient",
    )
    assert (
        verify_receipt(pack, trust, receipt, pin, "recipient")["policy_result"]
        == "regression"
    )
    with pytest.raises(ValueError):
        verify_receipt(pack, trust, receipt, pin, "other")


@pytest.mark.parametrize("name", ["workflow.json", "plan.json"])
def test_export_requires_exact_wire_bytes(tmp_path, name):
    from examples.workflow_review.generate import generate
    from invarlock.workflows import collect

    path, trust, key = generate(tmp_path, selection=["intake"])
    journal = tmp_path / "saved"
    for role in ("baseline", "subject"):
        collect(path, trust, key, journal, role)
    pack = tmp_path / "pack"
    publish(path, trust, key, journal, pack)
    file = pack / name
    file.write_bytes(file.read_bytes() + b" ")
    with pytest.raises(ValueError):
        verify(pack, trust)
