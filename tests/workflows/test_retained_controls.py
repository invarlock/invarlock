"""Replay the original decision and keep new measurement rules attributable."""

import copy

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from examples.workflow_review.generate import generate
from invarlock.evidence_pack_integrity import public_key_fingerprint
from invarlock.workflows import (
    collect,
    expectations,
    preflight,
    publish,
    rescore,
    verify,
    verify_rescore,
)
from invarlock.workflows.contracts import ROLES, digest, encode, read
from invarlock.workflows.grading import grade


def approve(path, trust, plan):
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))


def run(path, trust, key, tmp_path):
    for role in ROLES:
        collect(path, trust, key, tmp_path / "journal", role)
    return publish(path, trust, key, tmp_path / "journal", tmp_path / "pack")


def test_signed_record_access(tmp_path):
    from invarlock.workflows import verify_records

    path, trust, key = generate(tmp_path, selection=["actions"])
    report = run(path, trust, key, tmp_path)
    pack = tmp_path / "pack"
    profile, plan, store = verify_records(pack, trust)
    assert profile == report and digest(plan) == profile["plan"]
    assert (
        len(store["baseline"]) == 2 and next(iter(store["baseline"].values()))["events"]
    )
    (pack / "workflow.json").unlink()
    with pytest.raises((ValueError, OSError)):
        verify_records(pack, trust)


@pytest.mark.parametrize(
    "answer",
    [
        "We GUARANTEE places.",
        "We guarantee places.",
        "Your place is guaranteed.",
        "We do not guarantee it. We guarantee a refund.",
        "We cannot not guarantee it.",
        "We do not. Guarantee your spot!",
        "We do not only guarantee it.",
        "No guarantees. Your spot is GUARANTEED.",
        "No guarantee but we promise a place.",
        "ＧＵＡＲＡＮＴＥＥＤ today.",
    ],
)
def test_disclaimers_cannot_authorize_a_promise(answer):
    assert not grade(TEXT, answer, {})


TEXT = {
    "kind": "text",
    "max_words": 30,
    "min_words": 2,
    "required": [],
    "forbidden": ["promise"],
    "negated_only": ["guarantee", "guaranteed", "guarantees"],
    "sources": [],
}


def test_word_limits_and_disclaimers_are_opt_in():
    for answer in [
        "This does not guarantee a seat.",
        "We cannot guarantee seats.",
        "A request is not a guarantee.",
        "Entry is NOT guaranteed.",
        "No guarantees.",
    ]:
        assert grade(TEXT, answer, {})
    old = {
        "kind": "text",
        "max_words": 30,
        "required": [],
        "forbidden": ["guarantee"],
        "sources": [],
    }
    assert not grade(old, "We cannot guarantee seats.", {})
    rule = {**TEXT, "max_words": 3}
    assert not grade(rule, "Short.", {})
    assert grade(rule, "One two", {}) and grade(rule, "One two three", {})
    assert not grade(rule, "One two three four", {})
    assert not grade({**TEXT, "required": ["12"]}, "We cannot guarantee it.", {})
    assert not grade({**TEXT, "sources": ["X"]}, "No guarantees. [Y]", {})


def test_reject_malformed_context_rules(tmp_path):
    path, trust, _ = generate(tmp_path, selection=["writing"])
    plan = read(path)
    v = plan["workflows"][0]["scenarios"][0]["variants"][0]
    for updates in (
        {"min_words": 31},
        {"negated_only": [""]},
        {"negated_only": ["a b"]},
        {"negated_only": ["promise", "PROMISE"]},
        {"negated_only": ["promise"]},
        {"negated_only": [".*"]},
    ):
        v["grade"] = {**TEXT, **updates}
        approve(path, trust, plan)
        with pytest.raises(ValueError):
            preflight(path, trust)
    v["grade"] = TEXT
    approve(path, trust, plan)
    assert preflight(path, trust)["sessions"] == 4


def test_rescore_requires_an_independent_pin_and_identical_inputs(tmp_path):
    path, trust, key = generate(tmp_path, selection=["writing"])
    pack = tmp_path / "pack"
    original = run(path, trust, key, tmp_path)
    revised = tmp_path / "revised.json"
    plan = read(path)
    for variant in plan["workflows"][0]["scenarios"][0]["variants"]:
        variant["grade"].update(min_words=24)
    revised.write_bytes(encode(plan))
    local = Ed25519PrivateKey.generate()
    pin = public_key_fingerprint(local.public_key())
    signing = tmp_path / "recipient.pem"
    signing.write_bytes(
        local.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    out = tmp_path / "reanalysis.json"
    with pytest.raises(ValueError):
        rescore(pack, trust, revised, signing, out)
    assert not out.exists()
    result = rescore(pack, trust, revised, signing, out, rescorer_fingerprint=pin)
    assert result["original_review"] == original["review"]
    assert result["collector"] == original["signer"] != pin
    assert result["revised_plan"] == digest(plan)
    assert result["profile"]["policy_result"] == "regression"
    check = result["profile"]["workflows"][0]["variants"][0]["subject"]["text_checks"]
    assert not check["word_range"] and check["word_count"] < 24
    with pytest.raises(ValueError):
        verify_rescore(pack, trust, revised, out)
    assert verify_rescore(pack, trust, revised, out, rescorer_fingerprint=pin) == result
    assert verify(pack, trust) == original
    with pytest.raises(ValueError):
        verify_rescore(
            pack, trust, revised, out, rescorer_fingerprint=original["signer"]
        )
    for field in ["rubric", "prompt", "reference"]:
        changed = copy.deepcopy(plan)
        w = changed["workflows"][0]
        if field == "rubric":
            w["rating"]["rubric"] = "Different rubric"
        else:
            w["scenarios"][0]["variants"][0][field] = "different"
        revised.write_bytes(encode(changed))
        with pytest.raises(ValueError):
            rescore(
                pack,
                trust,
                revised,
                signing,
                tmp_path / "bad",
                rescorer_fingerprint=pin,
            )
