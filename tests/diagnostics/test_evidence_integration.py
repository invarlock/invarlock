"""The opt-in numerical method travels through the existing signed envelope."""

from __future__ import annotations

import json

import pytest

from invarlock.diagnostics import (
    canonical_observation_bytes,
    moe_drop_observation,
    moe_routing_observation,
    overflow_observation,
    rmt_observation,
    rounding_observation,
    spectral_observation,
)
from invarlock.evidence_pack import EvidenceObservation, verify_comparison_evidence
from invarlock.evidence_pack_contract import canonical_json_bytes
from tests.evidence_packs._support_publication import _publish, _verification_anchors


def test_smaller_gram_is_authenticated_without_changing_acceptance(tmp_path):
    payload = canonical_observation_bytes(
        rmt_observation([[-1.0] * 8, [1.0] * 8], method="smaller_gram")
    )
    observation = EvidenceObservation(
        observation_id="rmt-summary", scope="subject", kind="rmt", payload=payload
    )
    pack, policy, fingerprint, runtimes, _key, arguments = _publish(
        tmp_path, observations=(observation,)
    )
    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )
    assert result.status == 0
    assert result.payload["policy_verdict"] == "pass"
    assert result.payload["observations"][0]["kind"] == "rmt"
    path = pack / "observations/rmt-summary.json"
    raw = path.read_bytes()
    assert b"column_standardized_smaller_gram_eigh" in raw
    path.chmod(0o644)
    path.write_bytes(
        raw.replace(
            b"column_standardized_smaller_gram_eigh",
            b"column_standardized_covariance_eigh",
        )
    )
    rejected = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )
    assert rejected.payload["integrity_ok"] is False


def test_arithmetic_observations_are_advisory_and_authenticated(tmp_path):

    observations = tuple(
        EvidenceObservation(
            observation_id="arithmetic-" + value["kind"],
            scope="subject",
            kind=value["kind"],
            payload=canonical_observation_bytes(value),
        )
        for value in (
            rounding_observation([0.25, 1.75], [2.0, 0.0], axis=0, permutation=[1, 0]),
            spectral_observation([[2.0, 0.0], [0.0, 1.0]], rank_limit=1),
            overflow_observation([[127, 1, -1]], bits=8),
        )
    )
    pack, policy, fingerprint, runtimes, _, arguments = _publish(
        tmp_path, observations=observations
    )

    def verify():
        return verify_comparison_evidence(
            pack,
            policy_path=policy,
            **_verification_anchors(arguments),
            expected_runtime_digests=runtimes,
            expected_signer_fingerprint=fingerprint,
        )

    result = verify()
    assert result.status == 0 and result.payload["integrity_ok"] is True
    assert result.payload["policy_verdict"] == "pass"
    assert {o["kind"] for o in result.payload["observations"]} == {
        "rounding",
        "spectral",
        "overflow",
    }
    for kind, before, after in (
        ("rounding", b'"axis":0', b'"axis":1'),
        ("spectral", b'"rank_limit":1', b'"rank_limit":2'),
        ("overflow", b'"bits":8', b'"bits":9'),
    ):
        path = pack / f"observations/arithmetic-{kind}.json"
        original = path.read_bytes()
        assert before in original
        path.chmod(0o644)
        path.write_bytes(original.replace(before, after))
        assert verify().payload["integrity_ok"] is False
        path.write_bytes(original)


def test_routing_observation_is_advisory_and_authenticated(tmp_path):

    value = moe_routing_observation([[0]], [[1]], [[-1]], [[0]], num_experts=2)
    item = EvidenceObservation(
        observation_id="sparse-delivery",
        scope="comparison",
        kind=value["kind"],
        payload=canonical_observation_bytes(value),
    )
    pack, policy, fingerprint, runtimes, _, arguments = _publish(
        tmp_path, observations=(item,)
    )

    def verify():
        return verify_comparison_evidence(
            pack,
            policy_path=policy,
            **_verification_anchors(arguments),
            expected_runtime_digests=runtimes,
            expected_signer_fingerprint=fingerprint,
        )

    accepted = verify()
    assert accepted.status == 0 and accepted.payload["integrity_ok"] is True
    assert accepted.payload["policy_verdict"] == "pass"
    assert accepted.payload["observations"][0]["kind"] == "moe_routing"
    path = pack / "observations/sparse-delivery.json"
    path.chmod(0o644)
    original = path.read_bytes()
    assert b'"newly_unrouted_tokens":1' in original
    path.write_bytes(
        original.replace(b'"newly_unrouted_tokens":1', b'"newly_unrouted_tokens":0')
    )
    assert verify().payload["integrity_ok"] is False


@pytest.mark.parametrize(
    ("threshold", "verdict", "status"), [(-100.0, "pass", 0), (-10.0, "fail", 7)]
)
@pytest.mark.parametrize(
    ("value", "field"),
    [
        pytest.param(rounding_observation([0.25], [0]), "changed", id="rounding"),
        pytest.param(
            overflow_observation([[127, 1, -1]], bits=8), "bits", id="overflow"
        ),
        pytest.param(
            moe_routing_observation([[0]], [[1]], [[-1]], [[0]], num_experts=2),
            "newly_unrouted_tokens",
            id="routing",
        ),
        pytest.param(
            moe_drop_observation([[0.5]], [[0]]), "dropped_assignments", id="gate-only"
        ),
        pytest.param(
            moe_drop_observation([[0.5]], [[0]], expert_output_l2=[[4]]),
            "dropped_assignments",
            id="gate-and-norm",
        ),
        pytest.param(
            moe_drop_observation([[0.5]], [[0.5]]), "dropped_assignments", id="no-drop"
        ),
    ],
)
def test_observation_preserves_signed_decision(
    tmp_path, threshold, verdict, status, value, field
):
    observation = EvidenceObservation(
        observation_id="diagnostic",
        scope="subject",
        kind=value["kind"],
        payload=canonical_observation_bytes(value),
    )
    for name, items in (("control", ()), ("observed", (observation,))):
        root = tmp_path / name
        root.mkdir()
        pack, policy, fingerprint, runtimes, _, arguments = _publish(
            root, delta_min_pp=threshold, observations=items
        )
        anchors = dict(
            policy_path=policy,
            **_verification_anchors(arguments),
            expected_runtime_digests=runtimes,
            expected_signer_fingerprint=fingerprint,
        )
        result = verify_comparison_evidence(pack, **anchors)
        assert result.status == status
        assert result.payload["integrity_ok"] is True
        assert result.payload["policy_verdict"] == verdict
        assert result.payload["errors"] == []
        assert [o["kind"] for o in result.payload["observations"]] == [
            o.kind for o in items
        ]
        if not items:
            continue
        path = pack / "observations/diagnostic.json"
        envelope = json.loads(path.read_bytes())
        assert envelope["payload"] == value
        envelope["payload"][field] += 1
        path.chmod(0o644)
        path.write_bytes(canonical_json_bytes(envelope))
        tampered = verify_comparison_evidence(pack, **anchors)
        assert tampered.status != 0
        assert tampered.payload["integrity_ok"] is False
