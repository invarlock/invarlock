from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

import invarlock.evidence_pack_contract as evidence_pack_contract
from invarlock.core.runtime_provider.behavioral_observation import (
    runtime_scoring_records_sha256,
)
from invarlock.evidence_pack import (
    EVIDENCE_PACK_FORMAT,
    EvidenceObservation,
    EvidencePackError,
    InputIdentity,
    build_comparison_report,
    derive_paired_records,
    publish_comparison_evidence,
    verify_comparison_evidence,
)
from invarlock.evidence_pack_contract import (
    MAX_OBSERVATION_BYTES,
    canonical_json_bytes,
    evidence_observation_bytes,
    sha256_digest,
)
from tests.evidence_packs._support_publication import (
    _digest,
    _policy_bytes,
    _publish,
    _rebind_and_resign_pack,
    _request,
    _resign_manifest,
    _schedule,
    _side_evidence,
    _signing_key,
    _verification_anchors,
)


def _nll_policy_bytes(ratio_limit: float) -> bytes:
    return (
        json.dumps(
            {
                "resolved_policy": {
                    "metrics": {
                        "normalized_nll_per_utf8_byte": {"ratio_max": ratio_limit}
                    }
                }
            },
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


@pytest.mark.parametrize(
    ("relative", "message"),
    [
        ("request.json", "normalized request is not canonical JSON"),
        (
            "schedule/runtime-behavioral-schedule.json",
            "runtime behavioral schedule is not canonical JSON",
        ),
        ("records/paired-records.json", "paired records are not canonical JSON"),
        (
            "reports/evaluation.report.json",
            "comparison report is not canonical JSON",
        ),
    ],
)
def test_resigned_noncanonical_payloads_fail_semantic_replay(
    tmp_path: Path,
    relative: str,
    message: str,
) -> None:
    pack, policy, fingerprint, runtimes, key, arguments = _publish(tmp_path)
    target_path = pack / relative
    target_path.chmod(0o644)
    target_path.write_bytes(
        (json.dumps(json.loads(target_path.read_bytes()), indent=2) + "\n").encode()
    )
    _rebind_and_resign_pack(pack, key)

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert message in " ".join(result.payload["errors"])


def test_resigned_manifest_cannot_misstate_paired_record_count(
    tmp_path: Path,
) -> None:
    pack, policy, fingerprint, runtimes, key, arguments = _publish(tmp_path)
    manifest_path = pack / "manifest.json"
    manifest_path.chmod(0o644)
    manifest = json.loads(manifest_path.read_bytes())
    manifest["paired_records"]["count"] += 1
    manifest_path.write_bytes(canonical_json_bytes(manifest))
    _resign_manifest(pack, key)

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert "paired records count does not match manifest" in " ".join(
        result.payload["errors"]
    )


def test_resigned_report_claim_must_equal_verifier_replay(tmp_path: Path) -> None:
    pack, policy, fingerprint, runtimes, key, arguments = _publish(tmp_path)
    report_path = pack / "reports/evaluation.report.json"
    report_path.chmod(0o644)
    report = json.loads(report_path.read_bytes())
    report["verdict"] = "fail"
    report_path.write_bytes(canonical_json_bytes(report))
    _rebind_and_resign_pack(pack, key)

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert "comparison report does not match verifier replay" in " ".join(
        result.payload["errors"]
    )


def test_publish_and_verify_real_runtime_provider_snapshots(tmp_path: Path) -> None:
    pack, policy, fingerprint, runtimes, _key, arguments = _publish(tmp_path)

    manifest = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == EVIDENCE_PACK_FORMAT
    assert set(manifest["inputs"]) == {
        "baseline",
        "subject",
        "dataset",
        "baseline_runtime",
        "subject_runtime",
        "policy",
    }
    assert (pack / "schedule/runtime-behavioral-schedule.json").is_file()
    assert (pack / "providers/baseline/run.yaml").is_file()
    paired = json.loads(
        (pack / "records/paired-records.json").read_text(encoding="utf-8")
    )
    assert [item["baseline"]["score"] for item in paired["records"]] == [1.0, 1.0]
    assert [item["subject"]["score"] for item in paired["records"]] == [1.0, 0.0]

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.status == 0
    assert result.payload["ok"] is True
    assert result.payload["authenticity"] == "pinned"
    assert result.payload["policy_verdict"] == "pass"
    assert result.payload["observations"] == []


def test_gguf_verification_requires_exact_independent_request_anchor(
    tmp_path: Path,
) -> None:
    pack, policy, fingerprint, runtimes, _key, arguments = _publish(tmp_path)
    anchors = _verification_anchors(arguments)
    expected_request = cast(str, anchors.pop("expected_request_digest"))

    missing = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **anchors,
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )
    assert missing.payload["ok"] is False
    assert "request anchor is required for llama_cpp" in " ".join(
        missing.payload["errors"]
    )

    mismatch = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **anchors,
        expected_request_digest=_digest("0"),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )
    assert mismatch.payload["ok"] is False
    assert "does not match independent request anchor" in " ".join(
        mismatch.payload["errors"]
    )

    accepted = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **anchors,
        expected_request_digest=expected_request,
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )
    assert accepted.payload["ok"] is True


def test_authenticated_observation_is_verified_without_decision_authority(
    tmp_path: Path,
) -> None:
    observation = EvidenceObservation(
        observation_id="spectral-summary",
        scope="subject",
        kind="spectral",
        payload=canonical_json_bytes(
            {
                "format": "invarlock/diagnostic-observation-v1",
                "status": "observation",
                "verdict": "fail",
                "stable_rank": 1.25,
            }
        ),
    )
    pack, policy, fingerprint, runtimes, _key, arguments = _publish(
        tmp_path,
        observations=(observation,),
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
    assert result.payload["ok"] is True
    assert result.payload["observations"] == [
        {
            "observation_id": "spectral-summary",
            "kind": "spectral",
            "scope": "subject",
            "digest": sha256_digest(
                (pack / "observations/spectral-summary.json").read_bytes()
            ),
        }
    ]


def test_authenticated_observation_with_rebound_acceptance_authority_fails(
    tmp_path: Path,
) -> None:
    observation = EvidenceObservation(
        observation_id="variance-summary",
        scope="comparison",
        kind="variance",
        payload=canonical_json_bytes({"population_variance": 0.5}),
    )
    pack, policy, fingerprint, runtimes, key, arguments = _publish(
        tmp_path,
        observations=(observation,),
    )
    path = pack / "observations/variance-summary.json"
    path.chmod(0o644)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["authority"] = "acceptance"
    path.write_bytes(canonical_json_bytes(payload))
    _rebind_and_resign_pack(pack, key)

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert result.payload["integrity_ok"] is False
    assert "authority" in " ".join(result.payload["errors"])


def test_publication_rejects_noncanonical_observation_payload(tmp_path: Path) -> None:
    with pytest.raises(EvidencePackError, match="canonical JSON"):
        EvidenceObservation(
            observation_id="variance-summary",
            scope="comparison",
            kind="variance",
            payload=b'{"population_variance": 0.5}\n',
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"observation_id": "bad/id"}, "observation_id is invalid"),
        ({"kind": "Bad Kind"}, "kind is invalid"),
        ({"scope": "runtime"}, "scope is invalid"),
        ({"payload": b""}, "non-empty bytes"),
        ({"payload": canonical_json_bytes(["not-an-object"])}, "JSON object"),
        ({"payload": b'{"value":1,"value":2}\n'}, "duplicate key"),
        (
            {"payload": canonical_json_bytes({"blob": "x" * MAX_OBSERVATION_BYTES})},
            "byte limit",
        ),
    ],
)
def test_observation_contract_rejects_ambiguous_or_unbounded_inputs(
    overrides: dict[str, object],
    message: str,
) -> None:
    arguments: dict[str, object] = {
        "observation_id": "subject-variance",
        "scope": "subject",
        "kind": "variance",
        "payload": canonical_json_bytes({"population_variance": 0.5}),
    }
    arguments.update(overrides)

    with pytest.raises(EvidencePackError, match=message):
        EvidenceObservation(**cast(Any, arguments))


def test_observation_envelope_requires_both_artifact_bindings() -> None:
    observation = EvidenceObservation(
        observation_id="subject-variance",
        scope="subject",
        kind="variance",
        payload=canonical_json_bytes({"population_variance": 0.5}),
    )

    with pytest.raises(EvidencePackError, match="baseline and subject"):
        evidence_observation_bytes(
            observation,
            comparison_id="comparison",
            schedule_digest=_digest("a"),
            policy_digest=_digest("b"),
            artifact_digests={"baseline": _digest("c")},
        )


def test_observation_envelope_fails_closed_on_schema_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observation = EvidenceObservation(
        observation_id="subject-variance",
        scope="subject",
        kind="variance",
        payload=canonical_json_bytes({"population_variance": 0.5}),
    )
    monkeypatch.setattr(
        evidence_pack_contract,
        "_observation_schema_errors",
        lambda _envelope: ["schema rejected the observation envelope"],
    )

    with pytest.raises(EvidencePackError, match="schema rejected"):
        evidence_observation_bytes(
            observation,
            comparison_id="comparison",
            schedule_digest=_digest("a"),
            policy_digest=_digest("b"),
            artifact_digests={
                "baseline": _digest("c"),
                "subject": _digest("d"),
            },
        )


def test_observation_id_is_a_portable_evidence_filename() -> None:
    with pytest.raises(EvidencePackError, match="observation_id is invalid"):
        EvidenceObservation(
            observation_id="windows:drive",
            scope="comparison",
            kind="context",
            payload=canonical_json_bytes({"value": 1}),
        )


def test_publication_rejects_observation_substituted_after_request_normalization(
    tmp_path: Path,
) -> None:
    _pack, _policy, _fingerprint, _runtimes, _key, arguments = _publish(tmp_path)
    observation = EvidenceObservation(
        observation_id="subject-variance",
        scope="subject",
        kind="variance",
        payload=canonical_json_bytes({"population_variance": 0.5}),
    )
    normalized_request_value = arguments["normalized_request"]
    assert isinstance(normalized_request_value, dict)
    normalized_request = dict(normalized_request_value)
    normalized_request["observations"] = [
        {
            "id": observation.observation_id,
            "kind": observation.kind,
            "scope": observation.scope,
            "payload_digest": _digest("f"),
        }
    ]
    arguments["normalized_request"] = normalized_request
    arguments["observations"] = (observation,)

    with pytest.raises(
        EvidencePackError,
        match="normalized request observations do not match publication inputs",
    ):
        publish_comparison_evidence(
            tmp_path / "substituted-observation", **cast(Any, arguments)
        )


def test_publication_rejects_duplicate_observation_ids(tmp_path: Path) -> None:
    _pack, _policy, _fingerprint, _runtimes, _key, arguments = _publish(tmp_path)
    observation = EvidenceObservation(
        observation_id="duplicate-observation",
        scope="comparison",
        kind="variance",
        payload=canonical_json_bytes({"population_variance": 0.5}),
    )
    descriptor = {
        "id": observation.observation_id,
        "kind": observation.kind,
        "scope": observation.scope,
        "payload_digest": sha256_digest(observation.payload),
    }
    normalized_request_value = arguments["normalized_request"]
    assert isinstance(normalized_request_value, dict)
    normalized_request = dict(normalized_request_value)
    normalized_request["observations"] = [descriptor, dict(descriptor)]
    arguments["normalized_request"] = normalized_request
    arguments["observations"] = (observation, observation)

    with pytest.raises(EvidencePackError, match="duplicate observation_id"):
        publish_comparison_evidence(
            tmp_path / "duplicate-observations", **cast(Any, arguments)
        )


@pytest.mark.parametrize(
    ("binding_path", "replacement"),
    [
        (("comparison_id",), "other-comparison"),
        (("schedule_digest",), _digest("e")),
        (("policy_digest",), _digest("e")),
        (("artifact_digests", "subject"), _digest("e")),
    ],
)
def test_signed_observation_cannot_be_rebound_to_other_evaluation_inputs(
    tmp_path: Path,
    binding_path: tuple[str, ...],
    replacement: str,
) -> None:
    observation = EvidenceObservation(
        observation_id="subject-variance",
        scope="subject",
        kind="variance",
        payload=canonical_json_bytes({"population_variance": 0.5}),
    )
    pack, policy, fingerprint, runtimes, key, arguments = _publish(
        tmp_path,
        observations=(observation,),
    )
    path = pack / "observations/subject-variance.json"
    path.chmod(0o644)
    envelope = json.loads(path.read_text(encoding="utf-8"))
    target = envelope["bindings"]
    assert isinstance(target, dict)
    for component in binding_path[:-1]:
        target = target[component]
        assert isinstance(target, dict)
    target[binding_path[-1]] = replacement
    path.write_bytes(canonical_json_bytes(envelope))
    _rebind_and_resign_pack(pack, key)

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert "does not bind the comparison, schedule, policy, and artifacts" in " ".join(
        result.payload["errors"]
    )


def test_signed_observation_must_match_normalized_request_descriptor(
    tmp_path: Path,
) -> None:
    observation = EvidenceObservation(
        observation_id="subject-variance",
        scope="subject",
        kind="variance",
        payload=canonical_json_bytes({"population_variance": 0.5}),
    )
    pack, policy, fingerprint, runtimes, key, arguments = _publish(
        tmp_path,
        observations=(observation,),
    )
    request_path = pack / "request.json"
    request_path.chmod(0o644)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["observations"][0]["payload_digest"] = _digest("e")
    request_path.write_bytes(canonical_json_bytes(request))
    _rebind_and_resign_pack(pack, key)

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert "does not match normalized request" in " ".join(result.payload["errors"])


def test_verifier_rejects_signed_noncanonical_observation_envelope(
    tmp_path: Path,
) -> None:
    observation = EvidenceObservation(
        observation_id="subject-variance",
        scope="subject",
        kind="variance",
        payload=canonical_json_bytes({"population_variance": 0.5}),
    )
    pack, policy, fingerprint, runtimes, key, arguments = _publish(
        tmp_path,
        observations=(observation,),
    )
    observation_path = pack / "observations/subject-variance.json"
    observation_path.chmod(0o644)
    envelope = json.loads(observation_path.read_text(encoding="utf-8"))
    observation_path.write_text(
        json.dumps(envelope, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _rebind_and_resign_pack(pack, key)

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert "must use canonical JSON" in " ".join(result.payload["errors"])


def test_verifier_rejects_duplicate_signed_observation_request_entries(
    tmp_path: Path,
) -> None:
    observation = EvidenceObservation(
        observation_id="subject-variance",
        scope="subject",
        kind="variance",
        payload=canonical_json_bytes({"population_variance": 0.5}),
    )
    pack, policy, fingerprint, runtimes, key, arguments = _publish(
        tmp_path,
        observations=(observation,),
    )
    request_path = pack / "request.json"
    request_path.chmod(0o644)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["observations"].append(dict(request["observations"][0]))
    request_path.write_bytes(canonical_json_bytes(request))
    _rebind_and_resign_pack(pack, key)

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert "normalized request observation entry is invalid" in " ".join(
        result.payload["errors"]
    )


def test_verifier_rejects_signed_observation_payload_over_publisher_limit(
    tmp_path: Path,
) -> None:
    observation = EvidenceObservation(
        observation_id="subject-variance",
        scope="subject",
        kind="variance",
        payload=canonical_json_bytes({"population_variance": 0.5}),
    )
    pack, policy, fingerprint, runtimes, key, arguments = _publish(
        tmp_path,
        observations=(observation,),
    )
    observation_path = pack / "observations/subject-variance.json"
    request_path = pack / "request.json"
    observation_path.chmod(0o644)
    request_path.chmod(0o644)
    envelope = json.loads(observation_path.read_text(encoding="utf-8"))
    envelope["payload"] = {"blob": "x" * MAX_OBSERVATION_BYTES}
    observation_path.write_bytes(canonical_json_bytes(envelope))
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["observations"][0]["payload_digest"] = sha256_digest(
        canonical_json_bytes(envelope["payload"])
    )
    request_path.write_bytes(canonical_json_bytes(request))
    _rebind_and_resign_pack(pack, key)

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert f"payload exceeds the {MAX_OBSERVATION_BYTES}-byte limit" in " ".join(
        result.payload["errors"]
    )


@pytest.mark.parametrize("side", ["baseline", "subject"])
def test_each_runtime_anchor_is_independent(tmp_path: Path, side: str) -> None:
    pack, policy, fingerprint, runtimes, _key, arguments = _publish(tmp_path)
    wrong = dict(runtimes)
    wrong[side] = _digest("e")

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=wrong,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert f"{side} runtime identity" in " ".join(result.payload["errors"])


@pytest.mark.parametrize("side", ["baseline", "subject"])
def test_each_artifact_anchor_rejects_the_wrong_model(
    tmp_path: Path, side: str
) -> None:
    pack, policy, fingerprint, runtimes, _key, arguments = _publish(tmp_path)
    anchors = _verification_anchors(arguments)
    artifacts = dict(anchors["expected_artifact_digests"])
    artifacts[side] = _digest("e")

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        expected_artifact_digests=artifacts,
        expected_schedule_digest=anchors["expected_schedule_digest"],
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert f"{side} artifact identity" in " ".join(result.payload["errors"])


def test_schedule_anchor_rejects_the_wrong_evaluation_schedule(tmp_path: Path) -> None:
    pack, policy, fingerprint, runtimes, _key, arguments = _publish(tmp_path)
    anchors = _verification_anchors(arguments)

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        expected_artifact_digests=anchors["expected_artifact_digests"],
        expected_schedule_digest=_digest("e"),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert "canonical schedule identity" in " ".join(result.payload["errors"])


def test_caller_policy_bytes_override_embedded_identity(tmp_path: Path) -> None:
    pack, _policy, fingerprint, runtimes, _key, arguments = _publish(tmp_path)
    other = tmp_path / "other-policy.json"
    other.write_bytes(_policy_bytes(-50.0))

    result = verify_comparison_evidence(
        pack,
        policy_path=other,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert "caller policy anchor" in " ".join(result.payload["errors"])


def test_policy_failure_is_not_an_integrity_failure(tmp_path: Path) -> None:
    pack, policy, fingerprint, runtimes, _key, arguments = _publish(
        tmp_path, delta_min_pp=-10.0
    )

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert result.payload["integrity_ok"] is True
    assert result.payload["policy_verdict"] == "fail"
    assert result.payload["errors"] == []


def test_signed_tampering_of_pair_score_is_rejected_by_observation_replay(
    tmp_path: Path,
) -> None:
    pack, policy, fingerprint, runtimes, key, arguments = _publish(tmp_path)
    paired_path = pack / "records/paired-records.json"
    paired_path.chmod(0o644)
    paired = json.loads(paired_path.read_text(encoding="utf-8"))
    paired["records"][1]["subject"]["score"] = 1.0
    paired_path.write_text(
        json.dumps(paired, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    _rebind_and_resign_pack(pack, key)

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert "scores derived from provider observations" in " ".join(
        result.payload["errors"]
    )


def test_resigned_input_locator_rebind_is_rejected(tmp_path: Path) -> None:
    pack, policy, fingerprint, runtimes, key, arguments = _publish(tmp_path)
    identity_path = pack / "inputs/baseline.json"
    identity_path.chmod(0o644)
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    identity["locator"] = "artifact://model-d.gguf"
    identity_path.write_bytes(canonical_json_bytes(identity))
    _rebind_and_resign_pack(pack, key)

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert "baseline input locator" in " ".join(result.payload["errors"])


def test_resigned_request_locator_swap_is_rejected(tmp_path: Path) -> None:
    pack, policy, fingerprint, runtimes, key, arguments = _publish(tmp_path)
    request_path = pack / "request.json"
    request_path.chmod(0o644)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["comparison"]["baseline"]["artifact"]["locator"] = "artifact://model-d.gguf"
    request_path.write_bytes(canonical_json_bytes(request))
    _rebind_and_resign_pack(pack, key)

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert "baseline input locator" in " ".join(result.payload["errors"])


def test_resigned_request_model_id_swap_is_rejected(tmp_path: Path) -> None:
    pack, policy, fingerprint, runtimes, key, arguments = _publish(tmp_path)
    request_path = pack / "request.json"
    request_path.chmod(0o644)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["comparison"]["baseline"]["artifact"]["model_id"] = "model-d.gguf"
    request_path.write_bytes(canonical_json_bytes(request))
    _rebind_and_resign_pack(pack, key)

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert "request model_id" in " ".join(result.payload["errors"])


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("receipt", "receipt scoring_observation_sha256"),
        ("schedule", "does not bind the canonical schedule"),
        ("aggregate", "aggregate_source_sha256 is invalid"),
        ("order", "record order does not match"),
        ("report", "side report does not bind"),
    ],
)
def test_each_runtime_binding_is_checked_independently(
    tmp_path: Path, change: str, reason: str
) -> None:
    schedule = _schedule()
    side = _side_evidence(
        tmp_path / "side",
        schedule=schedule,
        image_digest=_digest("a"),
        artifact_marker="c",
        outputs=("A", "B"),
    )
    observation = json.loads(side.scoring_observation)
    report = json.loads(side.run_report)
    receipt = json.loads(side.provider_receipt)
    if change == "schedule":
        observation["schedule_sha256"] = "0" * 64
    elif change == "aggregate":
        observation["aggregate_source_sha256"] = "0" * 64
    elif change == "order":
        observation["records"].reverse()
        observation["aggregate_source_sha256"] = runtime_scoring_records_sha256(
            observation["records"]
        )
    elif change == "report":
        report["schedule_sha256"] = "0" * 64

    # Bind the outer files to the edited observation so each check is reached.
    encoded = canonical_json_bytes(observation, newline=False)
    digest = hashlib.sha256(encoded).hexdigest()
    report["scoring_observation_sha256"] = digest
    receipt["scoring_observation_sha256"] = "0" * 64 if change == "receipt" else digest
    edited = replace(
        side,
        scoring_observation=encoded,
        run_report=canonical_json_bytes(report),
        provider_receipt=canonical_json_bytes(receipt, newline=False),
    )
    with pytest.raises(EvidencePackError, match=reason):
        derive_paired_records(
            schedule=schedule,
            metric="exact_match",
            baseline=edited,
            subject=side,
            baseline_identity_digest=sha256_digest(side.artifact_identity),
            subject_identity_digest=sha256_digest(side.artifact_identity),
            baseline_runtime_digest=_digest("a"),
            subject_runtime_digest=_digest("a"),
        )


def test_multiple_choice_is_explicitly_out_of_scope(tmp_path: Path) -> None:
    _pack, _policy, _fingerprint, _runtimes, _key, arguments = _publish(tmp_path)
    arguments["normalized_request"] = _request("multiple_choice_accuracy")

    with pytest.raises(EvidencePackError, match="is not one of"):
        publish_comparison_evidence(tmp_path / "mc", **arguments)


def test_normalized_nll_is_replayed_from_typed_observations(tmp_path: Path) -> None:
    schedule = _schedule()
    baseline_runtime = _digest("a")
    subject_runtime = _digest("b")
    policy = tmp_path / "nll-policy.json"
    policy.write_bytes(_nll_policy_bytes(1.3))
    policy_digest = sha256_digest(policy.read_bytes())
    baseline_side = _side_evidence(
        tmp_path / "nll-baseline",
        schedule=schedule,
        image_digest=baseline_runtime,
        artifact_marker="c",
        logprob_sums=(-2.0, -2.0),
        utf8_byte_counts=(1, 1),
        role="baseline",
        policy_digest=policy_digest,
    )
    subject_side = _side_evidence(
        tmp_path / "nll-subject",
        schedule=schedule,
        image_digest=subject_runtime,
        artifact_marker="d",
        logprob_sums=(-2.5, -2.0),
        utf8_byte_counts=(1, 1),
        role="subject",
        policy_digest=policy_digest,
    )
    key, fingerprint = _signing_key(tmp_path)
    request = _request("normalized_nll_per_utf8_byte")
    destination = tmp_path / "nll-evidence"

    publish_comparison_evidence(
        destination,
        comparison_id="nll-comparison",
        baseline=InputIdentity(
            sha256_digest(baseline_side.artifact_identity),
            locator="artifact://model-c.gguf",
        ),
        subject=InputIdentity(
            sha256_digest(subject_side.artifact_identity),
            locator="artifact://model-d.gguf",
        ),
        dataset=InputIdentity(
            "sha256:" + schedule.schedule_sha256,
            locator="schedule/runtime-behavioral-schedule.json",
        ),
        baseline_runtime=InputIdentity(
            baseline_runtime, locator=f"runtime:{baseline_runtime}"
        ),
        subject_runtime=InputIdentity(
            subject_runtime, locator=f"runtime:{subject_runtime}"
        ),
        policy=InputIdentity(
            sha256_digest(policy.read_bytes()), locator="inputs/policy.json"
        ),
        normalized_request=request,
        schedule=schedule,
        policy_bytes=policy.read_bytes(),
        baseline_evidence=baseline_side,
        subject_evidence=subject_side,
        signing_key_path=key,
    )

    result = verify_comparison_evidence(
        destination,
        policy_path=policy,
        expected_artifact_digests={
            "baseline": sha256_digest(baseline_side.artifact_identity),
            "subject": sha256_digest(subject_side.artifact_identity),
        },
        expected_schedule_digest="sha256:" + schedule.schedule_sha256,
        expected_runtime_digests={
            "baseline": baseline_runtime,
            "subject": subject_runtime,
        },
        expected_signer_fingerprint=fingerprint,
        expected_request_digest=sha256_digest(canonical_json_bytes(request)),
    )
    paired = json.loads(
        (destination / "records/paired-records.json").read_text(encoding="utf-8")
    )

    assert result.payload["ok"] is True
    assert [record["baseline"]["score"] for record in paired["records"]] == [
        2.0,
        2.0,
    ]
    assert [record["subject"]["score"] for record in paired["records"]] == [
        2.5,
        2.0,
    ]


def test_normalized_nll_reports_derived_perplexity_when_token_facts_are_comparable(
    tmp_path: Path,
) -> None:
    schedule = _schedule()
    policy = {
        "resolved_policy": {
            "metrics": {"normalized_nll_per_utf8_byte": {"ratio_max": 1.25}}
        }
    }
    baseline = _side_evidence(
        tmp_path / "relative-baseline",
        schedule=schedule,
        image_digest=_digest("a"),
        artifact_marker="c",
        logprob_sums=(-2.0, -6.0),
        token_counts=(2, 3),
        capability_metrics=("normalized_nll_per_utf8_byte",),
    )
    subject = _side_evidence(
        tmp_path / "relative-subject",
        schedule=schedule,
        image_digest=_digest("b"),
        artifact_marker="d",
        logprob_sums=(-2.2, -6.6),
        token_counts=(2, 3),
        capability_metrics=("normalized_nll_per_utf8_byte",),
    )

    paired = derive_paired_records(
        schedule=schedule,
        metric="normalized_nll_per_utf8_byte",
        baseline=baseline,
        subject=subject,
        baseline_identity_digest=sha256_digest(baseline.artifact_identity),
        subject_identity_digest=sha256_digest(subject.artifact_identity),
        baseline_runtime_digest=_digest("a"),
        subject_runtime_digest=_digest("b"),
    )
    report = build_comparison_report(
        comparison_id="likelihood-comparison",
        paired_records=paired,
        policy=policy,
        policy_digest=_digest("f"),
    )

    derived = paired["derived_measurements"]["perplexity_ratio"]
    assert derived["status"] == "available"
    assert derived["tokenizer_metadata_sha256"] == "3" * 64
    assert derived["target_token_count"] == 5
    assert derived["baseline_perplexity"] == pytest.approx(math.exp(1.6))
    assert derived["subject_perplexity"] == pytest.approx(math.exp(1.76))
    assert derived["ratio"] == pytest.approx(math.exp(0.16))
    assert report["baseline"]["mean_score"] == pytest.approx(4.0)
    assert report["subject"]["mean_score"] == pytest.approx(4.4)
    assert report["comparison"] == {
        "kind": "normalized_nll_ratio",
        "value": pytest.approx(1.1),
        "maximum": 1.25,
    }
    assert report["derived_measurements"] == paired["derived_measurements"]
    assert report["verdict"] == "pass"


@pytest.mark.parametrize("mismatch", ["tokenizer", "token_count"])
def test_normalized_nll_marks_derived_perplexity_unavailable_when_incomparable(
    tmp_path: Path, mismatch: str
) -> None:
    schedule = _schedule()
    baseline = _side_evidence(
        tmp_path / f"{mismatch}-baseline",
        schedule=schedule,
        image_digest=_digest("a"),
        artifact_marker="c",
        logprob_sums=(-2.0, -6.0),
        token_counts=(2, 3),
        capability_metrics=("normalized_nll_per_utf8_byte",),
    )
    subject = _side_evidence(
        tmp_path / f"{mismatch}-subject",
        schedule=schedule,
        image_digest=_digest("b"),
        artifact_marker="d",
        logprob_sums=(-2.2, -6.6),
        token_counts=(2, 4) if mismatch == "token_count" else (2, 3),
        tokenizer_marker="4" if mismatch == "tokenizer" else "3",
        capability_metrics=("normalized_nll_per_utf8_byte",),
    )

    reason = (
        "tokenizer_contracts_differ"
        if mismatch == "tokenizer"
        else "target_token_counts_differ"
    )
    paired = derive_paired_records(
        schedule=schedule,
        metric="normalized_nll_per_utf8_byte",
        baseline=baseline,
        subject=subject,
        baseline_identity_digest=sha256_digest(baseline.artifact_identity),
        subject_identity_digest=sha256_digest(subject.artifact_identity),
        baseline_runtime_digest=_digest("a"),
        subject_runtime_digest=_digest("b"),
    )

    assert paired["derived_measurements"]["perplexity_ratio"] == {
        "status": "unavailable",
        "basis": "authenticated_target_likelihood",
        "method": "target_token_weighted_perplexity_ratio_v1",
        "reason": reason,
    }


@pytest.mark.parametrize(
    ("tokens", "logprob", "reason"),
    [
        (None, -1.0, "target_token_counts_unavailable"),
        (1, -1000.0, "derived_value_non_finite"),
        (1, -1.7e308, "derived_value_non_finite"),
    ],
)
def test_derived_perplexity_fails_closed_for_missing_and_nonfinite_facts(
    tokens: int | None, logprob: float, reason: str
) -> None:
    record = SimpleNamespace(token_count=tokens, logprob_sum=logprob)
    result = evidence_pack_contract._derived_perplexity_measurement(
        baseline_records=(record, record),
        subject_records=(record, record),
        baseline_tokenizer_sha256="a" * 64,
        subject_tokenizer_sha256="a" * 64,
    )
    assert result["status"] == "unavailable"
    assert result["reason"] == reason


def test_score_overflow_is_reported_as_an_evidence_error() -> None:
    with pytest.raises(EvidencePackError, match="finite number"):
        evidence_pack_contract._finite_number(10**400, label="score")


@pytest.mark.parametrize(
    ("metric", "baseline", "subject"),
    [
        ("normalized_nll_per_utf8_byte", [1.7e308, 1.7e308], [1.0, 1.0]),
        ("normalized_nll_per_utf8_byte", [1e-320], [1.0]),
        ("exact_match", [1.7e308, 1.7e308], [0.0, 0.0]),
        ("exact_match", [1.7e308], [0.0]),
    ],
)
def test_comparison_must_fit_finite_range(
    metric: str, baseline: list[float], subject: list[float]
) -> None:
    with pytest.raises(EvidencePackError, match="finite numeric range"):
        evidence_pack_contract._comparison_value(metric, baseline, subject)


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        ("normalized_nll_per_utf8_byte", (0.535866724738676, 2.2105263157894735)),
        ("custom", (-28.83214285714285, 30.71428571428571)),
    ],
)
def test_fixed_schedule_keeps_paired_draws_and_percentiles(
    metric: str, expected: tuple[float, float]
) -> None:
    # Pin both endpoints independently of the shared native and captured code.
    assert (
        evidence_pack_contract._paired_resampling_interval(
            metric=metric,
            baseline_scores=[0.01, 0.75, 0.65, 0.98, 0.32, 0.4, 0.11],
            subject_scores=[0.1, 0.66, 0.1, 0.5, 0.5, 0.5, 0.86],
            schedule_sha256="a7" * 32,
        )
        == expected
    )


def test_comparison_math_and_derived_contract_reject_invalid_boundaries() -> None:
    assert evidence_pack_contract._ordered_percentile([0.5], 0.95) == 0.5
    with pytest.raises(EvidencePackError, match="schedule_sha256 is invalid"):
        evidence_pack_contract._paired_resampling_interval(
            metric="exact_match",
            baseline_scores=(1.0, 0.0),
            subject_scores=(1.0, 0.0),
            schedule_sha256="invalid",
        )
    with pytest.raises(EvidencePackError, match="must be an object"):
        evidence_pack_contract.validated_derived_measurements({"perplexity_ratio": []})


def test_resigned_runtime_config_role_swap_is_rejected(tmp_path: Path) -> None:
    pack, policy, fingerprint, runtimes, key, arguments = _publish(tmp_path)
    config_path = pack / "providers/baseline/run.yaml"
    manifest_path = pack / "providers/baseline/runtime.manifest.json"
    config_path.chmod(0o644)
    manifest_path.chmod(0o644)
    config = json.loads(config_path.read_bytes())
    config["role"] = "subject"
    config_path.write_bytes(canonical_json_bytes(config))
    runtime_manifest = json.loads(manifest_path.read_bytes())
    runtime_manifest["config"]["sha256"] = hashlib.sha256(
        config_path.read_bytes()
    ).hexdigest()
    manifest_path.write_bytes(canonical_json_bytes(runtime_manifest))
    _rebind_and_resign_pack(pack, key)

    result = verify_comparison_evidence(
        pack,
        policy_path=policy,
        **_verification_anchors(arguments),
        expected_runtime_digests=runtimes,
        expected_signer_fingerprint=fingerprint,
    )

    assert result.payload["ok"] is False
    assert "runtime config does not bind" in " ".join(result.payload["errors"])


def test_normalized_nll_rejects_receipt_without_metric_capability(
    tmp_path: Path,
) -> None:
    schedule = _schedule()
    side = _side_evidence(
        tmp_path / "exact-only-side",
        schedule=schedule,
        image_digest=_digest("a"),
        artifact_marker="c",
        logprob_sums=(-2.0, -2.0),
        capability_metrics=("exact_match",),
    )

    with pytest.raises(EvidencePackError, match="does not declare metric"):
        derive_paired_records(
            schedule=schedule,
            metric="normalized_nll_per_utf8_byte",
            baseline=side,
            subject=side,
            baseline_identity_digest=sha256_digest(side.artifact_identity),
            subject_identity_digest=sha256_digest(side.artifact_identity),
            baseline_runtime_digest=_digest("a"),
            subject_runtime_digest=_digest("a"),
        )


def test_publication_is_no_clobber(tmp_path: Path) -> None:
    _pack, _policy, _fingerprint, _runtimes, _key, arguments = _publish(tmp_path)
    destination = tmp_path / "owned"
    destination.mkdir()
    marker = destination / "caller.txt"
    marker.write_text("preserve", encoding="utf-8")

    with pytest.raises(EvidencePackError, match="already exists"):
        publish_comparison_evidence(destination, **arguments)

    assert marker.read_text(encoding="utf-8") == "preserve"


def test_same_frozen_inputs_and_key_publish_identical_bytes(tmp_path: Path) -> None:
    pack_a, _policy, _fingerprint, _runtimes, _key, arguments = _publish(tmp_path)
    pack_b = tmp_path / "evidence-b"
    publish_comparison_evidence(pack_b, **arguments)

    files_a = {
        str(path.relative_to(pack_a)): path.read_bytes()
        for path in pack_a.rglob("*")
        if path.is_file()
    }
    files_b = {
        str(path.relative_to(pack_b)): path.read_bytes()
        for path in pack_b.rglob("*")
        if path.is_file()
    }
    assert files_a == files_b
