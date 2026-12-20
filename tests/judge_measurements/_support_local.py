"""Local workflow recipes and side receipts."""

from __future__ import annotations

from types import SimpleNamespace

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from invarlock.evidence_pack_contract import canonical_json_bytes, sha256_digest
from tests.core._support_native_judge import _recipe
from tests.judge_measurements._support_provider import _plan


def recipe(case_ids):
    value = _recipe(case_ids)
    value["plan"]["judge"] = _plan()["judge"]
    value["plan"]["schedule"]["retry_on"] = []
    value["collection"] = {
        "profile": "runtime-provider-text-frozen-answer-v1",
        "max_calls": len(case_ids) * 2,
        "max_output_tokens": len(case_ids) * 256,
    }
    value["runner"] = {"scorer_id": "judge"}
    return value


def native(tmp_path, model, *, make_recipe=recipe):
    from invarlock.evaluation_transaction import _normalized_side
    from tests.evidence_packs._support_publication import (
        _request,
        _schedule,
        _side_evidence,
    )

    schedule = _schedule()
    policy = make_recipe([row.record_id for row in schedule.records])
    raw = canonical_json_bytes(policy)
    sides = [
        _side_evidence(
            tmp_path / side,
            schedule=schedule,
            image_digest="sha256:" + image * 64,
            artifact_marker=artifact,
            outputs=("A", "B"),
            role=side,
            policy_digest=sha256_digest(raw),
        )
        for side, image, artifact in (("baseline", "a", "c"), ("subject", "b", "d"))
    ]
    normalized = _request("judge")
    normalized["comparison"]["judge"] = {
        "workspace": "judge-work",
        "signer_identity": "local-test",
    }
    if model is not None:
        normalized["comparison"]["judge"]["model"] = _normalized_side(model)
    request = SimpleNamespace(
        root=tmp_path,
        comparison=SimpleNamespace(
            judge=SimpleNamespace(
                model=model,
                workspace=tmp_path / "judge-work",
                signer_identity="local-test",
            )
        ),
        execution=SimpleNamespace(mode="import"),
        output=SimpleNamespace(evidence=tmp_path / "native-evidence"),
    )
    return (
        request,
        {
            "request": request,
            "normalized_request": normalized,
            "schedule": schedule.to_payload(),
            "policy_bytes": raw,
            "signing_key": Ed25519PrivateKey.generate(),
            "expected_artifact_digests": {
                role: sha256_digest(side.artifact_identity)
                for role, side in zip(("baseline", "subject"), sides, strict=True)
            },
            "expected_runtime_digests": {
                "baseline": "sha256:" + "a" * 64,
                "subject": "sha256:" + "b" * 64,
            },
        },
        sides,
    )
