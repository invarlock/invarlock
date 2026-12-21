from __future__ import annotations

import copy
import json
from pathlib import Path

import jsonschema
import pytest

from invarlock.public_contracts import (
    EVIDENCE_PACK_FORMAT_VERSION,
    load_evidence_observation_schema,
    load_evidence_pack_schema,
)
from tests.reporting.schema._support_contracts import _digest, _manifest


def test_source_and_packaged_manifest_contracts_are_identical() -> None:
    root = Path(__file__).resolve().parents[3]
    source = json.loads((root / "contracts/evidence_pack.schema.json").read_text())
    packaged = json.loads(
        (root / "src/invarlock/_data/contracts/evidence_pack.schema.json").read_text()
    )

    assert source == packaged == load_evidence_pack_schema()
    assert EVIDENCE_PACK_FORMAT_VERSION == "invarlock/evidence-pack-v1"
    assert source["properties"]["format"] == {"const": EVIDENCE_PACK_FORMAT_VERSION}
    jsonschema.Draft202012Validator.check_schema(source)
    jsonschema.validate(_manifest(), source)

    historical = _manifest()
    historical["format"] = "evidence-pack-v1"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(historical, source)


def test_source_and_packaged_observation_contracts_are_identical() -> None:
    root = Path(__file__).resolve().parents[3]
    source = json.loads(
        (root / "contracts/evidence_observation.schema.json").read_text()
    )
    packaged = json.loads(
        (
            root / "src/invarlock/_data/contracts/evidence_observation.schema.json"
        ).read_text()
    )
    payload = {
        "format": "invarlock/evidence-observation-v1",
        "observation_id": "subject-spectral",
        "kind": "spectral",
        "scope": "subject",
        "authority": "observation",
        "bindings": {
            "comparison_id": "acceptance-001",
            "schedule_digest": _digest("a"),
            "policy_digest": _digest("b"),
            "artifact_digests": {
                "baseline": _digest("c"),
                "subject": _digest("d"),
            },
        },
        "payload": {"stable_rank": 2.0},
    }

    assert source == packaged == load_evidence_observation_schema()
    jsonschema.Draft202012Validator.check_schema(source)
    jsonschema.validate(payload, source)

    changed = copy.deepcopy(payload)
    changed["authority"] = "acceptance"
    with pytest.raises(jsonschema.ValidationError, match="observation"):
        jsonschema.validate(changed, source)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda value: value.update(extra=True), "Additional properties"),
        (
            lambda value: value["inputs"]["baseline"].update(
                path="inputs/subject.json"
            ),
            "inputs/baseline.json",
        ),
        (
            lambda value: value["evidence"]["request"].update(
                path="reports/evaluation.report.json"
            ),
            "request.json",
        ),
        (
            lambda value: value["paired_records"].update(count=0),
            "less than the minimum",
        ),
    ],
)
def test_manifest_contract_rejects_open_or_misbound_shapes(
    mutate: object,
    match: str,
) -> None:
    manifest = copy.deepcopy(_manifest())
    assert callable(mutate)
    mutate(manifest)

    with pytest.raises(jsonschema.ValidationError, match=match):
        jsonschema.validate(manifest, load_evidence_pack_schema())
