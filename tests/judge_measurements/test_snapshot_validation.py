"""Operation-local judge validation and canonical evidence boundaries."""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from unittest.mock import Mock

import pytest
from jsonschema import Draft202012Validator

from invarlock import public_contracts
from invarlock.judge_measurements import (
    _contract_support,
    _plan_contract,
    evidence,
    workflow,
)
from tests.judge_measurements._support_workflow import staged as staged
from tests.judge_measurements.support import _measurements, _plan


def test_plan_is_checked_once_per_publication_and_fresh_replay(staged, monkeypatch):
    request = workflow.load_judge_request(staged[0])
    validate = Mock(wraps=_plan_contract._validate_schema)
    monkeypatch.setattr(_plan_contract, "_validate_schema", validate)
    workflow.evaluate_judge_request(request, signing_key=None, unsigned=True)
    assert validate.call_count == 1
    evidence.replay_judge_evidence(request.evidence)
    assert validate.call_count == 2

    # A subsequent read must never inherit validation from a previous read.
    path = request.evidence / "plan.json"
    plan = json.loads(path.read_bytes())
    plan["answer_bindings"][0]["case_id"] = ""
    path.write_text(json.dumps(plan))
    with pytest.raises(
        _contract_support.JudgeMeasurementContractError, match="case_id"
    ):
        evidence.replay_judge_evidence(request.evidence)
    assert validate.call_count == 3


def test_measurements_do_not_need_whole_document_dumps(staged, monkeypatch):
    request = workflow.load_judge_request(staged[0])
    original = _contract_support.canonical_json_bytes

    def check(value, **kwargs):
        if (
            isinstance(value, dict)
            and value.get("format") == "invarlock/judge-measurements-v1"
        ):
            pytest.fail("whole measurement document encoded a second time")
        return original(value, **kwargs)

    monkeypatch.setattr(_contract_support, "canonical_json_bytes", check)
    chunks = Mock(wraps=evidence._canonical_chunks)
    monkeypatch.setattr(evidence, "_canonical_chunks", chunks)
    workflow.evaluate_judge_request(request, signing_key=None, unsigned=True)
    assert chunks.call_count == 1
    publication = evidence.replay_judge_evidence(request.evidence)
    assert chunks.call_count == 2
    payload = (request.evidence / "measurements.json").read_bytes()
    assert payload == original(_measurements())
    expected = hashlib.sha256(payload[:-1]).hexdigest()
    assert expected == publication.envelope["bindings"]["measurements_sha256"]
    assert expected == publication.analysis_result.measurements_sha256


def test_canonical_measurement_bytes_include_exactly_one_unhashed_newline():
    value = _measurements()
    value["sources"][0]["content"] = 'é🦉"\t\n' * 16_000
    encoded = BytesIO()
    artifacts = {"plan.json": _plan(), "measurements.json": value}
    writer = evidence._ReplaySnapshot(artifacts, output=encoded)
    reader = evidence._ReplaySnapshot(artifacts)
    expected = _contract_support.canonical_payload(value)
    assert writer.measurements_sha256 == hashlib.sha256(expected).hexdigest()
    assert reader.measurements_sha256 == writer.measurements_sha256
    assert encoded.getvalue() == expected + b"\n"


def test_measurement_size_limit_includes_newline_and_leaves_no_partial_pack(
    staged, monkeypatch
):
    request = workflow.load_judge_request(staged[0])
    expected = _contract_support.canonical_json_bytes(_measurements())
    limits = evidence.ARTIFACT_BYTE_LIMITS
    monkeypatch.setitem(limits, "measurements.json", len(expected) - 1)
    with pytest.raises(workflow.JudgeWorkflowError, match="measurements.json exceeds"):
        workflow.evaluate_judge_request(request, signing_key=None, unsigned=True)
    assert not request.evidence.exists()
    assert not list(request.evidence.parent.glob(".judge-evidence-*"))
    monkeypatch.setitem(limits, "measurements.json", len(expected))
    workflow.evaluate_judge_request(request, signing_key=None, unsigned=True)
    assert (request.evidence / "measurements.json").read_bytes() == expected


def test_schema_preparation_preserves_scope_siblings_and_instance_data():
    ref = {"$ref": "#/$defs/identifier"}
    schema = {
        "$defs": {
            "identifier": {"type": "string", "minLength": 1},
            "sha256": {"type": "string", "not": {"const": "invalid"}},
        },
        "properties": {
            "complex": {"$ref": "#/$defs/sha256"},
            "sibling": {**ref, "maxLength": 3},
            "scoped": {"$id": "child", "properties": {"local": ref}},
            "data": {"const": ref},
            "external": {"$ref": "other.json#/$defs/identifier"},
            "unconstrained": True,
        },
    }
    expected = json.loads(json.dumps(schema))
    _contract_support._resolve_string_fields(schema)
    assert schema == expected


@pytest.mark.parametrize(
    "kind,load,fixture,keys",
    [
        (
            "plan",
            public_contracts.load_judge_measurement_plan_schema,
            _plan,
            ("answer_bindings", 0, "subject_answer_sha256"),
        ),
        (
            "plan",
            public_contracts.load_judge_measurement_plan_schema,
            _plan,
            ("case_set_sha256",),
        ),
        (
            "measurements",
            public_contracts.load_judge_measurements_schema,
            _measurements,
            ("trials", 0, "trial_id"),
        ),
        (
            "measurements",
            public_contracts.load_judge_measurements_schema,
            _measurements,
            ("trials", 0, "attempts", 0, "request", "sha256"),
        ),
    ],
)
def test_resolved_fields_preserve_schema_errors(kind, load, fixture, keys):
    schema = load()
    validator = _contract_support._validator(kind)
    original = Draft202012Validator(schema)
    assert validator.is_valid(fixture())
    assert "$ref" not in json.dumps(validator.schema["properties"])

    def errors(check, document):
        return [
            (list(e.absolute_path), e.validator, e.message)
            for e in check.iter_errors(document)
        ]

    for replacement in (None, False, 0, "", "a" * 129, "a" * 63 + "\n", "é", "a" * 64):
        doc = fixture()
        node = doc
        for key in keys[:-1]:
            node = node[key]
        node[keys[-1]] = replacement

        assert errors(validator, doc) == errors(original, doc)
    assert load() == schema
