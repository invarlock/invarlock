"""Captured rows retain the complete Draft 2020-12 validation contract."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from invarlock.evaluation_record_contracts import contracts
from invarlock.evaluation_record_contracts.validation_limits import (
    format_validation_error,
)
from invarlock.evaluation_records.templates import example_project


def _details(error: ValidationError) -> tuple[Any, ...]:
    return (
        tuple(error.absolute_path),
        tuple(error.absolute_schema_path),
        error.validator,
        error.message,
        tuple(_details(child) for child in error.context),
    )


def _compare(document: dict[str, Any], name: str) -> None:
    validator = contracts._validator(name)
    reference = Draft202012Validator(validator.schema)
    expected = list(reference.iter_errors(document))
    assert [_details(e) for e in validator.iter_errors(document)] == [
        _details(e) for e in expected
    ]
    if expected:
        with pytest.raises(contracts.EvaluationRecordsError) as caught:
            contracts.validate(document, name)
        assert str(caught.value) == format_validation_error(expected[0], name)
    else:
        contracts.validate(document, name)


@pytest.mark.parametrize("name", ["run", "case_set"])
def test_row_mutations_keep_the_first_issue_and_all_error_paths(name: str) -> None:
    run = example_project("judge")[0]
    row = run["records"][0]
    if name == "run":
        document = {**run, "records": [deepcopy(row), row]}
    else:
        row = {key: row[key] for key in ("id", "input", "expected", "metadata")}
        document = {
            "format": "invarlock/evaluation-case-set-v1",
            "cases": [deepcopy(row), row],
        }
    _compare(document, name)
    row["id"] = "\x00"
    row["metadata"] = {"bad": [1]}
    _compare(document, name)
    row["unexpected"] = False
    _compare(document, name)
    del row["unexpected"], row["expected"]
    _compare(document, name)
    row.update(id="restored", metadata={}, expected=None)
    _compare(document, name)


def test_row_extensions_and_invalid_containers_use_draft_diagnostics() -> None:
    run = example_project("judge")[0]
    row = run["records"][0]
    values: list[object] = [
        None,
        {},
        [],
        [False],
        [None],
        [dict(row, likelihood={})],
        [dict(row, likelihood={"basis": "invalid", "logprob_sum": True})],
    ]
    for value in values:
        run["records"] = value
        _compare(run, "run")


def test_score_and_metadata_values_match_draft_after_mutation() -> None:
    class Score(int):
        pass

    class Measurement(float):
        pass

    class Text(str):
        pass

    class Attributes(dict[str, Any]):
        pass

    class Rows(list[Any]):
        pass

    run = example_project("judge")[0]
    row = run["records"][0]
    run["records"] = [row]
    values: list[object] = [
        0,
        -1,
        0.0,
        1.5,
        -1e300,
        True,
        False,
        None,
        {},
        [],
        "",
        "2",
        "π" * 4096,
        "π" * 4097,
        Score(1),
        Measurement(2.5),
        Text("text"),
    ]
    for field in ("scores", "metadata"):
        original = row[field]
        row[field] = {}
        for value in values:
            row[field]["value"] = value
            _compare(run, "run")
        member = 42 if field == "scores" else "value"
        row[field] = {str(i): member for i in range(100)}
        _compare(run, "run")
        row[field]["extra"] = member
        _compare(run, "run")
        row[field] = Attributes(value=False)
        _compare(run, "run")
        row[field] = {Text("name"): member}
        _compare(run, "run")
        row[field] = original
    run["records"] = [Attributes(row)]
    _compare(run, "run")
    run["records"] = Rows([dict(row, scores={"value": True})])
    _compare(run, "run")


def test_identifier_and_nullable_error_match_draft_string_rules() -> None:
    run = example_project("judge")[0]
    row = run["records"][0]
    run["records"] = [row]
    identifiers: list[object] = [
        None,
        False,
        [],
        1.0,
        "",
        " ",
        "case\n",
        "\x1f",
        "ab\x7fcd",
        "a\u2028b",
        "e\u0301" * 64,
        "🔍" * 128,
        "🔍" * 129,
    ]
    for value in identifiers:
        row["id"] = value
        _compare(run, "run")
    row["id"] = "restored"
    errors: list[object] = [None, False, [], {}, "failed\n", "x" * 4096, "x" * 4097]
    for error in errors:
        row["error"] = error
        _compare(run, "run")


def test_changed_row_constraints_have_no_implicit_exemptions() -> None:
    run = example_project("judge")[0]
    run["records"] = run["records"][:2]
    run["records"][0]["error"] = "failed"
    validator = contracts._validator("run")
    for path, changed in [
        ((), {"prefixItems": [False]}),
        (("items",), {"maxProperties": 1}),
        (("items",), {"required": ["missing"]}),
        (("items", "properties"), {"input": False}),
        (("items", "properties", "input"), {"type": "null"}),
        (("items", "properties", "id"), {"enum": ["different"]}),
        (("items", "properties", "id"), {"minLength": 100}),
        (("items", "properties", "id"), {"pattern": "changed"}),
        (("items", "properties", "metadata"), {"minProperties": 2}),
        (("items", "properties", "metadata"), {"additionalProperties": False}),
        (
            ("items", "properties", "metadata", "additionalProperties"),
            {"enum": ["changed"]},
        ),
        (("items", "properties", "scores", "additionalProperties"), {"minimum": 100}),
        (("items", "properties", "error"), {"anyOf": [{"type": "string"}]}),
        (
            ("items", "properties", "error"),
            {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        ),
    ]:
        schema = deepcopy(validator.schema)
        assert isinstance(schema, dict)
        part = schema["properties"]["records"]
        for field in path:
            part = part[field]
        part.update(changed)
        expected = list(Draft202012Validator(schema).iter_errors(run))
        assert expected
        observed = type(validator)(schema).iter_errors(run)
        assert [_details(e) for e in observed] == [_details(e) for e in expected]
