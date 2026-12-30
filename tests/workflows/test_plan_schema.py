"""Workflow oneOf pruning must preserve the stock plan validator's errors."""

import pytest

from invarlock.core.runtime_provider.offline_profile import PlanValidator
from invarlock.public_contracts import _load_object_contract
from invarlock.workflows.plan_schema import plan_validator


def errors(validator, value):
    def details(error):
        return (
            error.message,
            error.validator,
            error.json_path,
            list(error.absolute_schema_path),
            [details(child) for child in error.context],
        )

    return [details(error) for error in validator.iter_errors(value)]


def grade_schema():
    plan = _load_object_contract("workflow_plan.schema.json")
    definitions = plan["$defs"]
    return {
        "$schema": plan["$schema"],
        "$id": plan["$id"],
        "$defs": definitions,
        "type": "array",
        "items": definitions["variant"]["properties"]["grade"],
    }


def test_grade_and_invalid_nested_fields_keep_all_diagnostics():
    schema = grade_schema()
    original = PlanValidator(schema)
    stock_rule = PlanValidator.VALIDATORS["oneOf"]
    fast = plan_validator(schema)
    assert type(fast) is not PlanValidator
    grade = {
        "kind": "assessment",
        "material": "sha256:" + "0" * 64,
        "method": "sha256:" + "1" * 64,
        "assessor": "sha256:" + "2" * 64,
    }
    software = {
        "kind": "repair",
        "language": "python",
        "starting": "return n",
        "faulty": True,
        "tests": [[1, 2]],
    }
    assert original.is_valid([grade, software])
    assert fast.is_valid([grade, software])
    for invalid in (
        {**grade, "method": "unexpected"},
        {**grade, "extra": False},
        {**grade, "kind": []},
        {**grade, "kind": "unsupported"},
        {**software, "tests": [[1, 2.0]]},
        {},
        1,
    ):
        value = [grade, invalid]
        expected = errors(original, value)
        assert expected and errors(fast, value) == expected
    assert PlanValidator.VALIDATORS["oneOf"] is stock_rule
    assert not PlanValidator({"type": "integer"}).is_valid(1.0)


@pytest.mark.parametrize(
    ("value", "valid"),
    [
        ({"type": "text", "a": 1}, True),
        ({"type": "text", "a": 1, "b": 2}, False),
        ({"type": "count", "a": 1, "b": 2}, True),
        ({"type": "text", "a": 1.0}, False),
        ({"type": "text"}, False),
        ({"type": "other", "b": 2}, False),
        (None, True),
        ([1], False),
    ],
)
def test_required_keys_cannot_hide_ambiguous_choices(value, valid):
    schema = {
        "oneOf": [
            {
                "type": "object",
                "required": ["a"],
                "properties": {"type": {"const": "text"}, "a": {"type": "integer"}},
            },
            {
                "type": "object",
                "required": ["b"],
                "properties": {"type": {"enum": ["text", "count"]}},
            },
            {"type": "null"},
        ]
    }
    stock = PlanValidator(schema)
    fast = plan_validator(schema)
    assert stock.is_valid(value) is valid
    assert errors(fast, value) == errors(stock, value)


@pytest.mark.parametrize(
    "unsupported",
    [
        {"$dynamicRef": "#item"},
        {"$dynamicAnchor": "item"},
        {"$anchor": "name"},
        {"$id": "https://example.invalid/nested"},
        {"$schema": "https://json-schema.org/draft/2020-12/schema"},
        {"$ref": "#/$defs/body/properties/value"},
        {"$ref": "https://example.invalid/remote"},
    ],
)
def test_other_resource_scopes_use_stock_validator(unsupported):
    schema = grade_schema()
    schema["$defs"] = {**schema["$defs"], "unused": unsupported}
    assert type(plan_validator(schema)) is PlanValidator


def test_boolean_alternative_is_not_pruned_as_an_object():
    schema = {"oneOf": [True, {"required": ["kind"]}]}
    fast = plan_validator(schema)
    assert fast.is_valid({})
    assert not fast.is_valid({"kind": "ambiguous"})


def test_unknown_root_dialect_uses_stock_validator():
    schema = {"$schema": "https://example.invalid/dialect", "oneOf": [True]}
    assert type(plan_validator(schema)) is PlanValidator


def test_repeated_local_refs_recheck_every_value_without_repeated_lookups(monkeypatch):
    calls = []
    stock = PlanValidator.VALIDATORS["$ref"]

    def track(validator, ref, value, parent):
        calls.append(ref)
        yield from stock(validator, ref, value, parent)

    monkeypatch.setitem(PlanValidator.VALIDATORS, "$ref", track)
    schema = {
        "type": "array",
        "items": {"$ref": "#/$defs/row"},
        "$defs": {
            "row": {
                "type": "object",
                "additionalProperties": False,
                "required": ["n"],
                "properties": {"n": {"$ref": "#/$defs/count"}},
            },
            "count": {"type": "integer", "minimum": 1},
        },
    }
    fast = plan_validator(schema)
    values: list[dict[str, int | float]] = [{"n": 3} for _ in range(64)]
    assert fast.is_valid(values)
    assert len(calls) <= 2
    values[-1]["n"] = 3.0
    assert not fast.is_valid(values)
    assert errors(fast, values) == errors(PlanValidator(schema), values)
    values[-1]["n"] = 3
    assert fast.is_valid(values)


@pytest.mark.parametrize("target", [True, False, {"type": "integer"}])
def test_local_refs_keep_siblings_and_boolean_targets(target):
    schema = {
        "$defs": {"value": target, "indirect": {"$ref": "#/$defs/value"}},
        "type": "array",
        "items": {"$ref": "#/$defs/indirect", "maximum": 5},
    }
    original = PlanValidator(schema)
    fast = plan_validator(schema)
    for value in ([2], [8], [2.0], [None, [1], False], [1, 2, "3"]):
        assert errors(original, value) == errors(fast, value)


def test_repeated_items_reuse_schema_setup_and_recheck_each_value(monkeypatch):
    schema = grade_schema()
    original = PlanValidator(schema)
    fast = plan_validator(schema)
    evolve = type(fast).evolve
    calls = 0

    def count(self, **changes):
        nonlocal calls
        calls += 1
        return evolve(self, **changes)

    monkeypatch.setattr(type(fast), "evolve", count)
    grade = {
        "kind": "repair",
        "language": "python",
        "starting": "return n",
        "faulty": False,
        "tests": [[1, 1], [2, 2]],
    }
    assert fast.is_valid([grade])
    setup = calls
    calls = 0
    values = [dict(grade) for _ in range(64)]
    assert fast.is_valid(values)
    assert calls <= setup
    for substitution in (
        {"tests": [[1, 1], [2, 2.0]]},
        {"tests": [[1, 1], [2, True]]},
        {"tests": [[1, 1], [2]]},
        {"extra": True},
    ):
        values[-1] = {**grade, **substitution}
        expected = errors(original, values)
        assert expected and errors(fast, values) == expected
    values[-1] = grade
    assert fast.is_valid(values)


def test_prepared_children_keep_prefix_and_boolean_semantics():
    schema = {
        "type": "array",
        "prefixItems": [{"type": "null"}],
        "items": {
            "type": "object",
            "properties": {"a": False, "b": True, "c": {"items": False}},
        },
    }
    original, fast = PlanValidator(schema), plan_validator(schema)
    for values in ([None, {"b": 1, "c": []}], [1, {"a": 3}], [None, {"c": [1]}]):
        assert errors(fast, values) == errors(original, values)


def test_schema_setup_preserves_ref_siblings_and_nested_paths():
    schema = {
        "$defs": {"label": {"type": ["string", "null"]}},
        "properties": {
            "labels": {
                "items": {"$ref": "#/$defs/label", "maxLength": 3},
                "uniqueItems": True,
            }
        },
        "additionalProperties": False,
    }
    original, fast = PlanValidator(schema), plan_validator(schema)
    for values in (["a", None], ["abcd", True], ["a", "a"], [3.0]):
        row = {"labels": values}
        assert errors(fast, row) == errors(original, row)


def test_additional_properties_recheck_values_and_keep_all_diagnostics():
    schema = {
        "$defs": {"count": {"type": "integer", "minimum": 1}},
        "type": "array",
        "items": {"type": "object", "additionalProperties": {"$ref": "#/$defs/count"}},
    }
    stock, fast = PlanValidator(schema), plan_validator(schema)
    value = [{"k": 1}, {"a": 2, "b": 3}]
    assert fast.is_valid(value)
    value[-1].update({"a": True, "b": 2.0, "c": 0})
    expected = errors(stock, value)
    assert len(expected) == 3 and errors(fast, value) == expected
    value[-1] = {}
    assert fast.is_valid(value)


def test_pattern_properties_and_named_fields_still_constrain_extras():
    schema = {
        "properties": {"a": {"type": "string"}},
        "patternProperties": {"^b": {"type": "boolean"}},
        "additionalProperties": {"type": "integer"},
    }
    stock, fast = PlanValidator(schema), plan_validator(schema)
    for value in ({"a": "ok", "bb": True, "c": 1}, {"b": 2, "c": False}, {"a": 0}):
        assert errors(fast, value) == errors(stock, value)
