"""Diagnostics describe observable differences without choosing a record ID."""

import json

from invarlock.workflows.diagnostics import _json_issues
from invarlock.workflows.grading import grade


def test_structured_record_diagnostics():
    a = {"id": "first", "qty": 1, "parts": [1, 2, 1]}
    b = {"id": "other", "qty": 2, "parts": [1, 2, 1]}
    for unordered in ([], ["items"]):
        rule = {
            "kind": "structured",
            "expected": {"items": [a, b, a]},
            "unordered": unordered,
        }

        def check(value, *issues, rule=rule):
            text = value if isinstance(value, str) else json.dumps({"items": value})
            assert grade(rule, text, {}) == int(not issues)
            assert sorted(_json_issues(rule, text)) == sorted(issues)

        check([a, dict(reversed(list(b.items()))), a])
        check([a, a, b], *([] if unordered else ["list_order"]))
        check([b, b, a], "list_multiplicity")
        check([a, a], "list_members")
        check([a, a, a], "list_members", "list_multiplicity")
        check(
            [a, {"id": "other", "parts": b["parts"]}, a],
            "list_members",
            "missing_field",
        )
        check([a, dict(b, qty=None), a], "list_members", "null_mismatch")
        check([a, dict(b, qty=True), a], "list_members", "type_mismatch")
        check([a, dict(b, id="first"), a], "list_members", "field_value")
        check([a, dict(b, tag=None), a], "list_members", "extra_field")
        check([a, dict(b, parts=[1, 1, 2]), a], "list_members", "list_order")
        check([a, dict(b, parts=[2, 1, 2]), a], "list_members", "list_multiplicity")
        check([a, dict(b, qty=None), dict(a, qty=True)], "list_members")
        check('{"items":[{"id":"x","id":"y"}]}', "invalid_json")


def test_nested_fields_do_not_inherit_top_level_list_policy():
    target = {"tags": [1, 2], "item": {"tags": [1, 2], "owner": None}}
    rule = {"kind": "structured", "expected": target, "unordered": ["tags"]}
    valid = json.dumps(dict(target, tags=[2, 1]))
    assert grade(rule, valid, {}) == 1 and _json_issues(rule, valid) == []
    text = json.dumps({"item": {"tags": [2, 1]}})
    assert grade(rule, text, {}) == 0
    assert _json_issues(rule, text) == ["missing_field", "field_value", "list_order"]
