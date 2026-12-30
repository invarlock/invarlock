"""Lossless optional numeric grading on independently approved plans and frozen text."""

from copy import deepcopy
from decimal import localcontext

import pytest

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.public_contracts import _load_object_contract
from invarlock.workflows.contracts import ROLES, cases, digest, encode, read, validate
from invarlock.workflows.diagnostics import _json_issues
from invarlock.workflows.grading import grade
from invarlock.workflows.plan_schema import plan_validator


def test_decimal_spelling_schema_rejects_trailing_newlines():
    schema = _load_object_contract("workflow_plan.schema.json")
    check = plan_validator(schema).evolve(schema=schema["$defs"]["decimal_token"])
    assert check.is_valid("4.00")
    assert not check.is_valid("4.00\n")


def rule(*values, operation="sum", places=2, tolerance="0"):
    return {
        "kind": "numeric",
        "arithmetic": "decimal-v1",
        "values": list(values),
        "unit": "kg",
        "places": places,
        "operation": operation,
        "tolerance": tolerance,
    }


def answer(number):
    return '{"unit":"kg","value":' + number + "}"


def test_literal_ratio_unit_is_bound_only_for_exact_arithmetic(tmp_path):
    path, trust, _ = generate(tmp_path, selection=["analysis"], variants=1)
    plan = read(path)
    signer = read(trust)["signer"]
    case = next(cases(plan))[-1]
    legacy = {**case["grade"], "unit": "km/h"}
    valid = dict(rule("0.9", "1.1"), unit="km/h")
    for bad in ("km//h", "/h", "km/", "km/h/s", " km/h", "km/h\n", "k" * 95 + "/h"):
        case["grade"] = dict(valid, unit=bad)
        with pytest.raises(ValueError):
            validate(plan, workflows.expectations(plan, signer))
    case["grade"] = legacy
    with pytest.raises(ValueError):
        validate(plan, workflows.expectations(plan, signer))
    case["grade"] = valid
    approved = workflows.expectations(plan, signer)
    validate(plan, approved)
    assert grade(valid, '{"unit":"km/h","value":2}', {}) == 1
    assert grade(valid, '{"unit":"km/H","value":2}', {}) == 0
    case["grade"] = dict(valid, unit="m/s")
    with pytest.raises(ValueError, match="inventory"):
        validate(plan, approved)


@pytest.mark.parametrize(
    ("spec", "value", "expected"),
    [
        (rule("1.245", "1e-90"), "1.25", 1),
        (rule("1.245", "1e-90"), "1.24", 0),
        (rule("1.245", "1e-90", "-1e-90"), "1.24", 1),
        (rule("-1.245", "-1e-90"), "-1.25", 1),
        (rule("1.235"), "1.24", 1),
        (rule("2.49", "0", operation="mean"), "124e-2", 1),
        (rule("2", "0", "0", operation="mean"), "0.67", 1),
        (rule("1000000000000000", "0.01"), "1000000000000000.01", 1),
        (rule("1000000000000000"), "1000000000000000.01", 0),
        (rule("1", tolerance="0.01"), "1.01000000000000000001", 0),
        (rule("1", tolerance="0.01"), "0.99", 1),
        (rule("1e-128", "-1e-128"), "-0.000", 1),
        (rule("0"), "1e-128", 0),
    ],
)
def test_decimal_round_once_and_preserve_answer_lexeme(spec, value, expected):
    with localcontext() as ctx:
        ctx.prec = 3
        assert grade(spec, answer(value), {}) == expected
        if not expected:
            assert _json_issues(spec, answer(value)) == ["outside_tolerance"]


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (answer("true"), "numeric_format"),
        (answer('"1.00"'), "numeric_format"),
        (answer("1e-129"), "numeric_range"),
        (answer("0e999999999"), "numeric_range"),
        (answer("1." + "0" * 127), "numeric_range"),
        ('{"unit":"kg","value":1,"value":0}', "invalid_json"),
        ('{"unit":"g","value":0}', "unit_mismatch"),
        (answer("NaN"), "invalid_json"),
    ],
)
def test_decimal_rejects_malformed_or_unbounded_answer(text, reason):
    spec = rule("1", tolerance="1")
    assert grade(spec, text, {}) == 0
    assert _json_issues(spec, text) == [reason]


@pytest.mark.parametrize(
    ("fields", "extra"),
    [
        ('"unit":"kg","value":1.25', []),
        ('"unit":"kg","value":1.25000000000000001', ["outside_tolerance"]),
        ('"unit":"kg","value":1e-129', ["numeric_range"]),
        ('"unit":"g","value":1240', ["unit_mismatch"]),
        ('"unit":"g","value":null', ["unit_mismatch"]),
        ('"unit":"kg","value":"4"', []),
        ('"value":4', []),
    ],
)
def test_numeric_format_preserves_observable_issues(fields, extra):
    spec = rule("1.245", tolerance="0.01")
    text = "{" + fields + ',"note":"private"}'
    assert grade(spec, text, {}) == 0
    assert _json_issues(spec, text) == ["numeric_format", *extra]


def test_decimal_plan_validation_and_inventory(tmp_path):
    path, trust, _ = generate(tmp_path, selection=["analysis"], variants=1)
    plan = read(path)
    signer = read(trust)["signer"]
    valid = rule("-1e15", "0.001", "2E+2", "1e-128", tolerance="1e-5")
    case = next(cases(plan))[-1]
    case["grade"] = valid
    approved = workflows.expectations(plan, signer)
    validate(plan, approved)
    for changes in (
        {"values": [1]},
        {"values": ["-1000000000000000.0000001"]},
        {"values": ["+1"]},
        {"values": ["01"]},
        {"values": ["1\n"]},
        {"values": ["1e-129"]},
        {"values": ["1." + "1" * 127]},
        {"values": ["NaN"]},
        {"values": []},
        {"tolerance": "-1e-99"},
        {"tolerance": 0},
        {"tolerance": "2e15"},
        {"arithmetic": "unknown"},
        {"extra": True},
    ):
        case["grade"] = {**valid, **changes}
        with pytest.raises(ValueError):
            validate(plan, workflows.expectations(plan, signer))
    case["grade"] = dict(valid, values=["0.0010"])
    with pytest.raises(ValueError, match="inventory"):
        validate(plan, approved)


def test_decimal_regrade_keeps_verified_original(tmp_path):
    path, trust, key = generate(tmp_path, selection=["analysis"], variants=1)
    plan = read(path)
    slot, _, _, case = next(cases(plan))
    case["grade"] = {
        "kind": "numeric",
        "values": [10**15],
        "unit": "kg",
        "operation": "sum",
        "places": 2,
        "tolerance": 0,
    }
    for side, val in (
        ("baseline", "1000000000000000"),
        ("subject", "1000000000000000.01"),
    ):
        script = {slot: [answer(val)]}
        (tmp_path / f"{side}.json").write_bytes(encode(script))
        plan[side]["artifact"] = digest(script)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    work, pack = tmp_path / "journal", tmp_path / "pack"
    for role in ROLES:
        workflows.collect(path, trust, key, work, role)
    original = workflows.publish(path, trust, key, work, pack)
    assert original["policy_result"] == "pass"
    revised, out = tmp_path / "revised.json", tmp_path / "rescore.json"
    next(cases(plan))[-1]["grade"] = rule("1000000000000000")
    revised.write_bytes(encode(plan))
    result = workflows.rescore(pack, trust, revised, key, out)
    assert result["profile"]["policy_result"] == "regression"
    assert workflows.verify_rescore(pack, trust, revised, out) == result
    assert result["original_review"] == original["review"]
    assert result["original_plan"] != result["revised_plan"]
    assert workflows.verify(pack, trust) == original
    changed = deepcopy(plan)
    next(cases(changed))[-1]["prompt"] += " Changed."
    revised.write_bytes(encode(changed))
    with pytest.raises(ValueError, match="only changed"):
        workflows.verify_rescore(pack, trust, revised, out)
