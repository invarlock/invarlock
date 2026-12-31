"""Prepare functional controls from complete local observations."""

import json

import pytest

from invarlock.workflows import select_probes
from invarlock.workflows.contracts import digest


def test_disagreement_with_a_reference_blocks_the_whole_selection():
    # Both references agree on the first input. The last result differs in type.
    with pytest.raises(ValueError, match="reference"):
        select_probes(
            ["empty", "single"],
            [0, 1],
            [0, 0],
            references=[[0, 1], [0, True]],
        )


def test_first_input_can_hide_a_difference():
    inputs = [{"items": []}, {"items": ["pear"]}, {"items": ["lime", "plum"]}]
    expected = [0, 1, 2]
    observed = [0, 0, 1]
    result = select_probes(inputs, expected, observed, references=[[0, 1, 2]])
    assert json.loads(json.dumps(result)) == {
        "count": 3,
        "inputs": digest(inputs),
        "expected": digest(expected),
        "observed": digest(observed),
        "references": [digest(expected)],
        "agreeing": [0],
        "distinguishing": [1, 2],
    }
    assert result == select_probes(inputs, expected, observed, references=[expected])
    assert "pear" not in json.dumps(result)


def test_exact_json_types_and_order():
    inputs = [True, 1, 1.0, "1", 0.0, -0.0]
    expected = [{"a": 1, "b": [None]}, [True], 2**53 + 1, [1, 2], 1, 0.0]
    observed = [{"b": [None], "a": 1}, [1], 2**53, [2, 1], 1.0, -0.0]
    result = select_probes(inputs, expected, observed)
    assert result["agreeing"] == [0]
    assert result["distinguishing"] == [1, 2, 3, 4, 5]
    assert result["references"] is None
    reverse = select_probes(inputs[::-1], expected[::-1], observed[::-1])
    assert reverse["agreeing"] == [5]
    assert reverse["distinguishing"] == [0, 1, 2, 3, 4]
    for key in ("inputs", "expected", "observed"):
        assert reverse[key] != result[key]


def test_no_substitute_for_an_absent_control():
    assert select_probes(["a"], [1], [1])["distinguishing"] == []
    assert select_probes(["a"], [1], [2])["agreeing"] == []


def test_duplicate_inputs_ignore_object_key_order():
    with pytest.raises(ValueError, match="duplicate"):
        select_probes([{"a": 1, "b": 2}, {"b": 2, "a": 1}], [0, 0], [0, 1])


@pytest.mark.parametrize(
    ("inputs", "expected", "observed", "references"),
    [
        ([], [], [], None),
        ("x", [1], [1], None),
        (["x"], (1,), [1], None),
        (["x"], [1], None, None),
        (["x"], [], [1], None),
        (["x"], [1], [], None),
        (["x"], [1], [1, 2], None),
        (["x"], [1], [1], []),
        (["x"], [1], [1], ([1],)),
        (["x"], [1], [1], [1]),
        (["x"], [1], [1], [[1], []]),
        (["x"], [1], [1], [[None]]),
        ([None], [1], [1], None),
        (["x"], [None], [1], None),
        (["x"], [1], [None], None),
    ],
)
def test_reject_incomplete_or_misaligned_vectors(
    inputs, expected, observed, references
):
    with pytest.raises(ValueError):
        select_probes(inputs, expected, observed, references=references)


def test_null_as_data_requires_explicit_opt_in():
    with pytest.raises(ValueError):
        select_probes([None], [None], [None], allow_null=1)
    result = select_probes(
        [None, "x"],
        [None, False],
        [None, None],
        references=[[None, False], [None, False]],
        allow_null=True,
    )
    assert result["agreeing"] == [0]
    assert result["distinguishing"] == [1]
    assert result["references"] == [digest([None, False])] * 2


@pytest.mark.parametrize(
    "value",
    [{1: "x"}, {"x": ("a",)}, b"data", float("nan"), float("inf"), "\ud800"],
)
def test_reject_lossy_or_invalid_json(value):
    with pytest.raises(ValueError):
        select_probes([1], [value], [value])


def test_cyclic_data_is_not_an_observation():
    observation = []
    observation.append(observation)
    with pytest.raises(ValueError, match="cyclic"):
        select_probes(["x"], [1], observation)
