"""Guard overlap depends on conflicting assignments to a shared state key."""

from itertools import product

from invarlock.workflows.functions import _table_keys


def table(guards):
    function = {
        "name": "lookup",
        "parameters": {
            "type": "object",
            "properties": {"field": {"type": "string"}},
            "required": ["field"],
            "additionalProperties": False,
        },
    }
    return {
        "functions": [{"type": "function", "function": function}],
        "simulator": {
            "kind": "table-v1",
            "rules": [
                {
                    "name": "lookup",
                    "arguments": {"field": field},
                    "when": when,
                    "set": {"observed": "yes"},
                    "observation": "read",
                }
                for field, when in guards
            ],
        },
    }


INITIAL = {"row": "0", "column": "0", "observed": "no"}


def test_dense_table_avoids_pairwise_scans_and_rechecks_shared_values():
    class Guard(dict):
        reads = 0

        def keys(self):
            Guard.reads += 1
            return super().keys()

    rows = [
        ("item", Guard(row=str(row), column=str(column)))
        for row, column in product(range(16), repeat=2)
    ]
    tools = table(rows)
    assert _table_keys(tools, INITIAL) == {"observed"}
    assert Guard.reads <= 4 * len(rows)
    rows[-1][1].update(rows[0][1])
    try:
        _table_keys(tools, INITIAL)
    except ValueError as exc:
        assert "ambiguous function transition" in str(exc)
    else:
        raise AssertionError("accepted a changed guard matching the first rule")


def test_table_disjointness_matches_pairwise_definition():
    states = [
        {
            key: value
            for key, value in zip(("row", "column"), pair, strict=True)
            if value is not None
        }
        for pair in product((None, "", "1"), repeat=2)
    ]
    for first, last in product(states, repeat=2):
        # An intervening call can use identical state with a different argument.
        tools = table([("item", first), ("color", first), ("item", last)])
        distinct = any(first[k] != last[k] for k in first.keys() & last.keys())
        try:
            assert _table_keys(tools, INITIAL) == {"observed"}
        except ValueError as exc:
            assert not distinct and "ambiguous function transition" in str(exc)
        else:
            assert distinct
