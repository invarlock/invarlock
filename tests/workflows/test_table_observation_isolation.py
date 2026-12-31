"""Changing a local session record must not modify a shared transition table."""

from invarlock.workflows import functions
from invarlock.workflows.contracts import digest


def test_table_observation_is_detached_from_shared_rules() -> None:
    tools = {
        "functions": [
            {
                "type": "function",
                "function": {
                    "name": "inspect",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
            }
        ],
        "simulator": {
            "kind": "table-v1",
            "rules": [
                {
                    "name": "inspect",
                    "arguments": {},
                    "when": {},
                    "set": {},
                    "observation": {"labels": ["green"]},
                }
            ],
        },
    }
    before = digest(tools)

    def inspect():
        _, event = functions.transition(
            "test",
            {"bin": "open"},
            tools,
            {"call": "inspect", "arguments": {}},
            [{}],
            functions.GENERATE,
        )
        assert event["ok"]
        return event["observation"]

    prior = inspect()
    later = inspect()
    prior["labels"][0] = "edited"
    assert later == {"labels": ["green"]}
    assert inspect() == {"labels": ["green"]}
    assert digest(tools) == before
