"""Opaque tasks should iterate in the same order in Python and on disk."""

import json

from invarlock.workflows import ratings
from invarlock.workflows.contracts import digest, encode
from invarlock.workflows.schedule import jobs


def test_python_assignments_do_not_preserve_side_order():
    reviewer = digest("first reader")
    panel = [reviewer, digest("second reader")]
    plan = {
        "workflows": [
            {
                "id": "axis",
                "rating": {
                    "reviewers": panel,
                    "repetitions": 2,
                    "adjudicator": digest("deciding reader"),
                    "rubric": "Follow the user request.",
                },
                "scenarios": [
                    {
                        "id": "group",
                        "variants": [
                            {
                                "id": "one",
                                "prompt": "Summarize the edit.",
                                "reference": "A date changed.",
                            },
                            {
                                "id": "two",
                                "prompt": "Summarize the edit.",
                                "reference": "A date changed.",
                            },
                        ],
                    }
                ],
            }
        ]
    }
    rows = {
        side: {
            "axis/group/" + variant: {
                "answer": None
                if side == "subject" and variant == "two"
                else "The date changed."
            }
            for variant in ("one", "two")
        }
        for side in ("baseline", "subject")
    }
    batch = jobs(plan, "judge", rows)
    tasks = ratings.assignments(digest(plan), batch)
    disk = json.loads(encode(tasks))
    reverse = ratings.assignments(digest(plan), list(reversed(batch)))
    assert len(tasks) == 3 and tasks == disk == reverse
    for actor, task in tasks.items():
        order = list(task["items"])
        assert len(order) == 3
        assert len({digest(item) for item in task["items"].values()}) == 1
        assert order == list(disk[actor]["items"]) == list(reverse[actor]["items"])
