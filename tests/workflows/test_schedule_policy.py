"""Independent schedule rules must be complete before any evidence is read."""

from copy import deepcopy

import pytest

from invarlock.workflows.contracts import digest
from invarlock.workflows.qualification import requirements_check


def policy():
    def run(name, n):
        return {
            "name": name,
            "against": None if n == 1 else "serial",
            "kind": "reference" if n == 1 else "batch",
            "trust": {
                "format": "invarlock/workflow-trust-v1",
                "plan": digest(name),
                "inventory": digest(0),
                "signer": digest(1),
            },
            "limits": {
                "subject": {
                    "cap": n,
                    "minimum_peak": n,
                    "worker_sessions": [5],
                    "minimum_cohort_changes": 0 if n == 1 else 1,
                }
            },
        }

    return {
        "format": "invarlock/workflow-qualification-v1",
        "roles": {
            "subject": {
                "torch": "t",
                "cuda": "c",
                "memory": 1,
                "minimum_sessions": 5,
                "minimum_multiturn": 1,
                "minimum_prompt_tokens": 1,
            }
        },
        "runs": [run("serial", 1), run("batch", 2)],
    }


def test_policy_before_packages():
    rules = policy()
    requirements_check(rules)
    for path, value in (
        (("format",), "invarlock/workflow-trust-v1"),
        (("roles",), {}),
        (("roles", "subject", "memory"), True),
        (("roles", "subject", "minimum_sessions"), 0),
        (("runs",), rules["runs"][:1]),
        (("runs", 1, "kind"), "repeat"),
        (("runs", 1, "against"), "batch"),
        (("runs", 1, "name"), "serial"),
        (("runs", 1, "name"), "batch\n"),
        (("runs", 1, "trust", "plan"), digest("serial")),
        (("runs", 1, "trust", "inventory"), digest(0) + "\n"),
        (("runs", 1, "limits"), {}),
        (("runs", 1, "limits", "subject", "cap"), 2.0),
        (("runs", 1, "limits", "subject", "minimum_peak"), 1),
        (("runs", 1, "limits", "subject", "worker_sessions"), [2, 3]),
        (("runs", 0, "limits", "subject", "cap"), 2),
        (("runs", 0, "limits", "subject", "minimum_cohort_changes"), 1),
        (("extra",), "unapproved"),
    ):
        invalid = deepcopy(rules)
        here = invalid
        for k in path[:-1]:
            here = here[k]
        here[path[-1]] = value
        with pytest.raises(ValueError):
            requirements_check(invalid)
