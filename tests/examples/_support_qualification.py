"""Native batch, scalar and Inspect test results."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


def native(provider, cases):
    rows = []
    for position, case in enumerate(cases):
        correct = case["output"] == case["reference"]
        if provider == "promptfoo":
            rows.append(
                {
                    "testCase": {
                        "description": case["record_id"],
                        "vars": {"output": case["output"]},
                        "assert": [{"type": "equals", "value": case["reference"]}],
                        "options": {},
                    },
                    "vars": {"output": case["output"]},
                    "provider": {"id": "echo"},
                    "prompt": {
                        "raw": case["output"],
                        "label": "{{output}}",
                        "config": {},
                    },
                    "testIdx": position,
                    "promptIdx": 0,
                    "response": {"output": case["output"]},
                    "score": float(correct),
                    "success": correct,
                    "gradingResult": {
                        "pass": correct,
                        "score": float(correct),
                        "componentResults": [
                            {
                                "pass": correct,
                                "score": float(correct),
                                "assertion": {
                                    "type": "equals",
                                    "value": case["reference"],
                                },
                            }
                        ],
                    },
                }
            )
        elif provider == "evidently":
            rows.append(
                {
                    "record_id": case["record_id"],
                    "output": case["output"],
                    "reference": case["reference"],
                    "exact_match": correct,
                }
            )
        elif provider == "langfuse":
            rows.append(
                {
                    "item": {
                        "input": case["input"],
                        "expected_output": case["reference"],
                        "metadata": {
                            "record_id": case["record_id"],
                            "output": case["output"],
                        },
                    },
                    "output": case["output"],
                    "evaluations": [
                        {
                            "name": "exact_match",
                            "value": correct,
                            "data_type": "BOOLEAN",
                        }
                    ],
                }
            )
        elif provider == "azure-ai-evaluation":
            rows.append(
                {
                    "inputs.record_id": case["record_id"],
                    "inputs.response": case["output"],
                    "inputs.ground_truth": case["reference"],
                    "outputs.exact_match.exact_match": float(correct),
                }
            )
        else:
            rows.append(
                {
                    "name": case["record_id"],
                    "inputs": {
                        "record_id": case["record_id"],
                        "input": case["input"],
                        "output": case["output"],
                    },
                    "expected_output": case["reference"],
                    "output": case["output"],
                    "assertions": {"exact_match": {"value": correct}},
                    "evaluator_failures": [],
                    "scores": {},
                    "labels": {},
                }
            )
    if provider == "promptfoo":
        return {"results": {"results": rows}}
    if provider == "langfuse":
        return {"item_results": rows, "run_evaluations": []}
    if provider == "pydantic-evals":
        return {"cases": rows, "failures": [], "report_evaluator_failures": []}
    return {"rows": rows}


def rows_for(provider, document):
    if provider == "promptfoo":
        return document["results"]["results"]
    return document[
        {"langfuse": "item_results", "pydantic-evals": "cases"}.get(provider, "rows")
    ]


def result(provider, correct=True):
    value = float(correct)
    if provider == "openevals":
        return {"score": correct, "key": "exact_match"}
    if provider == "deepeval":
        return {
            "score": value,
            "metric_score": value,
            "successful": correct,
            "threshold": 1,
            "error": None,
        }
    if provider in {"autoevals", "opik"}:
        return {
            "score": value,
            "name": "ExactMatch" if provider == "autoevals" else "equals_metric",
            "error": None,
        }
    return {"score": value}


ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/evaluator-qualification"


def _upstream(monkeypatch, score):
    calls = []

    def match(**configuration):
        calls.append(configuration)
        return score

    modules = {
        name: ModuleType(name)
        for name in (
            "inspect_ai",
            "inspect_ai.model",
            "inspect_ai.scorer",
            "inspect_ai.solver",
        )
    }
    modules["inspect_ai.model"].ChatMessageUser = lambda **kwargs: SimpleNamespace(
        **kwargs
    )
    modules["inspect_ai.model"].ModelOutput = SimpleNamespace(
        from_content=lambda **kwargs: SimpleNamespace(completion=kwargs["content"])
    )
    modules["inspect_ai.scorer"].Target = lambda value: value
    modules["inspect_ai.scorer"].match = match
    modules["inspect_ai.solver"].TaskState = lambda **kwargs: SimpleNamespace(**kwargs)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.syspath_prepend(str(EXAMPLE))
    return calls
