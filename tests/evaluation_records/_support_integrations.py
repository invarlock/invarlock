"""Inspect logs and scalar evaluator results."""

from __future__ import annotations


def inspect_log():
    return {
        "version": 2,
        "status": "success",
        "samples": [
            {
                "id": "a",
                "input": "q",
                "target": "a",
                "output": {"choices": [{"message": {"content": "a"}}]},
                "scores": {},
                "epoch": 1,
            }
        ],
    }


def native_entry(evaluator: str) -> dict:
    entry = {"id": "case-1", "metadata": {"slice": "baseline", "nested": {"fact": 1}}}
    payloads = {
        "deepeval": {
            "test_case": {
                "input": "Question?",
                "actual_output": "Answer",
                "expected_output": "Answer",
                "context": ["source"],
            },
            "metric_result": {"score": 1.0, "reason": "match"},
        },
        "ragas": {
            "sample": {
                "user_input": "Question?",
                "response": "Answer",
                "reference": "Answer",
                "retrieved_contexts": ["source"],
            },
            "metric_result": {"value": 1.0, "reason": None, "traces": None},
        },
        "lighteval": {
            "doc": {
                "query": "Question?",
                "choices": ["Wrong", "Answer"],
                "gold_index": 1,
            },
            "model_response": {"text": ["Answer"], "logprobs": [-0.125]},
            "metric_result": 1.0,
        },
        "hugging-face-evaluate": {
            "input": "Question?",
            "predictions": ["Answer"],
            "references": ["Answer"],
            "metric_result": {"exact_match": 1.0},
        },
        "autoevals": {
            "input": "Question?",
            "output": "Answer",
            "expected": "Answer",
            "metric_result": {"name": "ExactMatch", "score": 1.0, "metadata": {}},
        },
        "openevals": {
            "inputs": "Question?",
            "outputs": "Answer",
            "reference_outputs": "Answer",
            "metric_result": {"key": "exact_match", "score": True},
        },
        "arize-phoenix-evals": {
            "record": {"input": "Question?", "output": "Answer", "expected": "Answer"},
            "metric_result": {"score": 1.0, "name": "exact_match", "kind": "code"},
        },
        "opik": {
            "dataset_item": {
                "input": "Question?",
                "output": "Answer",
                "reference": "Answer",
            },
            "metric_result": {
                "name": "equals_metric",
                "value": 1.0,
                "scoring_failed": False,
            },
        },
    }
    return {**entry, **payloads[evaluator]}
