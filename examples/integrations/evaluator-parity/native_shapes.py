"""Native field dictionaries for contract replay, never claimed SDK execution."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, NamedTuple


def _metadata(evaluator, row, version):
    metadata = deepcopy(row["metadata"])
    if "likelihood" in row:
        metadata["invarlock_likelihood"] = {
            **row["likelihood"],
            "source": {"name": evaluator, "version": version},
        }
        metadata["invarlock_original_likelihood"] = deepcopy(row["likelihood"])
        if evaluator in ("lm-evaluation-harness", "promptfoo"):
            from invarlock.evaluation_record_contracts.contracts import digest

            native_input = {
                "text" if evaluator == "lm-evaluation-harness" else "prompt": row[
                    "input"
                ]
            }
            metadata["invarlock_likelihood"]["input_digest"] = digest(native_input)
    return metadata


class _ScalarProfile(NamedTuple):
    container: str | None
    # Field names for the retained prompt, output and reference.
    fields: tuple[str, str, str]
    score_key: str = "score"
    name_key: str | None = None

    def inputs(self, prompt: Any, output: Any, expected: Any) -> dict[str, Any]:
        input_key, output_key, expected_key = self.fields
        fields = {input_key: prompt, output_key: output, expected_key: expected}
        return {self.container: fields} if self.container else fields

    def result(self, score: float) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self.name_key:
            result[self.name_key] = "exact_match"
        result[self.score_key] = score
        return result


_SCALAR_PROFILES = {
    "deepeval": _ScalarProfile(
        "test_case", ("input", "actual_output", "expected_output")
    ),
    "ragas": _ScalarProfile(
        "sample", ("user_input", "response", "reference"), score_key="value"
    ),
    "autoevals": _ScalarProfile(None, ("input", "output", "expected"), name_key="name"),
    "openevals": _ScalarProfile(
        None, ("inputs", "outputs", "reference_outputs"), name_key="key"
    ),
    "arize-phoenix-evals": _ScalarProfile(
        "record", ("input", "output", "expected"), name_key="name"
    ),
    "opik": _ScalarProfile(
        "dataset_item",
        ("input", "output", "reference"),
        score_key="value",
        name_key="name",
    ),
}

# Table columns follow the same order, with a record ID first and score last.
_TABLE_COLUMNS = {
    "azure-ai-evaluation": (
        "inputs.record_id",
        "inputs.input",
        "inputs.response",
        "inputs.ground_truth",
        "outputs.exact_match.score",
    ),
    "evidently": ("record_id", "input", "output", "reference", "exact_match"),
    "mlflow": ("record_id", "input", "prediction", "target", "exact_match/score"),
}


def _record_metadata(evaluator, metadata, identifier, expected):
    """Bind the case to attempts where the native record lacks a reference field."""
    if evaluator in ("promptfoo", "garak"):
        return {
            **metadata,
            "invarlock_id": identifier,
            "invarlock_expected": expected,
        }
    return metadata


def _native_records(
    evaluator: str, rows: list[dict[str, Any]], version: str
) -> list[dict[str, Any]]:
    """Build ordered records, including both events for each OpenAI Evals case."""
    # Unsupported profiles are rejected only after reading the first case.
    scalar = columns = None
    if isinstance(evaluator, str):
        scalar = _SCALAR_PROFILES.get(evaluator)
        columns = _TABLE_COLUMNS.get(evaluator)
    results: list[dict[str, Any]] = []
    for row in rows:
        identifier = row["id"]
        prompt = row["input"]
        expected = row["expected"]
        output = row["output"]
        metadata = _metadata(evaluator, row, version)
        score = float(output == expected) if output is not None else 0.0
        metadata = _record_metadata(evaluator, metadata, identifier, expected)
        if evaluator == "inspect-ai":
            native = {
                "id": identifier,
                "input": prompt,
                "target": expected,
                "metadata": metadata,
                "output": {
                    "choices": []
                    if output is None
                    else [{"message": {"content": output}}]
                },
                "scores": {},
            }
        elif evaluator == "lm-evaluation-harness":
            native = {
                "doc_id": identifier,
                "doc": {"text": prompt},
                "target": expected,
                "arguments": [[prompt, expected]],
                "filtered_resps": [output],
                "metadata": metadata,
            }
        elif evaluator == "promptfoo":
            native = {
                "testIdx": identifier,
                "promptIdx": 0,
                "prompt": {"raw": prompt},
                "testCase": {
                    "vars": {"prompt": prompt},
                    "metadata": metadata,
                },
                "response": {"output": output},
                "success": True,
                "failureReason": 0,
            }
        elif evaluator == "langfuse":
            native = {
                "item": {
                    "id": identifier,
                    "input": prompt,
                    "expected_output": expected,
                    "metadata": metadata,
                },
                "output": output,
                "evaluations": [],
                "trace_id": None,
                "dataset_run_id": None,
            }
        elif scalar:
            native = {
                "id": identifier,
                "metadata": metadata,
                **scalar.inputs(prompt, output, expected),
                "metric_result": scalar.result(score),
            }
        elif evaluator == "lighteval":
            native = {
                "id": identifier,
                "metadata": metadata,
                "doc": {
                    "query": prompt,
                    "choices": [] if expected is None else [expected],
                    "gold_index": 0,
                },
                "model_response": {"text": [output]},
                "metric_result": {"exact_match": score},
            }
        elif evaluator == "hugging-face-evaluate":
            native = {
                "id": identifier,
                "metadata": metadata,
                "input": prompt,
                "predictions": [output],
                "references": [expected],
                "metric_result": {"exact_match": score},
            }
        elif evaluator == "pydantic-evals":
            native = {
                "name": identifier,
                "inputs": prompt,
                "expected_output": expected,
                "output": output,
                "scores": {"exact_match": {"value": score}},
                "metadata": metadata,
            }
        elif columns:
            id_key, input_key, output_key, expected_key, score_key = columns
            native = {
                id_key: identifier,
                input_key: prompt,
                output_key: output,
                expected_key: expected,
                score_key: score,
                "metadata": metadata,
            }
        elif evaluator == "garak":
            native = {
                "uuid": identifier,
                "status": 2,
                "prompt": prompt,
                "outputs": [output],
                "detector_results": {"exact_match": [score]},
                "metadata": metadata,
            }
        elif evaluator == "trulens":
            native = {
                "record_id": identifier,
                "main_input": prompt,
                "main_output": output,
                "ground_truth": expected,
                "feedback_results": [{"name": "exact_match", "result": score}],
                "metadata": metadata,
            }
        elif evaluator == "openai-evals":
            results.extend(
                [
                    {
                        "sample_id": identifier,
                        "type": "sampling",
                        "data": {
                            "prompt": prompt,
                            "sampled": output,
                            "metadata": metadata,
                        },
                    },
                    {
                        "sample_id": identifier,
                        "type": "match",
                        "data": {"correct": bool(score), "expected": expected},
                    },
                ]
            )
            continue
        else:
            raise ValueError(f"unsupported evaluator profile: {evaluator}")
        results.append(native)
    return results


def payload(
    evaluator: str,
    rows: list[dict[str, Any]],
    version: str,
    *,
    run_id: str = "retained-contract-replay",
) -> Any:
    """Express the same retained cases in each explicitly supported native shape."""
    results = _native_records(evaluator, rows, version)
    if evaluator == "inspect-ai":
        return {"version": 2, "status": "success", "samples": results}
    if evaluator == "langfuse":
        return {
            "format": "invarlock/langfuse-export-v1",
            "sdk_version": version,
            "result": {
                "name": "retained-contract-replay",
                "run_name": run_id,
                "experiment_id": "contract-replay",
                "item_results": results,
                "run_evaluations": [],
            },
        }
    if evaluator == "pydantic-evals":
        return {"cases": results, "failures": []}
    if evaluator == "garak":
        # Source cases retain the original metadata without the attempt fields.
        cases = []
        for row in rows:
            metadata = _metadata(evaluator, row, version)
            cases.append(
                {
                    "native_id": row["id"] + ":0",
                    "id": row["id"],
                    "input": row["input"],
                    "expected": row["expected"],
                    "metadata": metadata,
                }
            )
        return {"attempts": results, "source_cases": cases}
    if evaluator == "mlflow":
        return {"prediction_table": results, "metrics": {}}
    if evaluator == "evidently":
        return {"rows": results, "score_columns": ["exact_match"]}
    wrapper = {
        "azure-ai-evaluation": "rows",
        "trulens": "records",
        "openai-evals": "events",
    }.get(evaluator)
    return {wrapper: results} if wrapper else results
