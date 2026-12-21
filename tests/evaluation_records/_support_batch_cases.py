"""Fresh native batch exports for alias, metadata and malformed-input tests."""

from __future__ import annotations


def _pydantic_report(**fields):
    return {"cases": [{"name": "a", "inputs": "q", "output": "a", **fields}]}


def _azure_report(fields):
    return {"rows": [{"inputs.record_id": "a", **fields}]}


def _evidently_table(**settings):
    return {"rows": [{"record_id": "a", "output": "a"}], **settings}


def _mlflow_table(**fields):
    row = {"record_id": "a", "input": "q", "prediction": "a", **fields}
    return {"prediction_table": [row]}


def _garak_attempt(*, status=2, prompt="q", output="a", **fields):
    return {
        "uuid": "a",
        "status": status,
        "prompt": prompt,
        "outputs": [output],
        **fields,
    }


def _trulens_export(**fields):
    return {"records": [{"record_id": "a", **fields}]}


def malformed_batches():
    return [
        ("pydantic-evals", {"cases": [], "failures": [{"name": "a", "inputs": "q"}]}),
        ("pydantic-evals", _pydantic_report(error={"code": 500})),
        (
            "pydantic-evals",
            _pydantic_report(
                likelihood={"x": 1}, metadata={"invarlock_likelihood": {"x": 2}}
            ),
        ),
        ("pydantic-evals", _pydantic_report(scores={"overflow": 10**400})),
        (
            "azure-ai-evaluation",
            _azure_report(
                {
                    "inputs.response": "a",
                    "metadata": {"slice": "a"},
                    "inputs.metadata": {"slice": "b"},
                }
            ),
        ),
        (
            "azure-ai-evaluation",
            _azure_report(
                {
                    "inputs.response": "answer",
                    "metadata": {"flag": True},
                    "inputs.metadata": {"flag": 1},
                }
            ),
        ),
        ("azure-ai-evaluation", _azure_report({})),
        ("mlflow", {"rows": {"columns": ["record_id", "prediction"], "data": [["a"]]}}),
        ("evidently", _evidently_table(columns={"unknown": "field"})),
        ("evidently", _evidently_table(columns={"output": False})),
        ("evidently", _evidently_table(score_columns=["x", "x"])),
        ("evidently", _evidently_table(score_columns=[False])),
        ("garak", {"entries": [{"entry_type": "unrecognized"}]}),
        ("garak", {"attempts": [_garak_attempt(status=True)]}),
        ("garak", {"attempts": [_garak_attempt(status=9)]}),
        ("garak", {"attempts": [{"uuid": "a", "status": 2, "outputs": ["a"]}]}),
        (
            "garak",
            {
                "attempts": [
                    {"uuid": "a", "status": 1, "prompt": "q", "outputs": []},
                    _garak_attempt(prompt="changed"),
                ]
            },
        ),
        (
            "trulens",
            {**_trulens_export(input="q", output="a"), "feedback_columns": ["x", "x"]},
        ),
        (
            "trulens",
            {**_trulens_export(input="q", output="a"), "feedback_columns": [False]},
        ),
        (
            "trulens",
            _trulens_export(input="q", output="a", meta={}, metadata={"slice": "a"}),
        ),
        ("trulens", _trulens_export(input="q")),
        ("trulens", _trulens_export(output="a")),
        (
            "trulens",
            _trulens_export(
                input="q",
                output="a",
                feedback_results=[
                    {"name": "x", "result": 1},
                    {"name": "x", "result": 1},
                ],
            ),
        ),
        (
            "trulens",
            _trulens_export(
                main_input="q", main_error="provider timeout", error="different failure"
            ),
        ),
    ]


def conflicting_batch_aliases():
    return [
        (
            "azure-ai-evaluation",
            _azure_report({"inputs.id": "other", "inputs.response": "answer"}),
        ),
        (
            "azure-ai-evaluation",
            _azure_report(
                {
                    "inputs.query": "question",
                    "inputs.input": "other question",
                    "inputs.response": "answer",
                }
            ),
        ),
        (
            "azure-ai-evaluation",
            _azure_report(
                {"inputs.response": "answer", "outputs.response": "other answer"}
            ),
        ),
        (
            "mlflow",
            {
                **_mlflow_table(),
                "rows": [{"record_id": "a", "input": "q", "prediction": "b"}],
            },
        ),
        ("mlflow", _mlflow_table(predictions="b")),
        ("mlflow", _mlflow_table(target="a", targets="b")),
        (
            "evidently",
            {
                "dataset": [{"record_id": "a", "output": "a"}],
                "rows": [{"record_id": "a", "output": "b"}],
            },
        ),
        ("evidently", _evidently_table(columns={"expected": "output"})),
        (
            "garak",
            {"attempts": [_garak_attempt()], "entries": [_garak_attempt(output="b")]},
        ),
        (
            "openai-evals",
            {
                "events": [
                    {
                        "sample_id": "a",
                        "type": "sampling",
                        "data": {"prompt": "q", "sampled": "a"},
                    },
                    {
                        "sample_id": "a",
                        "type": "match",
                        "data": {
                            "prompt": "other",
                            "sampled": "a",
                            "correct": True,
                        },
                    },
                ]
            },
        ),
        ("trulens", _trulens_export(main_input="q", input="other", main_output="a")),
        ("trulens", _trulens_export(main_input="q", main_output="a", output="other")),
    ]


def equal_batch_aliases():
    return [
        (
            "azure-ai-evaluation",
            _azure_report(
                {
                    "inputs.id": "a",
                    "inputs.query": "q",
                    "inputs.input": "q",
                    "inputs.response": "a",
                    "outputs.response": "a",
                }
            ),
        ),
        (
            "trulens",
            _trulens_export(main_input="q", input="q", main_output="a", output="a"),
        ),
    ]


def batch_with_metadata(evaluator, metadata):
    return {
        "pydantic-evals": _pydantic_report(metadata=metadata),
        "azure-ai-evaluation": _azure_report(
            {
                "inputs.input": "q",
                "inputs.response": "a",
                "inputs.metadata": metadata,
            }
        ),
        "evidently": {
            "rows": [
                {"record_id": "a", "input": "q", "output": "a", "metadata": metadata}
            ]
        },
        "mlflow": _mlflow_table(metadata=metadata),
        "garak": {"attempts": [_garak_attempt(metadata=metadata)]},
        "openai-evals": {
            "events": [
                {
                    "sample_id": "a",
                    "type": "sampling",
                    "data": {"prompt": "q", "sampled": "a", "metadata": metadata},
                }
            ]
        },
        "trulens": _trulens_export(main_input="q", main_output="a", meta=metadata),
    }[evaluator]
