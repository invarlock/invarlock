"""Synthetic evaluator capture files and recipient inputs."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "examples/integrations/evaluator-live"
SPEC = importlib.util.spec_from_file_location(
    "live_recipient_example", HERE / "recipient.py"
)
LIVE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LIVE)
COMMON = LIVE.common


def fixture(tmp_path, evaluator="inspect-ai", *, subject_logprob=-1.0, metadata=None):
    """Explicit synthetic observations for the recipient's file contract tests."""
    versions = {
        "inspect-ai": "0.3.254",
        "langfuse": "4.14.1",
        "lm-evaluation-harness": "0.4.12",
    }
    configuration = {"max_new_tokens": 32, "max_length": 512}
    models = {
        role: {
            "artifact_digest": "sha256:" + char * 64,
            "tokenizer_digest": "sha256:" + "c" * 64,
        }
        for role, char in zip(LIVE.ROLES, "ab", strict=True)
    }
    cases = [
        {
            "id": str(i),
            "input": f"Synthetic question {i}",
            "expected": "A",
            "metadata": {"family": "synthetic-test", **(metadata or {})},
        }
        for i in range(2)
    ]
    policies = {}
    for scorer, metric in (
        (
            "exact_match",
            {
                "kind": "exact_match",
                "direction": "higher",
                "unit": "score",
                "configuration": {},
                "maximum_regression": 0.02,
            },
        ),
        (
            "normalized_nll",
            {
                "kind": "normalized_nll_per_utf8_byte",
                "direction": "lower",
                "unit": "nats_per_utf8_byte",
                "configuration": {
                    "configuration_digest": COMMON.digest(configuration),
                    "baseline_tokenizer_digest": models["baseline"]["tokenizer_digest"],
                    "subject_tokenizer_digest": models["subject"]["tokenizer_digest"],
                },
                "ratio_max": 1.05,
            },
        ),
    ):
        policies[scorer] = {
            "format": "invarlock/comparison-policy-v1",
            "metrics": [
                {
                    "name": scorer,
                    "aggregation": "mean",
                    "minimum_count": 2,
                    "maximum_interval_width": 0.1,
                    **metric,
                }
            ],
            "slices": [],
        }
    protocol = {
        "format": "invarlock/live-evaluator-protocol-v1",
        "cases": cases,
        "models": models,
        "configuration": configuration,
        "evaluators": [evaluator],
        "versions": {evaluator: versions[evaluator]},
        "acceptance": policies,
    }
    protocol_path = tmp_path / "protocol.json"
    COMMON.write(protocol_path, protocol)
    for role in LIVE.ROLES:
        capture = tmp_path / role
        (capture / "tasks").mkdir(parents=True)
        role_protocol = {**protocol, "role": role}
        COMMON.write(capture / "protocol.json", role_protocol)
        samples = []
        for case in cases:
            request = {
                "evaluator": evaluator,
                "case_id": case["id"],
                "protocol_digest": COMMON.digest(role_protocol),
            }
            measured = -1.0 if role == "baseline" else subject_logprob
            execution = {
                "request": request,
                "protocol_digest": request["protocol_digest"],
                "model": models[role],
                "configuration": configuration,
                "source": {"name": "lm-eval", "version": "0.4.12"},
                "generation_parameters": {
                    "until": [],
                    "max_gen_toks": 32,
                    "do_sample": False,
                },
                "tokenization": {
                    "context_token_ids": [1],
                    "continuation_token_ids": [2],
                    "joined_token_ids": [1, 2],
                    "decoded_context": case["input"],
                    "decoded_continuation": case["expected"],
                    "decoded_joined": case["input"] + case["expected"],
                },
                "generation_result": ["A"],
                "likelihood_result": [measured, False],
            }
            facts = {
                "basis": "reference_continuation",
                "logprob_sum": measured,
                "token_count": 1,
                "utf8_byte_count": 1,
                "input_digest": COMMON.digest(case["input"]),
                "reference_digest": COMMON.digest(case["expected"]),
                "artifact_digest": models[role]["artifact_digest"],
                "source": execution["source"],
                "configuration_digest": COMMON.digest(configuration),
                "tokenizer_digest": models[role]["tokenizer_digest"],
            }
            result = {
                "output": "A",
                "metadata": {
                    "invarlock_model_execution": execution,
                    "invarlock_likelihood": facts,
                },
            }
            stem = COMMON.digest(request).removeprefix("sha256:")
            COMMON.write(capture / "tasks" / (stem + ".request.json"), request)
            COMMON.write(
                capture / "tasks" / (stem + ".response.json"),
                {"request": request, "result": result},
            )
            metadata = {
                **case["metadata"],
                **LIVE.bindings.bind_result(
                    result, case, evaluator, versions[evaluator]
                )["metadata"],
            }
            if evaluator == "inspect-ai":
                samples.append(
                    {
                        "id": case["id"],
                        "input": case["input"],
                        "target": "A",
                        "output": {"choices": [{"message": {"content": "A"}}]},
                        "metadata": metadata,
                    }
                )
            elif evaluator == "langfuse":
                samples.append(
                    {
                        "item": {
                            "id": case["id"],
                            "input": case["input"],
                            "expected_output": "A",
                            "metadata": metadata,
                        },
                        "output": "A",
                        "evaluations": [],
                        "trace_id": "trace-" + case["id"],
                        "dataset_run_id": None,
                    }
                )
            else:
                samples.append(
                    {
                        "doc_id": case["id"],
                        "doc": copy.deepcopy(case),
                        "target": "A",
                        "arguments": [[case["input"], {}]],
                        "filtered_resps": ["A"],
                        "metadata": metadata,
                    }
                )
        native = (
            {"version": 2, "status": "success", "samples": samples}
            if evaluator == "inspect-ai"
            else {
                "name": "synthetic",
                "run_name": role,
                "experiment_id": role,
                "run_evaluations": [],
                "item_results": samples,
            }
            if evaluator == "langfuse"
            else samples
        )
        COMMON.write(capture / "native.json", native)
        manifest = {
            "format": "invarlock/live-evaluator-capture-v1",
            "status": "captured",
            "evaluator": evaluator,
            "version": versions[evaluator],
            "role": role,
            "protocol_digest": COMMON.digest(role_protocol),
            "model": models[role],
            "case_count": len(cases),
            "native_sha256": "sha256:"
            + hashlib.sha256((capture / "native.json").read_bytes()).hexdigest(),
        }
        COMMON.write(capture / "capture.json", manifest)
    return protocol, [
        protocol_path,
        COMMON.digest(protocol),
        tmp_path / "baseline",
        tmp_path / "subject",
        evaluator,
    ]
