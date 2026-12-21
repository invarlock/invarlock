"""Native batch, scalar and Inspect test results."""

from __future__ import annotations

import hashlib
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

_SOURCES = {
    "batch": (
        "batch-boundaries.json",
        "batch-profiles.json",
        "batch_differential.py",
        "batch_native.py",
        "batch_runner.py",
        "batch_semantics.py",
        "qualify_batch.py",
    ),
    "inspect-literal": (
        "inspect-boundaries.json",
        "inspect-profile.json",
        "inspect_differential.py",
        "inspect_literal_runner.py",
        "inspect_semantics.py",
        "qualify_inspect.py",
    ),
    "scalar": (
        "batch_semantics.py",
        "qualify_scalar.py",
        "scalar-boundaries.json",
        "scalar-profiles.json",
        "scalar_differential.py",
        "scalar_native.py",
        "scalar_runner.py",
        "scalar_semantics.py",
    ),
}
_OUTPUTS = (
    "boundary-observation.json",
    "cases.json",
    "export.json",
    "profile.json",
    "qualification-result.json",
    "schedule.json",
    "upstream-output.json",
)
_BOUNDARY_COUNTS = {"batch": 34, "inspect-literal": 28, "scalar": 39}


def _file_digests(root, names):
    return {
        name: "sha256:" + hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in names
    }


def _assert_manifest(artifact, definition, kind):
    import matrix

    sources = ("profile_binding.py", "publication.py", *_SOURCES[kind])
    expected = {
        "format": f"invarlock/{kind}-maintenance-execution-v1",
        "profile_id": definition["profile_id"],
        "upstream_version": definition["upstream"]["version"],
        "model_output_count": 102,
        "differential_case_count": _BOUNDARY_COUNTS[kind],
        "new_model_inference": False,
        "signed_transaction": False,
        "sources_sha256": _file_digests(EXAMPLE / "maintained", sources),
        "artifacts_sha256": _file_digests(artifact, _OUTPUTS),
    }
    if kind == "scalar":
        expected["native_batch_identity_assurance"] = False
    manifest = matrix.load(artifact / "execution-manifest.json")
    # Canonical JSON distinguishes a false claim from a numeric zero.
    assert matrix.canonical_json_bytes(manifest) == matrix.canonical_json_bytes(
        expected
    )
    for name in ("cases.json", "schedule.json"):
        original = EXAMPLE / "authoritative" / name
        assert (artifact / name).read_bytes() == original.read_bytes()
    for path in artifact.iterdir():
        data = path.read_bytes().lower()
        assert b"/users/" not in data and b"/private/tmp/" not in data


def assert_retained_qualification(artifact, definition, *, kind):
    import matrix
    from maintained.profile_binding import require_current_profile

    _assert_manifest(artifact, definition, kind)
    assert definition["authority"] == {
        "metric": {"kind": "exact_match"},
        "mode": "deterministic_per_record",
        "reason": None,
    }
    profile = artifact / "profile.json"
    require_current_profile(matrix.load(profile), definition, EXAMPLE)
    assert profile.read_bytes() == matrix.canonical_json_bytes(
        matrix.qualification_profile(definition)
    )
    replayed = matrix.qualify(
        definition, artifacts=artifact.parent, schedule=artifact / "schedule.json"
    ).as_dict()
    assert (artifact / "qualification-result.json").read_bytes() == (
        matrix.canonical_json_bytes(replayed)
    )
    provider = definition["historical_profile"]
    historical = matrix.load(
        EXAMPLE / "authoritative/artifacts" / provider / "qualification-result.json"
    )
    assert replayed["authority"] == "verdict_authority"
    assert replayed["outcome"] == "qualified_for_import"
    assert replayed["record_count"] == 102
    assert replayed["scores"] == historical["scores"]
    assert replayed["records_sha256"] == historical["records_sha256"]
    observation = matrix.load(artifact / "boundary-observation.json")
    assert observation["authority"] == "none"
    assert observation["candidate_dependency"] is False
    assert observation["semantic_drift"] is False
    assert observation["scorer_configuration"] == definition["scorer_configuration"]
    assert len(observation["cases"]) == _BOUNDARY_COUNTS[kind]
    version = definition["upstream"]["version"]
    if kind == "inspect-literal":
        assert (
            observation["format"]
            == "invarlock/inspect-literal-differential-observation-v1"
        )
        assert observation["observed_package_version"] == version
        assert observation["reference_package_version"] == version
    else:
        assert observation["format"] == f"invarlock/{kind}-semantic-observation-v1"
        assert observation["provider"] == provider
        assert observation["upstream_version"] == version
        assert observation["problems"] == []
    return replayed, observation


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
