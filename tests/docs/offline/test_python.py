"""Execute selected Python examples with fresh, local inputs."""

import pytest

from invarlock.evaluation_records.templates import example_project
from invarlock.judge_measurements.contracts import JudgeMeasurementContractError
from tests.core.test_native_judge_transaction import _completed_measurements, _recipe
from tests.docs.offline.commands import block, read, run


def test_judge_import_preserves_the_retained_source_id():
    from invarlock.engine import prepare_evaluator_judge

    baseline, subject, _ = example_project("classification")
    recipe = _recipe([row["id"] for row in baseline["records"]])
    plan, _ = prepare_evaluator_judge(recipe, baseline, subject)
    retained = _completed_measurements(
        plan=plan, baseline_run=baseline, subject_run=subject
    )
    (source,) = retained["sources"]
    scope = {
        "recipe": recipe,
        "baseline": baseline,
        "subject": subject,
        "source_id": source["source_id"],
        "retained_source_bytes": source["content"].encode(),
    }
    code = block(
        "docs/reference/judge-measurements.md",
        "measurements = import_judge_sources",
        "python",
    )
    exec(code, scope)
    assert scope["measurements"]["trials"] == retained["trials"]
    with pytest.raises(JudgeMeasurementContractError, match="source position"):
        exec(code, {**scope, "source_id": "wrong-source"})


def test_record_mapping_uses_the_original_case_and_run():
    code = block(
        "examples/evaluator-qualification/maintained/CAPTURE.md",
        "for case in original_cases",
        "python",
    )
    case = {"record_id": "case-1", "input": "2+2", "reference": "4", "output": "4"}
    scope = {
        "original_cases": [case],
        "evaluator_package_name": "local-evaluator",
        "evaluator_package_version": "1.0",
        "existing_run_id": "offline-run",
        "model_artifact_digest": "sha256:" + "a" * 64,
    }
    exec(code, scope)
    result = scope["run"]
    assert result["run_id"] == scope["existing_run_id"]
    (record,) = result["records"]
    assert record["id"] == case["record_id"]
    assert (
        record["expected"] == case["reference"] and record["output"] == case["output"]
    )


@pytest.mark.parametrize(
    "marker",
    [
        "exact_match_sensitivity(",
        "except DiagnosticInputError",
        "print(json.dumps(observation",
        "observation = rmt_observation(samples)",
        'method="smaller_gram"',
        "relative_change =",
        "def correlation(",
        "observation = variance_observation(",
        "drops = moe_drop_observation(",
        "routing = moe_routing_observation(",
        "rounding = rounding_observation(",
        "canonical_observation_bytes(",
    ],
)
def test_advisory_examples(tmp_path, marker):
    page = (
        "docs/assurance/decision-semantics.md"
        if marker.startswith("exact_match")
        else "docs/user-guide/diagnostics.md"
    )
    code = block(page, marker, "python")
    output = run(tmp_path, "python - <<'PY'\n" + code + "\nPY")
    if marker.startswith("except"):
        assert "diagnostic input rejected" in output
    if marker.startswith("canonical"):
        observation = read(tmp_path / "observations/subject-spectral.json")
        assert observation["status"] == "observation"
